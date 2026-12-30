"""A connect that fails names its source by host and database, and never carries its connection string.

DuckDB's Postgres scanner quotes the string a source was attached by when a connect fails -- `Unable to connect to
Postgres at "<it>": <libpq's message>` -- password, user and options included, from whichever statement needed a
connection: the attach, a run, a proof, a value probe, a catalogue read, a write. Each adapter takes the string out at
the door the driver's errors enter mnemiq by (`mnemiq.redact.connection_strings_withheld`): an attach, and every call's
cursor. So no text made from the error -- its message, the runner's `source_detail` and the server log's `full_text`, a
refusal, a log line at any level, an enrichment record -- carries it, and none relies on a caller remembering to scrub.
The driver's own diagnosis stays (`password authentication failed`, `Connection refused`, `too many connections`), with
the source named as `<connection string withheld: host=… port=… dbname=…>`.

The cases that need a server run on the one MNEMIQ_TEST_PG_KEYS_DSN names, on a database and a role made here: skipped
without it, failed where MNEMIQ_TEST_PG_KEYS_REQUIRED is `1` (`tests/pg_server.py`). The source is reached through a
relay this module runs, so "the server stopped" is the relay stopping. Three causes, each after the source was attached:
its password refused (where the server trusts every connection, as a CI service does, the role's login is refused
instead), its connections used up (the role's connection limit at 0), and the server gone. Every secret is asserted by
name, never printed.
"""

from __future__ import annotations

import contextlib
import logging
import socket
import sqlite3
import threading
import time
import traceback
import uuid
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path

import duckdb
import pytest

from mnemiq.adapters.base import SourceNotReached
from mnemiq.adapters.duckdb import DuckDBAdapter, UnparseableDSN, unavailable_fault
from mnemiq.adapters.federated import FederatedAdapter
from mnemiq.config import Settings, SourceSpec

# What the source is named by in place of its connection string.
WITHHELD = "connection string withheld"
# A password that exists nowhere else, so finding it anywhere is the leak.
PASSWORD = "Zq7-withheld-" + uuid.uuid4().hex[:10]


def _closed_port() -> int:
    """A port on this machine nothing listens on: a connect to it is refused at once."""
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def _chain(value: BaseException) -> list[BaseException]:
    """`value` and every exception it carries as its cause or its context, a context `from None` suppresses included:
    a printed traceback skips that one, but anything that walks the chain (a debugger, an error tracker) reads it."""
    seen: set[int] = set()
    found, pending = [], [value]
    while pending:
        current = pending.pop()
        if current is None or id(current) in seen:
            continue
        seen.add(id(current))
        found.append(current)
        pending += [current.__cause__, current.__context__]
    return found


def _held(exc: BaseException) -> list[str]:
    """What an exception keeps besides its text: each of its attributes, and of a connection it keeps (psycopg's
    `pgconn`), the password and the settings it was opened with."""
    held = [repr(value) for value in getattr(exc, "__dict__", {}).values()]
    pgconn = getattr(exc, "pgconn", None)
    if pgconn is not None:
        held += [repr(pgconn.password), repr([option.val for option in pgconn.info])]
    return held


def _texts(value) -> list[str]:
    """Every text a reader can get from `value`: of an exception, its whole printed traceback, and the message, repr and
    attributes of it and of each exception in its chain (`_chain`)."""
    if isinstance(value, BaseException):
        texts = ["".join(traceback.format_exception(value))]
        for exc in _chain(value):
            texts += [str(exc), repr(exc), *_held(exc)]
        return texts
    return [str(value)]


def _logged(caplog) -> list[str]:
    """Every log line of the test, at every level, with any traceback it carries."""
    out = []
    for record in caplog.records:
        out.append(record.getMessage())
        if record.exc_info:
            out.append(logging.Formatter().formatException(record.exc_info))
    return out


def _carried(texts: list[str], secrets: dict[str, str]) -> list[str]:
    """The names of the secrets any of `texts` carries; never the secrets themselves."""
    return sorted(name for name, secret in secrets.items() if any(secret in text for text in texts))


# --- what the scrubber does with a text --------------------------------------------------------------------------

_DSN = f"host=db.internal port=5433 user=svc password={PASSWORD} dbname=claims options='-c statement_timeout=30000'"
_SCANNER = f'IO Error: Unable to connect to Postgres at "{_DSN}": connection to server at "db.internal" (10.0.0.5), ' \
           'port 5433 failed: FATAL:  password authentication failed for user "svc"'


def test_the_attach_string_becomes_a_placeholder_naming_only_where_the_source_is():
    from mnemiq.redact import withhold_connection_strings

    shown = withhold_connection_strings(_SCANNER, [_DSN])
    assert shown == ('IO Error: Unable to connect to Postgres at "<connection string withheld: host=db.internal '
                     'port=5433 dbname=claims>": connection to server at "db.internal" (10.0.0.5), port 5433 failed: '
                     'FATAL:  password authentication failed for user "svc"')


@pytest.mark.parametrize("dsn", [
    f"postgresql://svc:{PASSWORD}@db.internal:5433/claims?sslmode=require",
    # A password holding the scanner's own closing quote and colon: nothing in the text marks where it ends.
    f"host=db.internal password='{PASSWORD}\": x' dbname=claims",
    f"host=db.internal password='{PASSWORD} it\\'s' dbname=claims",
], ids=["uri", "quote-colon", "quoted"])
def test_any_spelling_of_a_known_string_is_withheld_whole(dsn):
    from mnemiq.redact import withhold_connection_strings

    text = f'IO Error: Unable to connect to Postgres at "{dsn}": connection refused'
    shown = withhold_connection_strings(text, [dsn])
    assert PASSWORD not in shown and "connection refused" in shown and "host=db.internal" in shown
    # As an SQL string literal spells it, a quote doubled: an ATTACH statement's own text.
    literal = "ATTACH '" + dsn.replace("'", "''") + "' AS src"
    assert PASSWORD not in withhold_connection_strings(literal, [dsn])


_PLACE = "host=db.internal port=5433"
_ONE = f"{_PLACE} user=svc password={PASSWORD}-one"
_OTHER = f"{_PLACE} user=svc password={PASSWORD}-other dbname=claims"


@pytest.mark.parametrize("text,strings,shown", [
    (f'first "{_ONE}", then "{_OTHER}", then "{_ONE}"', [_ONE, _OTHER],
     f'first "<{WITHHELD}: {_PLACE}>", then "<{WITHHELD}: {_PLACE} dbname=claims>", then "<{WITHHELD}: {_PLACE}>"'),
    (f'"{_ONE} dbname=claims" and "{_ONE}"', [_ONE, f"{_ONE} dbname=claims"],
     f'"<{WITHHELD}: {_PLACE} dbname=claims>" and "<{WITHHELD}: {_PLACE}>"'),
    (f'"{_OTHER}" and "{_PLACE}"', [_PLACE, _OTHER], f'"<{WITHHELD}: {_PLACE} dbname=claims>" and "<{WITHHELD}: {_PLACE}>"'),
    (f'"{_OTHER}" and "{_OTHER}"', [_PLACE, _OTHER], " and ".join([f'"<{WITHHELD}: {_PLACE} dbname=claims>"'] * 2)),
    (f'"{_OTHER}"', ["dbname=claims", "port=5433", _OTHER], f'"<{WITHHELD}: {_PLACE} dbname=claims>"'),
    (f'"{_OTHER}"', ["port=54", _OTHER], f'"<{WITHHELD}: {_PLACE} dbname=claims>"'),
], ids=["two strings", "one within another", "the place of another", "the place of one held twice", "two parts of its place", "the start of a part"])
def test_a_text_holding_several_strings_shows_the_place_of_each_once(text, strings, shown):
    """The strings a door knows can hold one another, a source's place alone among them: whatever their order, each is
    withheld whole, and its placeholder holds no other."""
    from mnemiq.redact import withhold_connection_strings

    for known in (strings, strings[::-1]):
        withheld = withhold_connection_strings(text, known)
        assert withheld == shown and not _carried([withheld], {"password": PASSWORD, "user": "svc"})


def test_a_value_that_could_hold_more_than_a_name_is_not_shown():
    from mnemiq.redact import withhold_connection_strings

    dsn = f"host=db.internal dbname='host=x password={PASSWORD}' user=svc password={PASSWORD}"
    shown = withhold_connection_strings(f'at "{dsn}"', [dsn])
    assert shown == 'at "<connection string withheld: host=db.internal>"'


def test_a_string_libpq_cannot_parse_is_withheld_with_the_rest_of_its_message():
    from mnemiq.redact import withhold_connection_strings

    # libpq's words about a string it cannot parse quote the piece it stopped at: here, half the password.
    dsn = f"host=db.internal password=abc {PASSWORD} dbname=claims"
    text = f'IO Error: Unable to connect to Postgres at "{dsn}": missing "=" after "{PASSWORD}" in connection info string'
    shown = withhold_connection_strings(text, [dsn])
    assert shown == f'IO Error: Unable to connect to Postgres at "<{WITHHELD}, with the rest of this message>'


def test_the_scanners_message_quoting_an_unknown_string_is_withheld_to_its_end():
    from mnemiq.redact import withhold_connection_strings

    # Where the connection could not be asked what it attached by, the scanner's shape alone says where the string is.
    shown = withhold_connection_strings(_SCANNER)
    assert shown == f'IO Error: Unable to connect to Postgres at "<{WITHHELD}, with the rest of this message>'
    # An empty string is libpq's environment, no secret: kept with the diagnosis.
    empty = 'IO Error: Unable to connect to Postgres at "": connection refused'
    assert withhold_connection_strings(empty) == empty


def test_a_credential_in_any_other_shape_is_scrubbed():
    # Neither a string the door knows nor the scanner's message: the credential field is still taken out.
    from mnemiq.redact import withhold_connection_strings

    text = f'IO Error: could not connect with "host=db.internal password={PASSWORD} dbname=claims"'
    assert PASSWORD not in withhold_connection_strings(text)


def test_a_known_string_is_withheld_as_a_driver_quotes_it_stripped():
    # python-oracledb strips a connect string before quoting it: the door knows the string as written.
    from mnemiq.redact import withhold_connection_strings

    written = f"  scott/{PASSWORD}@db.internal:1521/FREEPDB1\r\n"
    shown = withhold_connection_strings(f"could not use scott/{PASSWORD}@db.internal:1521/FREEPDB1 here", [written])
    assert PASSWORD not in shown and WITHHELD in shown


def test_the_oracle_drivers_unparsed_connect_string_is_withheld_by_its_shape():
    # Where the door was not told the string, DPY-4018's own shape says where it is: withheld to the end.
    from mnemiq.redact import withhold_connection_strings

    shown = withhold_connection_strings(f'DPY-4018: cannot parse connect string "scott/{PASSWORD}@db.internal/X"')
    assert shown == f'DPY-4018: cannot parse connect string "<{WITHHELD}, with the rest of this message>'


def test_the_oracle_drivers_unfound_alias_is_withheld_by_its_shape():
    from mnemiq.redact import withhold_connection_strings

    shown = withhold_connection_strings(f'DPY-4000: unable to find "@scott/{PASSWORD}" in /etc/oracle/tnsnames.ora')
    assert shown == f'DPY-4000: unable to find "<{WITHHELD}, with the rest of this message>'


@pytest.mark.parametrize("written", [
    f"scott/{PASSWORD}@db.internal:1521/FREEPDB1",
    f"scott/{PASSWORD}@ss@db.internal/ERP",
    f"@scott/{PASSWORD}",
    f'scott/"prefix@{PASSWORD}',  # an unterminated quoted password holding an `@`
    f"db.internal:1521/FREEPDB1?wallet_password={PASSWORD}",
], ids=["plain", "at-in-password", "leading-at", "unterminated-quote", "option"])
def test_an_oracle_connect_string_is_named_by_nothing(written):
    # Fail closed: no part of an Oracle connect string is read as where the source is, and what follows it goes too.
    from mnemiq.redact import withhold_connection_strings

    shown = withhold_connection_strings(f'DPY-4018: cannot parse connect string "{written}"', [written])
    assert shown == f'DPY-4018: cannot parse connect string "<{WITHHELD}, with the rest of this message>'


@pytest.mark.parametrize("message", [
    'DPY-4000: unable to find "{s}" in /etc/oracle/tnsnames.ora',
    'DPY-4017: invalid connect descriptor "{s}"',
    'DPY-4018: cannot parse connect string "{s}"',
    "DPY-2049: no addresses are defined in connect descriptor: {s}",
    'DPY-2056: registered handler for protocol "config-file" failed for arg "{s}"',
    'DPY-3029: "{s}" includes characters that are not allowed',
    'DPY-4021: invalid protocol "{s}"',
    "DPY-4022: invalid value for enumeration Purity: {s}",
    'IO Error: Unable to connect to Postgres at "{s}": connection refused',
], ids=["DPY-4000", "DPY-4017", "DPY-4018", "DPY-2049", "DPY-2056", "DPY-3029", "DPY-4021", "DPY-4022", "scanner"])
@pytest.mark.parametrize("written", [f"scott/{PASSWORD}@db.internal/ERP", f'"scott"/"{PASSWORD}"@db.internal/ERP'],
                         ids=["plain", "quote-led"])
def test_every_message_quoting_a_token_a_credential_can_reach_is_withheld_by_its_shape(message, written):
    # python-oracledb's catalogue: each message that quotes a token of a connect string a credential can reach, and
    # the Postgres scanner's, the door told nothing. A string that begins with a quote is not an empty one.
    from mnemiq.redact import withhold_connection_strings

    shown = withhold_connection_strings(message.format(s=written))
    assert PASSWORD not in shown
    assert shown.startswith(message.split("{s}", 1)[0][:9]) and shown.endswith(f"<{WITHHELD}, with the rest of this message>")


@pytest.mark.parametrize("message", [
    'IO Error: Unable to connect to Postgres at "": connection refused',
    'DPY-4018: cannot parse connect string ""',
    'DPY-4000: unable to find "" in /etc/oracle/tnsnames.ora',
])
def test_an_empty_quoted_string_is_no_secret_and_keeps_the_message(message):
    from mnemiq.redact import withhold_connection_strings

    assert withhold_connection_strings(message) == message


def test_the_shape_alone_withholds_a_quote_led_oracle_string_the_driver_quotes(tmp_path):
    # A door told nothing (an adapter made without its constructor has only the shapes): python-oracledb looks the
    # quote-led string up as an alias, and DPY-4000 quotes it whole.
    oracledb = pytest.importorskip("oracledb")
    from mnemiq.redact import connection_strings_withheld

    (tmp_path / "tnsnames.ora").write_text("OTHER = (DESCRIPTION=(ADDRESS=(PROTOCOL=TCP)(HOST=127.0.0.1)(PORT=1))"
                                           "(CONNECT_DATA=(SERVICE_NAME=X)))\n")
    with pytest.raises(oracledb.Error) as raised, connection_strings_withheld((), clear_frames=True):
        oracledb.create_pool(user="scott", password=PASSWORD, dsn=f'"scott"/"{PASSWORD}"@127.0.0.1:1/X',
                             config_dir=str(tmp_path), min=1, max=1, increment=1)
    assert not _carried(_texts(raised.value), {"password": PASSWORD})
    assert str(raised.value).startswith("DPY-4000") and WITHHELD in str(raised.value)


def test_an_unparseable_uri_attached_with_no_limit_is_refused_quoting_none_of_it():
    # A `%` in a URI password that was not percent-encoded: libpq's diagnosis quotes the password. Every DSN is read
    # before the scanner is given it, its connections' search path set from it, so this one is refused first.
    port = _closed_port()
    with pytest.raises(UnparseableDSN) as raised:
        DuckDBAdapter.postgres(f"postgresql://svc:{PASSWORD}%ZZ@127.0.0.1:{port}/claims")
    assert not _carried(_texts(raised.value), {"password": PASSWORD})
    assert "could not be parsed" in str(raised.value)


def test_a_drivers_own_payload_is_rewritten_and_keeps_its_code():
    # python-oracledb's error holds a payload as its one argument, its text and its code: the text is rewritten in the
    # payload, so the code every reading keys on stays.
    from mnemiq.redact import connection_strings_withheld

    class Payload:
        def __init__(self, message: str) -> None:
            self.message, self.full_code = message, "DPY-4018"

        def __str__(self) -> str:
            return self.message

    class DriverError(Exception):
        pass

    with pytest.raises(DriverError) as raised, connection_strings_withheld([_DSN]):
        raise DriverError(Payload(_SCANNER))
    assert PASSWORD not in str(raised.value) and raised.value.args[0].full_code == "DPY-4018"


def test_a_statement_excerpt_is_withheld_only_where_the_statement_holds_a_connection_string():
    from mnemiq.redact import withhold_connection_strings

    excerpt = 'Parser Error: syntax error at or near "-"\n\nLINE 1: ...ssword=abc dbname=y\' AS bad-name (TYPE POSTGRES)\n'
    assert "LINE 1" not in withhold_connection_strings(excerpt, statement_excerpts=True)
    # A statement the model wrote keeps its excerpt: it is the repair's input.
    model = 'Parser Error: syntax error at or near "FORM"\n\nLINE 1: SELECT id FORM claim\n                  ^'
    assert withhold_connection_strings(model) == model


def test_the_door_rewrites_the_error_in_place_and_every_error_it_carries():
    from mnemiq.redact import connection_strings_withheld

    class Driver(Exception):
        pass

    with pytest.raises(Driver) as raised, connection_strings_withheld([_DSN]):
        try:
            raise ConnectionError(_SCANNER)
        except ConnectionError as inner:
            raise Driver(f"wrapped: {inner}") from inner
    assert not _carried(_texts(raised.value), {"password": PASSWORD, "options": "statement_timeout="})
    assert isinstance(raised.value.__cause__, ConnectionError)  # same objects, same types: every reading kept


# --- connects refused at the attach: no server needed ------------------------------------------------------------

def _refused_dsn(**extra) -> tuple[str, int]:
    """A DSN carrying `PASSWORD` for a port nothing listens on, and that port."""
    port = _closed_port()
    parts = {"host": "127.0.0.1", "port": str(port), "user": "svc", "password": PASSWORD, "dbname": "claims", **extra}
    return " ".join(f"{k}={v}" for k, v in parts.items()), port


def _path_read(monkeypatch) -> None:
    """The search path a connection gets read as `public` without a connection, so an attach goes on to the scanner's
    connect: a source that refuses the connection reading it is declined before it is attached
    (`test_an_attach_whose_path_cannot_be_read_is_declined_quoting_none_of_it`)."""
    import mnemiq.adapters.duckdb as duckdb_module

    monkeypatch.setattr(duckdb_module, "_search_path_of", lambda dsn: ("public", None))


@pytest.mark.parametrize("statement_timeout_s", [None, 30.0], ids=["unbounded", "bounded"])
def test_an_attach_refused_names_the_source_without_its_string(caplog, monkeypatch, statement_timeout_s):
    caplog.set_level(logging.DEBUG)
    _path_read(monkeypatch)
    dsn, port = _refused_dsn()
    with pytest.raises(duckdb.IOException) as raised:
        DuckDBAdapter.postgres(dsn, statement_timeout_s=statement_timeout_s)
    assert not _carried(_texts(raised.value) + _logged(caplog), {"password": PASSWORD, "user field": "user=svc"})
    assert f"<{WITHHELD}: host=127.0.0.1 port={port} dbname=claims>" in str(raised.value)
    assert "Connection refused" in str(raised.value) and unavailable_fault(raised.value)


def test_every_door_that_attaches_withholds_the_string(caplog, monkeypatch, tmp_path):
    caplog.set_level(logging.DEBUG)
    from mnemiq.adapters.resolve import adapter_for

    _path_read(monkeypatch)
    dsn, port = _refused_dsn()
    spec = SourceSpec(id="claims", kind="postgres", target=dsn, catalog="src", schema="public")
    raised = []
    for attach in (lambda: adapter_for(spec, statement_timeout_s=30.0),
                   lambda: FederatedAdapter([spec, SourceSpec(id="local", kind="sqlite",
                                                              target=_sqlite(tmp_path), catalog="loc",
                                                              schema="main")], statement_timeout_s=30.0)):
        with pytest.raises(duckdb.IOException) as caught:
            attach()
        raised.append(caught.value)
    texts = [t for exc in raised for t in _texts(exc)] + _logged(caplog)
    assert not _carried(texts, {"password": PASSWORD, "user field": "user=svc"})
    assert all(f"port={port} dbname=claims>" in str(exc) for exc in raised)


@pytest.mark.parametrize("statement_timeout_s", [None, 30.0], ids=["unbounded", "bounded"])
def test_an_attach_whose_path_cannot_be_read_is_declined_quoting_none_of_it(caplog, statement_timeout_s):
    """The connection that reads the search path a connection gets is refused: the source is declined before the
    scanner is given its string, and nothing of the string, nor libpq's words for the refused connection, which name
    its user, is carried."""
    from mnemiq.adapters.duckdb import UnpinnedSearchPath

    caplog.set_level(logging.DEBUG)
    dsn, port = _refused_dsn()
    with pytest.raises(UnpinnedSearchPath) as raised:
        DuckDBAdapter.postgres(dsn, statement_timeout_s=statement_timeout_s)
    assert not _carried(_texts(raised.value) + _logged(caplog), {"password": PASSWORD, "user field": "svc"})
    assert "search path" in str(raised.value) and "refusing it or not answering it" in str(raised.value)
    # Named by where it is, as the scanner's connect error names it.
    assert f"<{WITHHELD}: host=127.0.0.1 port={port} dbname=claims>" in str(raised.value)


def test_an_unparseable_string_is_refused_before_the_scanner_quoting_none_of_it():
    # libpq quotes the piece of the string that stopped the parse: here the password's second half. Every DSN is read
    # before the scanner is given it, with or without a statement time limit.
    port = _closed_port()
    with pytest.raises(UnparseableDSN) as raised:
        DuckDBAdapter.postgres(f"host=127.0.0.1 port={port} password=abc {PASSWORD} dbname=claims")
    assert not _carried(_texts(raised.value), {"password": PASSWORD})


def test_an_attach_statement_that_cannot_be_parsed_shows_no_excerpt_of_it(monkeypatch, tmp_path):
    # A manifest's catalog name the parser refuses: DuckDB's excerpt is a window of the ATTACH, connection string and
    # all. A long password last in the string puts the window's start inside it, past its `password=`.
    _path_read(monkeypatch)
    port = _closed_port()
    long_password = "x" * 60 + PASSWORD
    dsn = f"host=127.0.0.1 port={port} user=svc dbname=claims password={long_password}"
    spec = SourceSpec(id="claims", kind="postgres", target=dsn, catalog="bad-name", schema="public")
    with pytest.raises(duckdb.ParserException) as raised:
        FederatedAdapter([spec, SourceSpec(id="local", kind="sqlite", target=_sqlite(tmp_path), catalog="loc",
                                           schema="main")])
    assert not _carried(_texts(raised.value), {"password": PASSWORD, "user field": "user=svc"})
    assert str(raised.value).startswith('Parser Error: syntax error at or near "-"') and "LINE 1" not in str(raised.value)


def test_a_native_postgres_connect_refused_keeps_no_password_in_its_error():
    from mnemiq.adapters.pg import PostgresAdapter

    dsn, _ = _refused_dsn()
    with pytest.raises(Exception) as refused:
        PostgresAdapter(dsn)
    # psycopg's error keeps the connection it failed on, whose password is the DSN's: not kept past the door.
    assert not _carried(_texts(refused.value), {"password": PASSWORD}) and "Connection refused" in str(refused.value)
    assert getattr(refused.value, "pgconn", None) is None


def _federated(dsn: str, tmp_path: Path) -> FederatedAdapter:
    return FederatedAdapter([SourceSpec(id="claims", kind="postgres", target=dsn, catalog="src", schema="public"),
                             SourceSpec(id="local", kind="sqlite", target=_sqlite(tmp_path), catalog="loc",
                                        schema="main")], statement_timeout_s=30.0)


@pytest.mark.parametrize("door", ["native", "attach", "adapter_for", "federation"])
def test_an_unparseable_dsn_is_refused_without_a_piece_of_it(door, tmp_path):
    # libpq's parser quotes the piece it stopped at -- here the password's second half -- and the refusal in our own
    # words keeps no exception holding it, not even as a context `from None` would only hide.
    from mnemiq.adapters.pg import PostgresAdapter
    from mnemiq.adapters.resolve import SourceUnconfigured, adapter_for

    dsn = f"host=127.0.0.1 port={_closed_port()} password=abc {PASSWORD} dbname=claims"
    attempt, refusal = {
        "native": (lambda: PostgresAdapter(dsn), UnparseableDSN),
        "attach": (lambda: DuckDBAdapter.postgres(dsn, statement_timeout_s=30.0), UnparseableDSN),
        "adapter_for": (lambda: adapter_for(SourceSpec(id="claims", kind="postgres", target=dsn, catalog="src",
                                                       schema="public"), statement_timeout_s=30.0),
                        SourceUnconfigured),
        "federation": (lambda: _federated(dsn, tmp_path), UnparseableDSN),
    }[door]
    with pytest.raises(refusal) as raised:
        attempt()
    assert not _carried(_texts(raised.value), {"password": PASSWORD})
    # The reason is the parse, said for every door alike: the native adapter adds no statement timeout.
    assert "could not be parsed" in str(raised.value) and "statement timeout" not in str(raised.value)


# The driver strips a connect string before it quotes it: a manifest's block scalar leaves a newline, say.
_AROUND = {"as-written": ("", ""), "newline": ("", "\n"), "spaces": ("  ", "  "), "tabs": ("\t", "\t"),
           "crlf": ("", "\r\n")}


@pytest.mark.parametrize("around", sorted(_AROUND))
def test_an_oracle_connect_string_holding_credentials_is_withheld(around):
    pytest.importorskip("oracledb")
    from mnemiq.adapters.oracle import OracleAdapter

    before, after = _AROUND[around]
    # The driver quotes a connect string it cannot parse (DPY-4018).
    port = _closed_port()
    with pytest.raises(Exception) as raised:
        OracleAdapter(dsn=f"{before}scott/{PASSWORD}@127.0.0.1:{port}/FREEPDB1{after}", user="scott",
                      password=PASSWORD)
    assert not _carried(_texts(raised.value), {"password": PASSWORD})
    # Named by nothing: what follows an `@` is not always where the source is.
    assert str(raised.value) == f'DPY-4018: cannot parse connect string "<{WITHHELD}, with the rest of this message>'
    # Rewritten in the driver's own payload, so the error keeps every reading: its code above all.
    assert raised.value.args[0].full_code == "DPY-4018"


@pytest.mark.parametrize("around", sorted(_AROUND))
def test_the_copy_scripts_oracle_connect_withholds_the_string(around):
    pytest.importorskip("oracledb")
    from scripts.copy_oracle_to_duckdb import connect

    before, after = _AROUND[around]
    port = _closed_port()
    spec = SourceSpec(id="ora", kind="oracle", target=f"{before}scott/{PASSWORD}@127.0.0.1:{port}/X{after}",
                      catalog="ora", schema="SCOTT")
    settings = Settings(oracle_user="scott", oracle_password=PASSWORD)
    with pytest.raises(Exception) as raised:
        connect(spec, settings)
    assert not _carried(_texts(raised.value), {"password": PASSWORD})
    assert str(raised.value) == f'DPY-4018: cannot parse connect string "<{WITHHELD}, with the rest of this message>'


def test_an_oracle_alias_holding_credentials_is_withheld(tmp_path):
    # A leading `@` with a config directory: the driver looks the whole string up as an alias, and quotes it in
    # DPY-4000. Its part after the `@` is the password's, so nothing of it is named.
    pytest.importorskip("oracledb")
    from mnemiq.adapters.oracle import OracleAdapter

    (tmp_path / "tnsnames.ora").write_text("OTHER = (DESCRIPTION=(ADDRESS=(PROTOCOL=TCP)(HOST=127.0.0.1)(PORT=1))"
                                           "(CONNECT_DATA=(SERVICE_NAME=X)))\n")
    with pytest.raises(Exception) as raised:
        OracleAdapter(dsn=f"@scott/{PASSWORD}", user="scott", password=PASSWORD, config_dir=str(tmp_path))
    assert not _carried(_texts(raised.value), {"password": PASSWORD})
    assert str(raised.value) == f'DPY-4000: unable to find "<{WITHHELD}, with the rest of this message>'


def _below_the_door(exc: BaseException, holder: str) -> list:
    """The frames of `exc`'s chain below the frame `holder` (`file.py:function`) that holds the door: the driver's, and
    anything else the door's block called, all finished when the door let the error through. The frames above are
    mnemiq's own, still running then, and hold the string as mnemiq holds it in memory."""
    frames = []
    for member in _chain(exc):
        tb, below = member.__traceback__, False
        while tb is not None:
            code = tb.tb_frame.f_code
            if below:
                frames.append(tb.tb_frame)
            elif f"{Path(code.co_filename).name}:{code.co_name}" == holder:
                below = True
            tb = tb.tb_next
    return frames


def _a_local_holds(frames: list, secret: str) -> bool:
    """Whether a local of `frames` holds `secret`: in its repr, or as the connect string an object keeps (a pool's or
    a connection's `dsn`)."""
    def holds(value) -> bool:
        try:
            if secret in repr(value):
                return True
        except Exception:  # noqa: BLE001 -- a value with no repr shows nothing
            pass
        try:
            dsn = getattr(value, "dsn", None)
        except Exception:  # noqa: BLE001 -- a closed connection refuses the read
            return False
        return isinstance(dsn, str) and secret in dsn
    return any(holds(value) for frame in frames for value in frame.f_locals.values())


@pytest.mark.parametrize("path", ["native-refused", "native-unparseable", "scanner-refused", "scanner-unparseable",
                                  "scanner-path-unread", "oracle", "oracle-acquire", "copy-script"])
def test_the_frames_below_the_door_keep_no_local_holding_the_string(path, monkeypatch):
    # A tool that captures a traceback's frame locals reads them: the driver's copy of the string is let go.
    port = _closed_port()
    refused, unparseable = (f"host=127.0.0.1 port={port} user=svc password={PASSWORD} dbname=claims",
                            f"host=127.0.0.1 port={port} password=abc {PASSWORD} dbname=claims")
    oracle = f"scott/{PASSWORD}@127.0.0.1:{port}/FREEPDB1"

    def native(dsn):
        from mnemiq.adapters.pg import PostgresAdapter

        return PostgresAdapter(dsn)

    def oracle_adapter():
        pytest.importorskip("oracledb")
        from mnemiq.adapters.oracle import OracleAdapter

        return OracleAdapter(dsn=oracle, user="scott", password=PASSWORD)

    def oracle_acquire():
        # A pool made, whose first acquisition fails: its connect string, here holding an option's secret, is the
        # pool's own, which the acquiring frame holds, as python-oracledb's `acquire` holds its pool. A pool of the
        # driver's own would start a thread that outlives the test, so this one stands in for it.
        oracledb = pytest.importorskip("oracledb")
        from mnemiq.adapters.oracle import OracleAdapter

        class PoolThatCannotConnect:
            def __init__(self, dsn, **settings):
                self.dsn = dsn

            def acquire(self):
                raise oracledb.OperationalError(f"DPY-6005: cannot connect to database (CONNECTION_ID={port}).")

            def close(self, force=False):
                pass

        monkeypatch.setattr(oracledb, "create_pool", PoolThatCannotConnect)
        adapter = OracleAdapter(dsn=f"127.0.0.1:{port}/FREEPDB1?wallet_password={PASSWORD}", user="scott",
                                password="unused")
        return adapter.execute("SELECT 1 FROM dual")

    def copy_script():
        pytest.importorskip("oracledb")
        from scripts.copy_oracle_to_duckdb import connect

        return connect(SourceSpec(id="ora", kind="oracle", target=oracle, catalog="ora", schema="SCOTT"),
                       Settings(oracle_user="scott", oracle_password=PASSWORD))

    def scanner_refused():
        _path_read(monkeypatch)
        return DuckDBAdapter.postgres(refused, statement_timeout_s=30.0)

    attempt, holder, driver_frames = {
        "native-refused": (lambda: native(refused), "pg.py:__init__", True),
        "native-unparseable": (lambda: native(unparseable), "pg.py:__init__", True),
        # DuckDB raises from C++, with no frame of its own; the one below the door is mnemiq's, which made the ATTACH.
        "scanner-refused": (scanner_refused, "duckdb.py:attach_postgres", True),
        # The connection reading the search path refused: raised from the frame that holds the string, below the door.
        "scanner-path-unread": (lambda: DuckDBAdapter.postgres(refused, statement_timeout_s=30.0),
                                "duckdb.py:attach_postgres", True),
        "scanner-unparseable": (lambda: DuckDBAdapter.postgres(unparseable, statement_timeout_s=30.0),
                                "duckdb.py:attach_postgres", True),
        "oracle": (oracle_adapter, "oracle.py:__init__", True),
        "oracle-acquire": (oracle_acquire, "oracle.py:_lease", True),
        "copy-script": (copy_script, "copy_oracle_to_duckdb.py:connect", True),
    }[path]
    with pytest.raises(Exception) as raised:
        attempt()
    below = _below_the_door(raised.value, holder)
    names = [frame.f_code.co_name for frame in below]
    assert bool(below) == driver_frames, names
    assert path != "scanner-refused" or names == ["_attach_by_its_place"], names
    assert not _a_local_holds(below, PASSWORD), "a frame below the door keeps the string in a local"


def test_a_statement_error_keeps_its_frames_locals(tmp_path):
    # Only a door where a connection is made clears frames: a statement's own error keeps the locals of the frames it
    # passed through, for whoever debugs it.
    from mnemiq.adapters.duckdb import UNBOUNDED, admitted_cursor

    con = duckdb.connect()

    def run(cursor):
        kept = "a local kept for debugging"
        cursor.execute("SELECT nope FROM range(1)")
        return kept

    with pytest.raises(duckdb.BinderException) as raised, admitted_cursor(con, (), UNBOUNDED) as cursor:
        run(cursor)
    frames = _below_the_door(raised.value, f"{Path(__file__).name}:test_a_statement_error_keeps_its_frames_locals")
    (run_frame,) = [frame for frame in frames if frame.f_code.co_name == "run"]
    assert run_frame.f_locals.get("kept") == "a local kept for debugging"


def test_an_ordinary_error_keeps_every_word(tmp_path):
    # The model repairs against the source's words: a statement's own fault passes the door as DuckDB raised it.
    path = _sqlite(tmp_path)
    statement = "SELECT label, nope FROM claim WHERE id = 1"
    adapter = DuckDBAdapter.sqlite(path)
    with pytest.raises(duckdb.Error) as through_the_door:
        adapter.execute(statement)
    alone = duckdb.connect()
    alone.execute(f"ATTACH '{path}' AS s (TYPE SQLITE, READ_ONLY)")
    alone.execute("USE s.main")
    with pytest.raises(duckdb.Error) as raised_alone:
        alone.execute(statement)
    assert str(through_the_door.value) == str(raised_alone.value)


def _sqlite(tmp_path: Path) -> str:
    path = tmp_path / "local.sqlite"
    if not path.exists():
        con = sqlite3.connect(path)
        con.execute("CREATE TABLE claim (id INTEGER, part TEXT, label TEXT)")
        con.commit()
        con.close()
    return str(path)


# --- a source attached, then its connects fail: a server needed ----------------------------------------------------

class _Relay:
    """A TCP relay to the server, the address the adapter connects to: `stop` closes its listener and every connection
    it relays, as a server going down does, and a connect after is refused. After `stall`, a connection is accepted
    and never answered, as a server that has stopped responding does; those it relays already go on."""

    def __init__(self, host: str, port: int) -> None:
        self._target = (host, port)
        self._listener = socket.create_server(("127.0.0.1", 0))
        self._listener.settimeout(0.1)
        self.port = self._listener.getsockname()[1]
        self._open: list[socket.socket] = []
        self._lock = threading.Lock()
        self._stopped = threading.Event()
        self._stalled = threading.Event()
        threading.Thread(target=self._accept, daemon=True).start()

    def stall(self) -> None:
        self._stalled.set()

    def _accept(self) -> None:
        while not self._stopped.is_set():
            try:
                client, _ = self._listener.accept()
            except TimeoutError:
                continue
            except OSError:
                return
            if self._stalled.is_set():
                with self._lock:
                    self._open.append(client)  # held open, never answered, until `stop`
                continue
            try:
                upstream = socket.create_connection(self._target)
            except OSError:
                client.close()
                continue
            with self._lock:
                self._open += [client, upstream]
            for a, b in ((client, upstream), (upstream, client)):
                threading.Thread(target=self._pump, args=(a, b), daemon=True).start()

    @staticmethod
    def _pump(src: socket.socket, dst: socket.socket) -> None:
        try:
            while data := src.recv(65536):
                dst.sendall(data)
        except OSError:
            pass
        finally:
            for end in (src, dst):
                with contextlib.suppress(OSError):
                    end.shutdown(socket.SHUT_RDWR)

    def stop(self) -> None:
        self._stopped.set()
        self._listener.close()
        with self._lock:
            relayed, self._open = self._open, []
        for end in relayed:
            with contextlib.suppress(OSError):
                end.shutdown(socket.SHUT_RDWR)
            end.close()


@dataclass
class _Source:
    # The server's own DSN, through which the role's settings are changed. Never in a repr: an assertion's report
    # prints the objects it reads, and this one can carry the server's password.
    admin: str = field(repr=False)
    database: str
    role: str
    relay: _Relay

    @property
    def dsn(self) -> str:
        from psycopg.conninfo import make_conninfo

        return make_conninfo(self.admin, host="127.0.0.1", hostaddr=None, port=str(self.relay.port), user=self.role,
                             password=PASSWORD, dbname=self.database)

    @property
    def secrets(self) -> dict[str, str]:
        # The bound `attach_postgres` adds is the attach string's option: it shows the string was withheld whole.
        return {"password": PASSWORD, "user field": f"user={self.role}", "options": "statement_timeout="}

    @property
    def placeholder(self) -> str:
        return f"<{WITHHELD}: host=127.0.0.1 port={self.relay.port} dbname={self.database}>"

    def admin_run(self, *statements: str) -> None:
        import psycopg

        with psycopg.connect(self.admin, autocommit=True) as con:
            for statement in statements:
                con.execute(statement)

    def drop_sessions(self) -> None:
        self.admin_run(f"SELECT pg_terminate_backend(pid) FROM pg_stat_activity WHERE usename = '{self.role}'")


def _password_refused(source: _Source) -> Callable[[], None]:
    import psycopg

    source.admin_run(f"ALTER ROLE {source.role} PASSWORD '{uuid.uuid4().hex}'")
    try:
        psycopg.connect(source.dsn, connect_timeout=5).close()
        trusted = True  # the server lets every connection in: refuse this role's login instead
    except psycopg.OperationalError:
        trusted = False
    if trusted:
        source.admin_run(f"ALTER ROLE {source.role} NOLOGIN")
    source.drop_sessions()
    return lambda: source.admin_run(f"ALTER ROLE {source.role} LOGIN PASSWORD '{PASSWORD}'")


def _connections_used_up(source: _Source) -> Callable[[], None]:
    source.admin_run(f"ALTER ROLE {source.role} CONNECTION LIMIT 0")
    source.drop_sessions()
    return lambda: source.admin_run(f"ALTER ROLE {source.role} CONNECTION LIMIT -1")


def _server_stopped(source: _Source) -> Callable[[], None]:
    source.relay.stop()
    return lambda: None


CAUSES = {"password-refused": _password_refused, "connections-used-up": _connections_used_up,
          "server-stopped": _server_stopped}


@pytest.fixture(scope="module")
def server() -> str:
    from tests.pg_server import server_dsn

    return server_dsn()


@pytest.fixture(scope="module")
def made(server) -> Iterator[tuple[str, str]]:
    """A database holding a table and a view, and a role with `PASSWORD` that may read them."""
    import psycopg
    from psycopg import sql as pgsql
    from psycopg.conninfo import make_conninfo

    database, role = f"mnemiq_withheld_{uuid.uuid4().hex[:10]}", f"mnemiq_withheld_{uuid.uuid4().hex[:10]}"
    with psycopg.connect(server, autocommit=True) as admin:
        admin.execute(pgsql.SQL("CREATE DATABASE {}").format(pgsql.Identifier(database)))
        admin.execute(pgsql.SQL("CREATE ROLE {} LOGIN PASSWORD {}").format(pgsql.Identifier(role),
                                                                          pgsql.Literal(PASSWORD)))
    try:
        with psycopg.connect(make_conninfo(server, dbname=database), autocommit=True) as con:
            con.execute("CREATE TABLE claim (id INTEGER PRIMARY KEY, part TEXT, label TEXT)")
            con.execute("INSERT INTO claim SELECT g, 'p' || (g % 4), 'label-' || g FROM generate_series(1, 40) g")
            con.execute("CREATE VIEW recent AS SELECT id FROM claim WHERE id > 20")
            con.execute(pgsql.SQL("GRANT SELECT, UPDATE ON claim, recent TO {}").format(pgsql.Identifier(role)))
        yield database, role
    finally:
        with psycopg.connect(server, autocommit=True) as admin:
            admin.execute(pgsql.SQL("DROP DATABASE IF EXISTS {} WITH (FORCE)").format(pgsql.Identifier(database)))
            admin.execute(pgsql.SQL("DROP ROLE IF EXISTS {}").format(pgsql.Identifier(role)))


@pytest.fixture
def source(server, made) -> Iterator[_Source]:
    from psycopg.conninfo import conninfo_to_dict

    parsed = conninfo_to_dict(server)
    host = parsed.get("hostaddr") or parsed.get("host") or "127.0.0.1"
    if host.startswith("/"):
        pytest.fail("MNEMIQ_TEST_PG_KEYS_DSN must name the server over TCP, which these tests relay", pytrace=False)
    relay = _Relay(host, int(parsed.get("port") or 5432))
    yield _Source(server, made[0], made[1], relay)
    relay.stop()


@pytest.fixture(params=sorted(CAUSES))
def failing(request, source) -> Iterator[tuple[_Source, Callable[[], None]]]:
    """The source, and the cause that makes its connects fail, to start once it is attached; undone after."""
    undo: list[Callable[[], None]] = []
    yield source, lambda: undo.append(CAUSES[request.param](source))
    for step in undo:
        step()


def _attached(source: _Source, *, read_only: bool = True) -> DuckDBAdapter:
    return DuckDBAdapter.postgres(source.dsn, read_only=read_only, statement_timeout_s=30.0)


def _outcome(call: Callable[[], object]) -> object:
    try:
        return call()
    except Exception as exc:  # noqa: BLE001 -- the error is what is read
        return exc


def _check(source: _Source, caplog, outcome, *also: str) -> None:
    texts = _texts(outcome) + list(also) + _logged(caplog)
    assert not _carried(texts, source.secrets), f"carried: {_carried(texts, source.secrets)}"


QUERY = "SELECT count(*) FROM claim WHERE part = 'p1'"


def test_the_attach(failing, caplog, monkeypatch):
    source, cause = failing
    caplog.set_level(logging.DEBUG)
    _path_read(monkeypatch)
    cause()
    outcome = _outcome(lambda: _attached(source))
    assert isinstance(outcome, duckdb.IOException) and unavailable_fault(outcome)
    _check(source, caplog, outcome)
    assert source.placeholder in str(outcome)


def test_the_attach_whose_path_cannot_be_read(failing, caplog):
    """The connection reading the search path a connection gets meets the cause first: the source is declined before
    the scanner is given its string, carrying none of it, and named by where it is."""
    from mnemiq.adapters.duckdb import UnpinnedSearchPath

    source, cause = failing
    caplog.set_level(logging.DEBUG)
    cause()
    outcome = _outcome(lambda: _attached(source))
    assert isinstance(outcome, UnpinnedSearchPath), outcome
    _check(source, caplog, outcome)
    assert source.placeholder in str(outcome)


def test_the_adapters_first_use(failing, caplog, monkeypatch):
    # The connect can fail after the attach, at the statement that sets the adapter's schema.
    import mnemiq.adapters.duckdb as duckdb_adapter

    source, cause = failing
    attach = duckdb_adapter.attach_postgres

    def attach_then_fail(*args, **kwargs):
        attach(*args, **kwargs)
        cause()

    monkeypatch.setattr(duckdb_adapter, "attach_postgres", attach_then_fail)
    caplog.set_level(logging.DEBUG)
    outcome = _outcome(lambda: _attached(source))
    assert isinstance(outcome, duckdb.IOException) and unavailable_fault(outcome)
    _check(source, caplog, outcome)
    assert source.placeholder in str(outcome)


def test_the_attach_again_with_the_bound(failing, caplog, monkeypatch):
    # The source is attached again with the statement time limit in its string, and that connect can fail too.
    import mnemiq.adapters.duckdb as duckdb_adapter

    source, cause = failing
    bound = duckdb_adapter.bounded_dsn

    def bound_then_fail(*args, **kwargs):
        made = bound(*args, **kwargs)
        cause()
        return made

    monkeypatch.setattr(duckdb_adapter, "bounded_dsn", bound_then_fail)
    caplog.set_level(logging.DEBUG)
    outcome = _outcome(lambda: _attached(source))
    assert isinstance(outcome, duckdb.IOException) and unavailable_fault(outcome)
    _check(source, caplog, outcome)
    assert source.placeholder in str(outcome)


def test_a_run(failing, caplog):
    from mnemiq.execute.runner import SourceUnavailableError, run

    source, cause = failing
    adapter = _attached(source)
    caplog.set_level(logging.DEBUG)
    cause()
    outcome = _outcome(lambda: run(adapter, QUERY, timeout_s=20))
    assert isinstance(outcome, SourceUnavailableError)
    _check(source, caplog, outcome, outcome.message, outcome.source_detail, outcome.repair_text, outcome.full_text)
    assert source.placeholder in outcome.full_text  # the operator still reads which source failed


def test_a_connect_refused_in_a_calls_setup_leaves_no_local_holding_the_string(source):
    """A call whose setup is refused its connection: the error it raises names the source without its string, and no
    frame from the call's door down -- the door's own frame included, finished once the error has left it -- keeps
    the string in a local, for a tool that captures a traceback's frame locals to read."""
    from mnemiq.adapters.base import SourceNotReached

    adapter = _attached(source)
    _connections_used_up(source)
    try:
        with pytest.raises(SourceNotReached) as raised:
            adapter.execute(QUERY)
    finally:
        source.admin_run(f"ALTER ROLE {source.role} CONNECTION LIMIT -1")
    assert source.placeholder in str(raised.value)
    frames = []
    for member in _chain(raised.value):
        tb, at_or_below = member.__traceback__, False
        while tb is not None:
            at_or_below = at_or_below or tb.tb_frame.f_code.co_name == "admitted_cursor"
            if at_or_below:
                frames.append(tb.tb_frame)
            tb = tb.tb_next
    assert any(frame.f_code.co_name == "admitted_cursor" for frame in frames), "the door's frame is in the chain"
    assert not _a_local_holds(frames, PASSWORD), "a frame from the door down keeps the string in a local"


def test_a_connect_the_server_never_answers_ends_within_the_connect_limit(source):
    """Attached with a statement time limit of 3 s, its pool's one connection held by a call: the server then accepts
    connections and never answers. A run given 1 s opens a connection of its own in its setup, and is answered as the
    source not answering once libpq gives up the connect, at the statement limit (3 s), not left waiting on it; and its
    slot is let go."""
    from mnemiq.adapters.duckdb import admitted_cursor
    from mnemiq.execute.runner import SourceUnavailableError, run
    from tests.concurrency import Call

    adapter = DuckDBAdapter.postgres(source.dsn, statement_timeout_s=3.0, pg_pool_max=2)
    with admitted_cursor(adapter._con, adapter._connection_state, adapter._admission) as holding:
        holding.execute("SELECT count(*) FROM claim").fetchall()
        source.relay.stall()
        started = time.monotonic()
        stalled = Call(lambda: run(adapter, QUERY, timeout_s=1.0))
        ended = stalled.join(20)
        took = time.monotonic() - started
    assert ended, "the call waited on a connect the server never answered"
    assert isinstance(stalled.raised, SourceUnavailableError), stalled.raised
    assert took < 1.0 + 3.0 + 1.5, f"the call ended after {took:.2f}s"
    with adapter._admission.admitted(0.5), adapter._admission.admitted(0.5):
        pass  # both slots free: the call let its slot go


def test_a_proof(failing, caplog):
    from mnemiq.sql.prove import Proof, prove, prove_outcome

    source, cause = failing
    adapter = _attached(source)
    caplog.set_level(logging.DEBUG)
    cause()
    outcome = prove_outcome(adapter, QUERY)
    refusal = prove(adapter, QUERY)
    assert outcome.proof is Proof.UNAVAILABLE
    _check(source, caplog, outcome.detail, refusal.message, refusal.source_detail, refusal.repair_text)
    assert source.placeholder in outcome.detail
    assert any(source.placeholder in line for line in _logged(caplog))  # the proof's WARNING names the source


def test_a_value_probe(failing, caplog):
    from mnemiq.sql.values_check import source_holds

    source, cause = failing
    adapter = _attached(source)
    caplog.set_level(logging.DEBUG)
    cause()
    assert source_holds(adapter, "postgres", {}, timeout_s=20)("claim", "part", "p1") is None
    _check(source, caplog, "")


@pytest.mark.parametrize("read", ["introspect", "list_columns", "table_columns", "view_definitions", "user_functions",
                                  "builtin_functions", "reachable_user_functions"])
def test_a_catalogue_read(failing, caplog, read):
    source, cause = failing
    adapter = _attached(source)
    caplog.set_level(logging.DEBUG)
    cause()
    outcome = _outcome(partial(getattr(adapter, read), *(["claim"] if read == "table_columns" else [])))
    # A connect that fails is the source not answering, on each of these reads, and raised in the one way: a reading
    # DuckDB could answer from what it holds, a list of its functions among them, connects first.
    assert isinstance(outcome, SourceNotReached) and unavailable_fault(outcome), type(outcome).__name__
    _check(source, caplog, outcome)
    assert source.placeholder in str(outcome)


def test_the_declared_keys(failing, caplog):
    source, cause = failing
    adapter = _attached(source)
    caplog.set_level(logging.DEBUG)
    cause()
    assert adapter.foreign_keys() == []
    _check(source, caplog, "")


def test_a_write(failing, caplog):
    source, cause = failing
    adapter = _attached(source, read_only=False)
    caplog.set_level(logging.DEBUG)
    cause()
    outcome = _outcome(lambda: adapter.execute("UPDATE claim SET label = label WHERE id = 1"))
    assert isinstance(outcome, Exception)
    _check(source, caplog, outcome)
    assert source.placeholder in str(outcome)


def test_a_federation(failing, caplog, tmp_path):
    source, cause = failing
    adapter = FederatedAdapter([SourceSpec(id="claims", kind="postgres", target=source.dsn, catalog="pg",
                                           schema="public"),
                                SourceSpec(id="local", kind="sqlite", target=_sqlite(tmp_path), catalog="loc",
                                           schema="main")], statement_timeout_s=30.0)
    caplog.set_level(logging.DEBUG)
    cause()
    for call in (lambda: adapter.execute_arrow("SELECT count(*) FROM pg.public.claim", timeout_s=20),
                 adapter.list_columns):
        outcome = _outcome(call)
        assert isinstance(outcome, Exception)
        _check(source, caplog, outcome)
        assert f"port={source.relay.port} dbname={source.database}>" in str(outcome)


class _FailsAfterDiscovery:
    """The adapter, whose connects start failing once enrichment has listed the tables and is reading the keys."""

    def __init__(self, inner, cause) -> None:
        self._inner, self._cause = inner, cause

    def foreign_keys(self):
        self._cause()
        return self._inner.foreign_keys()

    def __getattr__(self, name):
        return getattr(self._inner, name)


def test_an_enrichment(failing, caplog):
    from mnemiq.enrichment.pipeline import enrich_structural

    source, cause = failing
    caplog.set_level(logging.DEBUG)
    snapshot = enrich_structural(_FailsAfterDiscovery(_attached(source), cause), "claims")
    records = [f"{job.id} {job.status} {job.detail}" for job in snapshot.jobs]
    _check(source, caplog, "", *records)
    assert {job.status for job in snapshot.jobs if job.kind == "profile"} == {"failed"}
    assert any(source.placeholder in line for line in _logged(caplog))  # the profile's WARNING names the source


def test_the_ci_job_with_a_postgresql_server_runs_this_module():
    """The step that gives the declared-key tests a server, and sets the switch they read, runs this module too, so
    its cases on an attached source run in CI and cannot pass by skipping."""
    workflow = Path(__file__).resolve().parents[1] / ".github" / "workflows" / "postgres-keys.yml"
    runs = [line.split() for line in workflow.read_text().splitlines() if line.lstrip().startswith("- run:")]
    step = [words for words in runs if "pytest" in words and "tests/test_pg_declared_keys.py" in words]
    assert len(step) == 1, step
    assert f"tests/{Path(__file__).name}" in step[0], step[0]


@pytest.mark.parametrize("where", ["control", "dialect"])
def test_the_sweeps_refusal_of_a_source_keeps_no_drivers_error(where, monkeypatch):
    # The sweep refuses a source it cannot open in a sentence of its own, the driver's words scrubbed in it; raised
    # after its `except`, the refusal keeps no driver's error either, which a door may not have seen.
    from mnemiq.sweep import propose, report
    from mnemiq.sweep.config import SweepConfigError

    def driver_refuses(*args, **kwargs):
        raise duckdb.IOException(f'IO Error: Unable to connect to Postgres at "{_DSN}": connection refused')

    settings = Settings()
    if where == "control":
        control = report.Control(name="current", answers="answers.json")
        attempt = lambda: report._opened(driver_refuses, settings, "the deployment", control)  # noqa: E731
    else:
        monkeypatch.setattr(propose, "baselines", lambda cfg: [(None, settings)])
        monkeypatch.setattr(propose, "load_profiles", lambda *args, **kwargs: ({}, "default"))
        monkeypatch.setattr(propose, "source_adapter", driver_refuses)
        attempt = lambda: propose._versions(None, Path("profiles.toml"), {})  # noqa: E731
    with pytest.raises(SweepConfigError) as raised:
        attempt()
    assert not _carried(_texts(raised.value), {"password": PASSWORD})
    assert raised.value.__context__ is None and "cannot be opened" in str(raised.value)
