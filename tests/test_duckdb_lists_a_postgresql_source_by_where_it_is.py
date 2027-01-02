"""DuckDB lists a PostgreSQL source by where it is: its host, port, database and service.

mnemiq gives DuckDB the rest of a source's connection string as a secret used once
(`mnemiq.adapters.duckdb.attach_postgres`): made for the ATTACH under a name of its own, each value a parameter, and
dropped once the source is attached, since nothing on the connection needs it then. DuckDB keeps what it connects by, so
each new connection to the source is still made as the string says.

DuckDB can keep a secret of the operator's too, one without a name, for every PostgreSQL connection that names none.
mnemiq connects by a source's connection string alone, so it does not start where that secret sets something the string
leaves out, and says what (`mnemiq.adapters.duckdb.refuse_an_unnamed_secret_that_adds`).

The live cases run on the server MNEMIQ_TEST_PG_KEYS_DSN names, on a world made as
`test_a_postgresql_statement_is_decided_with_its_own_operators_and_casts` makes one, some of them through a relay that
asks for the password a server trusting every connection does not (`tests/pg_relay.py`): without the server they skip, or
fail where MNEMIQ_TEST_PG_KEYS_REQUIRED is 1 (`tests/pg_server.py`). The rest need no server. No assertion shows a value
a connection string holds, only what it is.
"""

from __future__ import annotations

import contextlib
import datetime as dt
import ipaddress
import re
import socket
import time
import uuid
from pathlib import Path

import duckdb
import psycopg
import pytest
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import NameOID
from psycopg import pq
from psycopg.conninfo import conninfo_to_dict, make_conninfo

import mnemiq.adapters.duckdb as duckdb_module
import mnemiq.adapters.federated as federated_module
from mnemiq.adapters.duckdb import DuckDBAdapter, UnparseableDSN, attach_literal
from mnemiq.adapters.federated import FederatedAdapter
from mnemiq.adapters.resolve import SourceUnconfigured, adapter_for
from mnemiq.config import SourceSpec
from tests.pg_relay import Relay
from tests.pg_server import server_dsn
from tests.test_a_postgresql_statement_is_decided_with_its_own_operators_and_casts import World

SHAPES = ["alone", "federation"]
PLACE = ("host", "hostaddr", "port", "dbname", "service")


def _made_up(what: str) -> str:
    return f"madeup-{what}-{uuid.uuid4().hex[:12]}"


def _carried(text: str, values: dict[str, str]) -> list[str]:
    """The names of `values` that `text` holds; never the values themselves."""
    return [name for name, value in values.items() if value in text]


def _build(shape: str, first: str, second: str | None = None, *, limit: float | None = 30, read_only: bool = True):
    """An adapter on the source `first` alone (the catalog `src`), or on it and `second` in a federation (`fa`, `fb`)."""
    if shape == "alone":
        return DuckDBAdapter.postgres(first, read_only=read_only, statement_timeout_s=limit)
    return FederatedAdapter([SourceSpec(id=catalog, kind="postgres", target=dsn, catalog=catalog, schema="public")
                             for catalog, dsn in (("fa", first), ("fb", second or first))],
                            read_only=read_only, statement_timeout_s=limit)


def _catalogs(shape: str) -> list[str]:
    return ["src"] if shape == "alone" else ["fa", "fb"]


# ---- what DuckDB is sent, without a server ---------------------------------------------------------------------------

WAITS = "-c lock_timeout=500"  # what a source is attached again with, whatever else


class _StandIn:
    """A DuckDB connection's stand-in: keeps each statement with its parameters and the secrets made and not dropped,
    and answers what an attach asks. `stop` is a statement's place in the order sent, and whether an interrupt comes
    before or after it; `fault` a statement's beginning and what it raises; `kept` the unnamed secret's listing."""

    def __init__(self, stop=(0, ""), fault=None, kept=None) -> None:
        self.sent: list[tuple[str, dict]] = []
        self.secrets: dict[str, dict] = {}
        self.stop, self.fault, self.kept = stop, fault, kept
        self.held_when_stopped = self.held_when_closed = None
        self.closed = False

    def execute(self, sql, parameters=None):
        self.sent.append((sql, dict(parameters or {})))
        self._interrupted("before")
        if self.fault and sql.startswith(self.fault[0]):
            raise self.fault[1]
        if made := re.match(r"CREATE TEMPORARY SECRET (\w+) ", sql):
            self.secrets[made[1]] = self.sent[-1][1]
        if dropped := re.match(r"DROP SECRET IF EXISTS (\w+)$", sql):
            self.secrets.pop(dropped[1], None)
        self._interrupted("after")
        return self

    def _interrupted(self, when: str) -> None:
        if self.stop == (len(self.sent), when):
            self.held_when_stopped = len(self.secrets)
            raise KeyboardInterrupt

    def fetchone(self):
        sql = self.sent[-1][0]
        if "duckdb_secrets()" in sql:
            return self.kept
        if "secret_directory" in sql:
            return ("/kept/here",)
        if duckdb_module.FILTER_PUSHDOWN in sql:
            return (False,)
        return (8,) if "current_setting('threads')" in sql else ("0",)

    def fetchall(self):
        return []

    def cursor(self):
        return _StandIn()

    def close(self):
        self.closed, self.held_when_closed = True, len(self.secrets)

    def attached(self) -> list[tuple[dict, dict, str]]:
        """Each ATTACH sent: the settings in its text, those in the secret it names as they were given, and that name."""
        given = {re.match(r"CREATE TEMPORARY SECRET (\w+) ", sql)[1]: parameters for sql, parameters in self.sent
                 if sql.startswith("CREATE TEMPORARY SECRET ")}
        found = []
        for sql, _ in self.sent:
            if attach := re.match(r"ATTACH '((?:[^']|'')*)' AS \w+ \(TYPE POSTGRES(?:, READ_ONLY)?, "
                                  r"SECRET_STORAGE_TABLE '', SECRET (\w+)\)$", sql):
                found.append((conninfo_to_dict(attach[1].replace("''", "'")), given[attach[2]], attach[2]))
        return found


@pytest.fixture
def stand_in(monkeypatch):
    """Makes the stand-in the adapters built next connect to, in place of DuckDB and of the source's search path."""
    monkeypatch.setattr(duckdb_module, "_search_path_of", lambda dsn: ("public", None))

    def make(**given) -> _StandIn:
        con = _StandIn(**given)
        for module in (duckdb_module, federated_module):
            monkeypatch.setattr(module, "connect_duckdb", lambda **kw: con)
            monkeypatch.setattr(module, "load_extension", lambda *a, **kw: None)
            monkeypatch.setattr(module, "lock_configuration", lambda *a, **kw: None)
        return con

    return make


@pytest.mark.parametrize("read_only", [True, False], ids=["read-only", "writable"])
@pytest.mark.parametrize("limit", [None, 30], ids=["no limit", "a limit"])
@pytest.mark.parametrize("shape", SHAPES)
def test_no_statement_holds_a_value_that_is_not_of_the_place(stand_in, shape, limit, read_only):
    """Every value but the place's is a parameter of the statement that makes the secret its ATTACH names; and the two
    together are the string mnemiq attaches by, no setting lost: first as it is configured, and then with the limit, where
    there is one, and how long its connections wait for a lock."""
    values = {name: _made_up(name) for name in ("user", "password", "sslpassword", "application_name", "tenant")}
    place = {"host": "h.example", "hostaddr": "192.0.2.7", "port": "5433", "dbname": "claims"}
    rest = {"user": values["user"], "password": f"it's \"{values['password']}\" \\ %41", "sslmode": "require",
            "sslpassword": values["sslpassword"], "application_name": values["application_name"],
            "options": f"-c app.tenant_id={values['tenant']}"}
    con = stand_in()
    _build(shape, make_conninfo("", **place, **rest), limit=limit, read_only=read_only)
    assert {number: held for number, (sql, _) in enumerate(con.sent) if (held := _carried(sql, values))} == {}
    attached = con.attached()
    assert len(attached) == len(_catalogs(shape)) * 2
    pin = "-c search_path=pg_catalog,\\ pg_temp,\\ public"
    bound, connects = ("", {}) if limit is None else ("-c statement_timeout=30000 ", {"connect_timeout": "30"})
    for number, (text, secret, _) in enumerate(attached):
        options = f"{bound}{rest['options']} {pin} {WAITS}" if number % 2 else f"{rest['options']} {pin}"
        assert text == place
        assert (secret == {**rest, **connects, "options": options}) is True, "the secret is not the rest of the string"
    names = [name for *_, name in attached]
    assert len(set(names)) == len(names) and con.secrets == {}, "a secret used twice, or left"


@pytest.mark.parametrize("empty", [False, True], ids=["a value each", "each empty"])
@pytest.mark.parametrize("shape", SHAPES)
def test_every_setting_a_string_can_hold_reaches_duckdb(stand_in, shape, empty):
    """One for each keyword the libpq mnemiq reads a string by knows, the empty ones too, which libpq takes as set: the
    place and the secret are the string together, and share nothing. An unnamed secret that sets them all adds none."""
    string = {option.keyword.decode(): "" if empty else f"it's the \"{option.keyword.decode()}\" \\ %41"
              for option in pq.Conninfo.get_defaults()}
    if not empty:
        string |= {"connect_timeout": "7", "options": "-c app.tenant_id=7"}  # the two mnemiq reads
    assert len(string) > 40 and {*PLACE, "password"} < set(string)
    con = stand_in(kept=(";".join(["name=__default_postgres", "scope", *(f"{key}=redacted" for key in string)]),))
    _build(shape, make_conninfo("", **string))
    attached = con.attached()
    assert len(attached) == 2 * len(_catalogs(shape))
    for number, (text, secret, _) in enumerate(attached):
        options = [*(["-c statement_timeout=30000"] if number % 2 else []), *([string["options"]] if not empty else []),
                   "-c search_path=pg_catalog,\\ pg_temp,\\ public", *([WAITS] if number % 2 else [])]
        expected = {**string, "options": " ".join(options), **({"connect_timeout": "30"} if empty else {})}
        assert set(text) == set(PLACE) and not set(text) & set(secret)
        assert [key for key, value in expected.items() if {**secret, **text}.get(key) != value] == []
        assert set(secret) | set(text) == set(string)


@pytest.mark.parametrize("dsn,place", [("service=prod password=x", {"service": "prod"}), ("user=u password=x", {})],
                         ids=["a service", "nothing of the place"])
def test_a_string_is_listed_by_what_it_names_of_the_place(stand_in, dsn, place):
    con = stand_in()
    DuckDBAdapter.postgres(dsn, statement_timeout_s=30)
    assert [text for text, *_ in con.attached()] == [place] * 2


@pytest.mark.parametrize("shape", SHAPES)
def test_no_adapter_lives_on_with_a_secret_where_its_making_is_interrupted(stand_in, shape):
    """Interrupted before and after each statement, one at a time: the constructor raises with its connection closed, and
    the secret dropped first, but where the interrupt came at the DROP."""
    counted = stand_in()
    _build(shape, "host=h dbname=d password=x")
    drops = {number for number, (sql, _) in enumerate(counted.sent, 1) if sql.startswith("DROP SECRET")}
    held = 0
    for number in range(1, len(counted.sent) + 1):
        for when in ("before", "after"):
            con = stand_in(stop=(number, when))
            with pytest.raises(KeyboardInterrupt):
                _build(shape, "host=h dbname=d password=x")
            assert con.closed, (number, when)
            held += con.held_when_stopped
            assert con.held_when_closed == (number in drops and when == "before"), (number, when)
    # In place after the CREATE, before and after the ATTACH, and before the DROP.
    assert len(drops) == len(counted.attached()) == 2 * len(_catalogs(shape)) and held == 4 * len(drops)


@pytest.mark.parametrize("statement", ["CREATE TEMPORARY SECRET", "ATTACH", "DROP SECRET"])
@pytest.mark.parametrize("shape", SHAPES)
def test_no_adapter_lives_on_with_a_secret_where_a_statement_of_its_own_fails(stand_in, shape, statement):
    con = stand_in(fault=(statement, duckdb.InvalidInputException("made up: it fails")))
    with pytest.raises(duckdb.InvalidInputException, match="made up"):
        _build(shape, "host=h dbname=d password=x")
    sent = [sql.split(" mnemiq_")[0].split(" '")[0] for sql, _ in con.sent]
    assert con.closed and con.held_when_closed == (statement == "DROP SECRET")
    assert sent[-1] == "DROP SECRET IF EXISTS", "the secret is dropped before the error leaves"
    assert sum(sql.startswith("ATTACH") for sql in sent) == (statement != "CREATE TEMPORARY SECRET"), "attached again"


@pytest.mark.parametrize("statement", ["SELECT secret_string", "SELECT system.main.current_setting('secret_directory')"],
                         ids=["the secret", "its folder"])
@pytest.mark.parametrize("fault", [duckdb.InterruptException, duckdb.OutOfMemoryException, MemoryError])
def test_an_interrupt_or_running_out_of_memory_as_the_unnamed_secret_is_asked_for_leaves_as_it_came(stand_in, fault,
                                                                                                    statement):
    con = stand_in(fault=(statement, fault("the statement did not finish")))
    with pytest.raises(fault, match="^the statement did not finish$"):
        DuckDBAdapter.postgres("host=h dbname=d")
    assert con.closed and con.attached() == []


def test_a_string_naming_a_service_file_is_declined_as_one_whatever_secret_is_kept(stand_in):
    con = stand_in(kept=("name=__default_postgres;sslmode=require",))
    with pytest.raises(UnparseableDSN, match="names a service file"):
        DuckDBAdapter.postgres("host=h servicefile=/kept/here.conf")
    assert con.closed and con.attached() == []


def test_the_folder_of_secrets_is_named_where_duckdbs_words_name_no_file(stand_in):
    con = stand_in(fault=("SELECT secret_string", duckdb.InternalException("INTERNAL Error: made up")))
    with pytest.raises(UnparseableDSN) as raised:
        DuckDBAdapter.postgres("host=h dbname=d")
    said, words = str(raised.value).split(" DuckDB's words: ")
    assert said.endswith("move the file out of its folder (/kept/here), or make it one DuckDB can read.")
    assert words == "INTERNAL Error: made up" and con.closed and con.attached() == []


# ---- live ------------------------------------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def server() -> dict:
    """Where the server is, asked for before a live case does anything, so a case without one skips first."""
    named = conninfo_to_dict(server_dsn())
    return {"host": named.get("hostaddr") or named.get("host") or "127.0.0.1", "port": int(named.get("port") or 5432)}


@pytest.fixture(scope="module")
def world(server):
    made = World(server_dsn(), "CREATE TABLE public.here (name text); INSERT INTO public.here VALUES ('its own');")
    yield made
    made.drop()


@pytest.fixture
def relays(server, tmp_path):
    """Makes relays to the server, each with a record of its own and told what it may be given, by name."""
    made: list[Relay] = []

    def make(certificate: tuple[str, str] | None = None, **may_give: str) -> Relay:
        directory = tmp_path / f"relay-{len(made)}"
        directory.mkdir()
        made.append(Relay(server["host"], server["port"], directory, {given: name for name, given in may_give.items()},
                          certificate))
        return made[-1]

    yield make
    for relay in made:
        relay.stop()


@pytest.fixture
def secrets_kept(server, tmp_path) -> Path:
    """The directory DuckDB keeps its persistent secrets in for these cases, not made yet: a test's own, so a secret on
    the machine the tests run on changes none of them."""
    return tmp_path / "secrets"


@pytest.fixture
def build(monkeypatch, secrets_kept):
    """`_build`, on DuckDB's real connections, its secrets kept in `secrets_kept`; every adapter closed at the end."""
    for module in (duckdb_module, federated_module):
        def connected(*args, connect=module.connect_duckdb, **kw):
            con = connect(*args, **kw)
            con.execute(f"SET secret_directory = {attach_literal(str(secrets_kept))}")
            return con
        monkeypatch.setattr(module, "connect_duckdb", connected)
    opened: list = []

    def make(*args, **kw):
        opened.append(_build(*args, **kw))
        return opened[-1]

    yield make
    for adapter in opened:
        adapter.close()


@pytest.fixture
def scanner(server, secrets_kept):
    """A DuckDB connection of the test's own, with the scanner loaded and the same directory of secrets."""
    with duckdb.connect() as con:
        con.execute(f"SET secret_directory = {attach_literal(str(secrets_kept))}")
        duckdb_module.load_extension(con, "postgres", local_only=False)
        yield con


def _through(relay: Relay, world: World, **settings) -> str:
    """The reader's string to `world` through `relay`, with `settings`."""
    return make_conninfo(world.as_reader, host="127.0.0.1", port=relay.port, **settings)


def _rows(adapter, catalog: str) -> list[tuple]:
    return adapter.execute(f"SELECT name FROM {'' if catalog == 'src' else f'{catalog}.public.'}here")


def _source_says(adapter, catalog: str, statement: str):
    """The one value `statement` answers on a connection to `catalog`, read on a cursor closed after it."""
    with contextlib.closing(adapter._con.cursor()) as cursor:
        ((value,),) = cursor.execute(f"SELECT * FROM postgres_query('{catalog}', $q${statement}$q$)").fetchall()
        return value


def test_the_relay_tells_the_password_it_was_told_of_from_another_and_from_none(world, relays, monkeypatch):
    """What each case below reads of a connection, on connections made here."""
    for variable in ("PGPASSWORD", "PGPASSFILE"):
        monkeypatch.delenv(variable, raising=False)
    first, second = _made_up("first"), _made_up("second")
    relay = relays(first=first, second=second)
    for given in ({"password": second}, {"password": first}, {"password": first + "x"}):
        psycopg.connect(_through(relay, world, **given)).close()
    with pytest.raises(psycopg.OperationalError, match="no password supplied"):
        psycopg.connect(_through(relay, world, passfile="/dev/null"))
    until = time.monotonic() + 10
    while len(relay.seen()) < 4 and time.monotonic() < until:  # a client with none to give ends before its record is made
        time.sleep(0.01)
    assert [each["gave"] for each in relay.seen()] == ["second", "first", "another", None]


@pytest.mark.parametrize("shape", SHAPES)
def test_duckdb_lists_a_source_by_its_place_alone(world, relays, build, tmp_path, shape):
    values = {name: _made_up(name) for name in ("password", "sslpassword", "application_name", "tenant")}
    relay = relays(ours=values["password"])
    dsn = _through(relay, world, password=values["password"], sslpassword=values["sslpassword"],
                   application_name=values["application_name"], options=f"-c app.tenant_id={values['tenant']}")
    adapter = build(shape, dsn)
    assert [_rows(adapter, catalog) for catalog in _catalogs(shape)] == [[("its own",)]] * len(_catalogs(shape))
    assert {each["gave"] for each in relay.seen()} == {"ours"}
    values["user"] = world.reader
    con, written = adapter._con.cursor(), tmp_path / "listed.csv"
    with pytest.raises(duckdb.PermissionException):  # no file is written on this connection
        con.execute(f"COPY (SELECT * FROM duckdb_databases()) TO {attach_literal(str(written))}")
    assert not written.exists()
    listed = {"the function": con.execute("SELECT * FROM duckdb_databases()").fetchall(),
              "the view": con.execute("SELECT * FROM duckdb_databases").fetchall(),
              "the pragma": con.execute("PRAGMA database_list").fetchall()}
    assert all(world.name in str(rows) for rows in listed.values()), "the source is listed in each"
    assert {name: held for name, rows in listed.items() if (held := _carried(str(rows), values))} == {}
    paths = con.execute("SELECT path FROM duckdb_databases() WHERE type = 'postgres'").fetchall()
    place = {"host": "127.0.0.1", "port": str(relay.port), "dbname": world.name}
    assert ([conninfo_to_dict(path) for path, in paths] == [place] * len(_catalogs(shape))) is True


@pytest.mark.parametrize("shape", SHAPES)
def test_no_secret_can_be_named_while_the_source_is_attached(world, relays, build, monkeypatch, shape):
    """None of mnemiq's is there by the name it was made under, and a listener an ATTACH names one to receives nothing; a
    secret the test makes on the same connection is found, and arrives. Nothing can be attached at all once an adapter's
    external access is off, so it is left on here."""
    names: list[str] = []
    for module in (duckdb_module, federated_module):
        def watched(*args, connect=module.connect_duckdb, **kw):
            return _Watched(connect(*args, **kw), names)
        monkeypatch.setattr(module, "connect_duckdb", watched)
        monkeypatch.setattr(module, "external_access_off", lambda con: None)
    adapter = build(shape, world.as_reader)
    assert _rows(adapter, _catalogs(shape)[0]) == [("its own",)]
    listener = relays(mine="mine")
    con = adapter._con.cursor()
    assert con.execute("SELECT name FROM duckdb_secrets()").fetchall() == []
    to_the_listener = f"ATTACH 'host=127.0.0.1 port={listener.port} dbname={world.name}' AS z (TYPE postgres, SECRET "
    for name in names:
        with pytest.raises(duckdb.BinderException, match="not found"):
            con.execute(f"{to_the_listener}{name})")
    assert listener.seen() == []
    con.execute(f"CREATE TEMPORARY SECRET mine (TYPE postgres, user '{world.reader}', password 'mine')")
    con.execute(f"{to_the_listener}mine)")
    assert [each["gave"] for each in listener.seen()] == ["mine"]
    assert len(names) == 2 * len(_catalogs(shape)), "each ATTACH is given a secret of its own"


class _Watched:
    """A DuckDB connection that keeps the name of each secret made on it."""

    def __init__(self, con, names: list[str]) -> None:
        self._con, self._names = con, names

    def __getattr__(self, name):
        return getattr(self._con, name)

    def execute(self, sql, *args):
        if made := re.match(r"CREATE TEMPORARY SECRET (\w+) ", sql):
            self._names.append(made[1])
        return self._con.execute(sql, *args)


PASSWORDS = {"quotes": "it's \"q\" '' x", "spaces": " two  words ", "backslashes": r"a\b\\c\'d", "percent signs": "1%25%41 p%",
             "a line break": "a\nb", "semicolons and dollars": "{a};$$b$1;$password;--c /* d", "other scripts": "pässwörd-пароль",
             "1,800 characters": "eyJ" + "x9-_" * 449 + "z"}


@pytest.mark.parametrize("password", PASSWORDS)
@pytest.mark.parametrize("shape", SHAPES)
def test_the_source_is_given_the_password_as_the_string_has_it(world, relays, build, shape, password):
    relay = relays(ours=PASSWORDS[password])
    adapter = build(shape, _through(relay, world, password=PASSWORDS[password]))
    assert [_rows(adapter, catalog) for catalog in _catalogs(shape)] == [[("its own",)]] * len(_catalogs(shape))
    given = [each["gave"] for each in relay.seen()]
    assert len(given) > 2 and set(given) == {"ours"}, given


SESSION = ("SELECT concat_ws('|', current_user, pg_catalog.current_setting('application_name'), "
           "pg_catalog.current_setting('app.tenant_id', true), pg_catalog.current_setting('statement_timeout'), "
           "pg_catalog.current_setting('search_path')) AS session")


@pytest.mark.parametrize("case", ["no password", "options and an application name", "a service", "a password file",
                                  "several hosts"])
@pytest.mark.parametrize("shape", SHAPES)
def test_a_session_is_what_the_string_says(world, server, relays, build, monkeypatch, tmp_path, shape, case):
    """By what the source reports of it, and for a password by what arrived."""
    password = _made_up("password")
    relay = relays(ours=password)
    plain = {"host": "127.0.0.1", "port": relay.port, "dbname": world.name, "user": world.reader}
    name, tenant, arrives = "", None, {"ours"}
    if case == "no password":  # to the server itself, which asks for none
        dsn, arrives = make_conninfo("", **{**plain, "host": server["host"], "port": server["port"]}), set()
    elif case == "options and an application name":
        name, tenant = "it's an \"app\"", "it's two"
        dsn = make_conninfo("", **plain, password=password, application_name=name,
                            options=r"-c app.tenant_id=it's\ two")
    elif case == "a service":
        name, tenant, services = "of the service", "7", tmp_path / "services.conf"
        services.write_text("[here]\n" + "".join(f"{key}={value}\n" for key, value in plain.items())
                            + f"application_name={name}\noptions=-c app.tenant_id=7\n")
        monkeypatch.setenv("PGSERVICEFILE", str(services))
        dsn = make_conninfo("", service="here", password=password)
    elif case == "a password file":
        kept = tmp_path / "passwords"
        kept.write_text(f"127.0.0.1:{relay.port}:{world.name}:{world.reader}:{password}\n")
        kept.chmod(0o600)
        dsn = make_conninfo("", **plain, passfile=str(kept))
    else:
        dsn = make_conninfo("", **{**plain, "host": "127.0.0.1,127.0.0.1", "port": f"{_closed_port()},{relay.port}"},
                            password=password)
    adapter = build(shape, dsn)
    session = "|".join(part for part in (world.reader, name, tenant, "30s", "pg_catalog, pg_temp, \"$user\", public")
                       if part is not None)
    assert [_source_says(adapter, catalog, SESSION) for catalog in _catalogs(shape)] == [session] * len(_catalogs(shape))
    assert {each["gave"] for each in relay.seen()} == arrives


def _closed_port() -> int:
    """A port on this machine nothing listens on: a connect to it is refused at once."""
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


@pytest.fixture(scope="module")
def certificates(tmp_path_factory) -> dict[str, str]:
    """A made-up authority, a certificate it signed for 127.0.0.1 with its key, and another authority."""
    directory, now = tmp_path_factory.mktemp("tls"), dt.datetime.now(dt.UTC)

    def signed(subject: str, issuer: str, public, key, *extensions) -> bytes:
        def named(of: str) -> x509.Name:
            return x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, of)])
        certificate = (x509.CertificateBuilder().subject_name(named(subject)).issuer_name(named(issuer))
                       .public_key(public).serial_number(x509.random_serial_number())
                       .not_valid_before(now - dt.timedelta(hours=1)).not_valid_after(now + dt.timedelta(days=1)))
        for extension, critical in extensions:
            certificate = certificate.add_extension(extension, critical)
        return certificate.sign(key, hashes.SHA256()).public_bytes(serialization.Encoding.PEM)

    authority, other, key = (ec.generate_private_key(ec.SECP256R1()) for _ in range(3))
    is_authority = (x509.BasicConstraints(ca=True, path_length=None), True)
    made = {
        "authority": signed("made up", "made up", authority.public_key(), authority, is_authority),
        "another": signed("another", "another", other.public_key(), other, is_authority),
        "certificate": signed("source", "made up", key.public_key(), authority, (x509.SubjectAlternativeName(
            [x509.IPAddress(ipaddress.ip_address("127.0.0.1"))]), False)),
        "key": key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                                 serialization.NoEncryption()),
    }
    for name, content in made.items():
        (directory / f"{name}.pem").write_bytes(content)
    return {name: str(directory / f"{name}.pem") for name in made}


TLS = {  # the relay speaks TLS, what the string adds, and libpq's words for the refusal, None where it connects
    "verify-full, its authority and name": (True, {"sslmode": "verify-full", "sslrootcert": "authority"}, None),
    "verify-full, another authority": (True, {"sslmode": "verify-full", "sslrootcert": "another"},
                                       "certificate verify failed"),
    "verify-full, another host name": (True, {"sslmode": "verify-full", "sslrootcert": "authority",
                                              "host": "elsewhere.example", "hostaddr": "127.0.0.1"}, "does not match"),
    "require, a server without TLS": (False, {"sslmode": "require"}, "server does not support SSL"),
}


@pytest.mark.parametrize("case", TLS)
@pytest.mark.parametrize("shape", SHAPES)
def test_duckdbs_own_connection_is_held_to_the_strings_tls(world, relays, build, certificates, monkeypatch, shape, case):
    """The connection mnemiq reads the search path on is left out, so the one refused is DuckDB's."""
    speaks, added, refusal = TLS[case]
    monkeypatch.setattr(duckdb_module, "_search_path_of", lambda dsn: ("public", None))
    password = _made_up("password")
    relay = relays((certificates["certificate"], certificates["key"]) if speaks else None, ours=password)
    dsn = make_conninfo(_through(relay, world, password=password),
                        **{key: certificates.get(value, value) for key, value in added.items()})
    if refusal is None:
        adapter = build(shape, dsn)
        assert _rows(adapter, _catalogs(shape)[0]) == [("its own",)]
        assert {(each["tls"], each["gave"]) for each in relay.seen()} == {(True, "ours")}
    else:
        with pytest.raises(duckdb.IOException, match=f"Unable to connect to Postgres[^$]*{refusal}"):
            build(shape, dsn)
        assert relay.seen() == []  # refused before it is given anything


@pytest.mark.parametrize("shape", SHAPES)
def test_a_connection_made_after_the_source_ended_the_others_is_the_strings(world, relays, build, shape):
    password = _made_up("password")
    relay = relays(ours=password)
    adapter = build(shape, _through(relay, world, password=password))
    catalog = _catalogs(shape)[0]
    assert _rows(adapter, catalog) == [("its own",)]
    before = len(relay.seen())
    with psycopg.connect(world.dsn, autocommit=True) as admin:
        ended = admin.execute("SELECT pg_terminate_backend(pid, 5000) FROM pg_stat_activity WHERE usename = %s",
                              [world.reader]).fetchall()
    assert ended and set(ended) == {(True,)}
    assert [_rows(adapter, catalog) for _ in range(3)] == [[("its own",)]] * 3
    assert {each["gave"] for each in relay.seen()[before:]} == {"ours"}


def test_two_sources_with_one_user_are_each_given_their_own_password(world, relays, build):
    passwords = {"first": _made_up("first"), "second": _made_up("second")}
    relay = relays(**passwords)
    adapter = build("federation", *(_through(relay, world, password=password, application_name=name)
                                    for name, password in passwords.items()))
    before = len(relay.seen())
    held = [adapter._con.cursor() for _ in range(3)]
    for cursor in held:  # each holds a connection of each source, so the next opens its own
        cursor.execute("BEGIN")
        for catalog in ("fb", "fa"):
            cursor.execute(f"SELECT * FROM postgres_query('{catalog}', 'SELECT 1 AS one')").fetchall()
    for cursor in held:
        cursor.execute("COMMIT")
        cursor.close()
    given = [(each["application_name"], each["gave"]) for each in relay.seen()]
    assert set(given) == {("first", "first"), ("second", "second")}
    assert {name for name, _ in given[before:]} == {"first", "second"}, "no connection was made after the attach"


@pytest.mark.parametrize("moment", ["attaching", "a later statement"])
@pytest.mark.parametrize("door", ["as mnemiq raises it", "before mnemiq reads it"])
@pytest.mark.parametrize("shape", SHAPES)
def test_a_refused_connect_names_the_source_and_nothing_else_of_its_string(world, relays, build, monkeypatch, tmp_path,
                                                                           shape, door, moment):
    """In mnemiq's error, which names the source by its place in words of its own; and in the scanner's before mnemiq
    rewrites it (`source_faults`), which quotes the place alone."""
    relay = relays()
    values = {name: _made_up(name) for name in ("password", "application_name", "tenant")}
    (tmp_path / "services.conf").write_text("[here]\nclient_encoding=UTF8\n")
    monkeypatch.setenv("PGSERVICEFILE", str(tmp_path / "services.conf"))
    monkeypatch.setattr(duckdb_module, "_search_path_of", lambda dsn: ("public", None))
    if door == "before mnemiq reads it":
        monkeypatch.setattr(duckdb_module, "source_faults", lambda *a, **kw: contextlib.nullcontext())
    dsn = _through(relay, world, service="here", password=values["password"], options=f"-c app.x={values['tenant']}",
                   application_name=values["application_name"])
    adapter = build(shape, dsn) if moment == "a later statement" else None
    if adapter:
        assert _rows(adapter, _catalogs(shape)[0]) == [("its own",)]
    relay.stop()
    with pytest.raises(Exception) as raised:
        for _ in range(4):  # the pool finds each of its connections gone, then connects anew
            build(shape, dsn) if adapter is None else _rows(adapter, _catalogs(shape)[0])
    text = str(raised.value)
    assert _carried(text, {**values, "user": world.reader}) == []
    place = f"host=127.0.0.1 port={relay.port} dbname={world.name}"
    assert "Connection refused" in text and "service=here" in text
    assert all(part in text for part in place.split()), "the source is not named"
    assert ("connection string withheld" in text) == (door == "as mnemiq raises it")


@pytest.mark.parametrize("database", [{}, {"dbname": "nowhere"}], ids=["by the same place", "naming a database too"])
def test_a_source_is_named_once_beside_one_attached_by_its_host_and_port(world, server, build, monkeypatch, database):
    """The whole message for a second source mnemiq's own first connection is refused by."""
    monkeypatch.setenv("PGDATABASE", world.name)
    with pytest.raises(UnparseableDSN) as raised:
        build("federation", make_conninfo("", **server, user=world.reader),
              make_conninfo("", **server, user=_made_up("user"), **database))
    place = " ".join(f"{key}={value}" for key, value in {**server, **database}.items())
    assert str(raised.value) == (
        "source 'fb': this engine could not read the search path a connection to the Postgres source at <connection "
        f"string withheld: {place}> gets, which a connection of its own reads before the source is attached: that "
        "connection failed, the source refusing it or not answering it. So it does not attach the source with pg_catalog "
        "alone on the path in place of the schemas the path names; start once the source accepts the connection")


def test_the_scanners_secret_takes_every_setting_a_string_can_hold(scanner):
    """Each keyword the libpq mnemiq reads a string by knows, but for the place's, which stay in the ATTACH."""
    keywords = [option.keyword.decode() for option in pq.Conninfo.get_defaults()]
    assert {*PLACE, "password", "options"} < set(keywords)
    value = "it's \"x\" \\ %41"
    refused = []
    for keyword in keywords:
        try:
            scanner.execute(f"CREATE OR REPLACE TEMPORARY SECRET taken (TYPE postgres, {keyword} $value)", {"value": value})
        except duckdb.Error:
            refused.append(keyword)
            continue
        (listed,) = scanner.execute("SELECT secret_string FROM duckdb_secrets() WHERE name = 'taken'").fetchone()
        assert f";{keyword}=" in listed, keyword
    assert set(refused) <= set(PLACE)


@pytest.mark.parametrize("shape", SHAPES)
def test_a_setting_the_scanner_does_not_know_is_refused_by_name(world, build, monkeypatch, shape):
    """One a later libpq reads, say: it is not left out in silence."""
    read, value = duckdb_module._as_libpq_reads, _made_up("setting")
    monkeypatch.setattr(duckdb_module, "_as_libpq_reads", lambda dsn: {**read(dsn), "a_later_setting": value})
    with pytest.raises(duckdb.Error, match="a_later_setting") as raised:
        build(shape, world.as_reader)
    assert _carried(str(raised.value), {"value": value}) == []


# ---- the secret DuckDB keeps without a name on the machine mnemiq runs on --------------------------------------------

def _keep(scanner, settings: str, name: str = "") -> None:
    """Has DuckDB keep a secret for PostgreSQL in its directory of them, the one without a name unless `name` is given."""
    scanner.execute(f"CREATE PERSISTENT SECRET {name} (TYPE postgres{', ' if settings else ''}{settings})")
    assert scanner.execute("SELECT name FROM duckdb_secrets() WHERE persistent").fetchall() == [
        (name or "__default_postgres",)]


def _refusal(build, *args, **kw) -> str:
    """What mnemiq says as it refuses to start, or a failure saying what it read where it does start."""
    with pytest.raises(UnparseableDSN) as raised:
        adapter = build(*args, **kw)
        catalog = _catalogs(args[0])[0]
        pytest.fail(f"attached: it reads {_rows(adapter, catalog)}", pytrace=False)
    return str(raised.value)


ADDS = {  # what the secret sets beside a string naming its place, user and password; and what mnemiq names of it
    "an sslmode": ("sslmode 'disable'", "(sslmode)"),
    "two settings beside the string's own": ("host 'elsewhere.example', sslmode 'disable', application_name 'x'",
                                             "(application_name, sslmode)"),
    "a whole string of its own": ("uri 'host=elsewhere.example'", "(uri)"),
    "a value holding what looks like a setting": ("user 'x;hostaddr=192.0.2.7'", "(hostaddr)"),
}


@pytest.mark.parametrize("case", ADDS)
@pytest.mark.parametrize("shape", SHAPES)
def test_an_unnamed_secret_that_adds_to_the_string_stops_the_start(world, scanner, build, shape, case):
    settings, named = ADDS[case]
    _keep(scanner, settings)
    said = _refusal(build, shape, make_conninfo(world.as_reader, password="x"))
    assert named in said and "DROP PERSISTENT SECRET __default_postgres" in said
    assert "elsewhere.example" not in said and "192.0.2.7" not in said, "a value of the secret's is shown"
    assert said.startswith("source 'fa': ") == (shape == "federation")


@pytest.mark.parametrize("remedy", ["the setting in the string", "the secret dropped"])
@pytest.mark.parametrize("shape", SHAPES)
def test_what_the_message_says_to_do_starts_mnemiq(world, scanner, build, shape, remedy):
    _keep(scanner, "sslmode 'require'")  # which this server cannot meet, were it used
    dsn = world.as_reader
    assert "(sslmode)" in _refusal(build, shape, dsn)
    if remedy == "the secret dropped":
        scanner.execute("DROP PERSISTENT SECRET __default_postgres")
    else:
        dsn = make_conninfo(dsn, sslmode="prefer")
    assert _rows(build(shape, dsn), _catalogs(shape)[-1]) == [("its own",)]


@pytest.mark.parametrize("shape", SHAPES)
def test_a_connect_timeout_counts_where_mnemiq_sets_none(world, scanner, build, shape):
    _keep(scanner, "connect_timeout '3'")
    assert "(connect_timeout)" in _refusal(build, shape, world.as_reader, limit=None)


def test_a_piece_of_a_value_is_not_shown_as_a_setting(world, scanner, build):
    value = _made_up("piece")
    _keep(scanner, f"user 'x;{value}=y'")
    said = _refusal(build, "alone", world.as_reader)
    assert _carried(said, {"a piece of a value": value}) == [] and "not shown here" in said


def test_a_source_that_does_not_start_is_named_as_for_any_configuration_error(world, scanner, build):
    _keep(scanner, "sslmode 'disable'")
    with pytest.raises(SourceUnconfigured, match=r"^source 'claims': .*\(sslmode\)"):
        adapter_for(SourceSpec(id="claims", kind="postgres", target=world.as_reader, catalog="src", schema="public"))


ADDS_NOTHING = {  # the secret's settings and its name
    "settings the string names": ("host 'elsewhere.example', port '1', user 'another', password 'another', "
                                  "database 'another'", ""),
    "settings mnemiq sets itself": ("options '-c app.tenant_id=7', connect_timeout '3'", ""),
    "no setting": ("", ""),
    "a secret that has a name": ("application_name 'another'", "kept"),
}


@pytest.mark.parametrize("case", ADDS_NOTHING)
@pytest.mark.parametrize("shape", SHAPES)
def test_a_secret_that_adds_nothing_changes_nothing(world, relays, scanner, build, shape, case):
    """The session is the string's."""
    _keep(scanner, *ADDS_NOTHING[case])
    password = _made_up("password")
    relay = relays(ours=password)
    adapter = build(shape, _through(relay, world, password=password))
    for catalog in _catalogs(shape):
        assert _source_says(adapter, catalog, SESSION) == f"{world.reader}||30s|pg_catalog, pg_temp, \"$user\", public"
    assert {each["gave"] for each in relay.seen()} == {"ours"}


@pytest.mark.parametrize("shape", SHAPES)
def test_a_machine_with_no_directory_of_secrets_is_given_none(world, build, secrets_kept, shape):
    assert _rows(build(shape, world.as_reader), _catalogs(shape)[0]) == [("its own",)]
    assert not secrets_kept.exists()


@pytest.mark.parametrize("how", ["cut short", "readable by others"])
@pytest.mark.parametrize("shape", SHAPES)
def test_a_secret_file_duckdb_cannot_read_stops_the_start_and_is_named(world, scanner, build, secrets_kept, shape, how):
    """Any of them: DuckDB reads them all to answer which it keeps."""
    _keep(scanner, "application_name 'kept'", name="kept")
    (file,) = secrets_kept.iterdir()
    if how == "cut short":
        file.write_bytes(file.read_bytes()[:20])
    else:
        file.chmod(0o644)
    said = _refusal(build, shape, world.as_reader)
    assert str(file) in said and f"move the file out of its folder ({secrets_kept})" in said


@pytest.fixture
def other(server):
    """Another database and another user on the same server."""
    made = World(server_dsn())
    yield made
    made.drop()


LEFT_OUT = {  # what the string leaves out, what gives libpq it, and what the secret says instead
    "the database, PGDATABASE": (["dbname"], lambda w: {"PGDATABASE": w.name}, lambda o: f"database '{o.name}'"),
    "the user and password, PGUSER and PGPASSWORD": (
        ["user", "password"], lambda w: {"PGUSER": w.reader, "PGPASSWORD": "x"},
        lambda o: f"user '{o.reader}', password 'y'"),
    "the database, a service": (["dbname"], lambda w: {"PGSERVICE": "here"}, lambda o: f"database '{o.name}'"),
}


@pytest.mark.parametrize("kept", [True, False], ids=["with the secret", "a control, without it"])
@pytest.mark.parametrize("case", LEFT_OUT)
@pytest.mark.parametrize("shape", SHAPES)
def test_the_source_attached_is_the_one_mnemiqs_first_connection_reached(world, other, scanner, build, monkeypatch,
                                                                         tmp_path, shape, case, kept):
    """What the string leaves out libpq fills, for mnemiq's own first connection to the source: mnemiq starts as the user
    and on the database that connection reached, and not at all beside a secret that names others."""
    leaves, fills, says = LEFT_OUT[case]
    if kept:
        _keep(scanner, says(other))
    (tmp_path / "services.conf").write_text(f"[here]\ndbname={world.name}\n")
    monkeypatch.setenv("PGSERVICEFILE", str(tmp_path / "services.conf"))
    for name, value in fills(world).items():
        monkeypatch.setenv(name, value)
    whole = {**conninfo_to_dict(world.as_reader), "password": "x"}
    dsn = make_conninfo("", **{key: value for key, value in whole.items() if key not in leaves})
    who = "SELECT current_user || ' in ' || current_database() AS who"
    if kept:
        with pytest.raises(UnparseableDSN) as raised:
            there = _source_says(build(shape, dsn), _catalogs(shape)[-1], who)
            pytest.fail("attached: " + ("as another user" if other.reader in there else
                                        "another database" if other.name in there else "the string's own"),
                        pytrace=False)
        assert f"({', '.join(sorted(leaves))})" in str(raised.value)
    else:
        adapter = build(shape, dsn)
        for catalog in _catalogs(shape):
            assert _source_says(adapter, catalog, who) == f"{world.reader} in {world.name}"


@pytest.mark.parametrize("shape", SHAPES)
def test_an_address_only_the_unnamed_secret_gives_is_never_connected_to(world, relays, scanner, build, monkeypatch, shape):
    """The string names a host no address is known for, and the secret an address, the relay's, which no connection comes
    to. The connection mnemiq reads the search path on is left out, since it would find no such host."""
    relay = relays()
    monkeypatch.setattr(duckdb_module, "_search_path_of", lambda dsn: ("public", None))
    dsn = make_conninfo(_through(relay, world, password=_made_up("password")), host="elsewhere.invalid")
    with pytest.raises(duckdb.IOException, match="could not translate host name"):  # a control, without the secret
        build(shape, dsn)
    _keep(scanner, "hostaddr '127.0.0.1'")
    with pytest.raises(UnparseableDSN, match=r"\(hostaddr\)"):
        build(shape, dsn)
        pytest.fail(f"attached: {len(relay.seen())} connections came to the secret's address", pytrace=False)
    assert len(relay.seen()) == 0


@pytest.mark.parametrize("shape", SHAPES)
def test_a_refusal_comes_before_the_source_is_connected_to(world, relays, scanner, build, shape):
    """The first source of a federation, whose string names the setting, is attached by then; the second is not reached."""
    _keep(scanner, "sslmode 'prefer'")
    relay = relays()
    whole, lacking = (_through(relay, world, password="x", application_name=name, **settings)
                      for name, settings in (("whole", {"sslmode": "prefer"}), ("lacking", {})))
    with pytest.raises(UnparseableDSN, match=r"\(sslmode\)") as raised:
        build(shape, *([lacking] if shape == "alone" else [whole, lacking]))
    assert str(raised.value).startswith("source 'fb': ") == (shape == "federation")
    assert {each["application_name"] for each in relay.seen()} == (set() if shape == "alone" else {"whole"})


@pytest.mark.parametrize("shape", SHAPES)
def test_a_host_no_address_is_known_for_is_refused_by_the_setting_the_secret_adds(world, scanner, build, shape):
    """And as before where no secret is kept: the connection that reads the search path failed."""
    dsn = make_conninfo(world.as_reader, host="elsewhere.invalid")
    assert "could not read the search path" in _refusal(build, shape, dsn)
    _keep(scanner, "hostaddr '127.0.0.1'")
    assert "(hostaddr)" in _refusal(build, shape, dsn)


@pytest.mark.parametrize("shape", SHAPES)
def test_the_unnamed_secret_is_found_where_duckdb_keeps_it_by_default(world, server, monkeypatch, tmp_path, shape):
    """In the home directory of who runs mnemiq, no directory of secrets set."""
    extensions = Path(duckdb.connect().execute("SELECT current_setting('extension_directory')").fetchone()[0]
                      or Path.home() / ".duckdb" / "extensions")
    monkeypatch.setenv("HOME", str(tmp_path))
    for module in (duckdb_module, federated_module):
        def connected(*args, connect=module.connect_duckdb, **kw):
            con = connect(*args, **kw)
            con.execute(f"SET extension_directory = {attach_literal(str(extensions))}")
            return con
        monkeypatch.setattr(module, "connect_duckdb", connected)
    with contextlib.closing(duckdb_module.connect_duckdb(local_only=False)) as con:
        duckdb_module.load_extension(con, "postgres", local_only=False)
        con.execute("CREATE PERSISTENT SECRET (TYPE postgres, sslmode 'disable')")
    assert list((tmp_path / ".duckdb" / "stored_secrets").iterdir())
    assert "(sslmode)" in _refusal(_build, shape, world.as_reader)


def test_the_ci_job_with_a_postgresql_server_runs_this_module():
    workflow = Path(__file__).resolve().parents[1] / ".github" / "workflows" / "postgres-keys.yml"
    runs = [line.split() for line in workflow.read_text().splitlines() if line.lstrip().startswith("- run:")]
    assert any(f"tests/{Path(__file__).name}" in run for run in runs), runs
