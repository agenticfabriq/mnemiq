"""Credentials taken out of a source's own words before the model reads them (M96).

A source's error is shown to the model on purpose -- it is the repair's whole input -- and a
model can copy what it is shown into a string literal of its SQL, which reaches the caller. A
connection string has no repair value, so it is not shown: text the model never sees it cannot
launder. Two grammars, never a guess at what looks secret:

  * URI userinfo (RFC 3986): everything between `scheme://` and the last `@` before whitespace,
    `?` or `#` -- `postgresql://svc:pw@10.2.0.7/db` becomes `postgresql://***@10.2.0.7/db`. The
    last `@`, and across a `/`, so an unencoded `@` or `/` in a password is not left half-shown.
    A `@` in a URL's path is over-read as userinfo, which shows less, never more.
  * a password field: a key ending in `password`, `passwd` or `pwd` (so `PGPASSWORD` and
    `db_password` too, never `passwordless`), optionally quoted, then `=` or `:`, then its value
    read by the value's own grammar -- quoted ('...' or "..."), braced as ODBC writes `{a;b}` (with
    `}}` a literal brace), or a bare token running to the next UNESCAPED whitespace, as libpq reads
    an unquoted value -- so it may hold `=`, `;`, `&`, `,`, braces or quotes, and a backslash-escaped
    space does not end it. ODBC and a JDBC query end a value at `;` or `&`, libpq does not, and the text cannot say
    which it is: so a bare value is read to whitespace, and an ODBC or JDBC tail after the
    password (`;Server=s`) is scrubbed with it (Codex's review of #125: `password=abc;TOPSECRET`
    showed `TOPSECRET`). Whitespace after the separator is
    skipped, as libpq skips it -- whose grammar spells an empty value `''`, so in
    `password= host=h` the password IS `host=h`, and it is scrubbed. Where the grammar is
    ambiguous this reads more as secret, never less: a scrubber's error should hide repair input,
    not show a credential.

A connection string never reaches the model, the caller or the log: `withhold_connection_strings`
takes it out where a driver's error enters mnemiq (`withhold_from`, at each adapter's connect and
call), so every text made from that error, the server log's `ExecutionError.full_text` among them,
names the source by host and database and carries no user, password or option.

The access policy is the other thing a source's words can carry (Codex's reviews of #152 and #153).
The source runs the policy's rewrite, so under a policy `policy_safe_detail` lets the model read the
engine's error class and nothing else of the source's. Same log rule: the operator reads it all.
"""

from __future__ import annotations

import re
import traceback
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager

_URI_USERINFO = re.compile(r"(?P<scheme>\b[A-Za-z][A-Za-z0-9+.\-]*://)[^\s?#]+@")
_PASSWORD_KEY = re.compile(r"(?i)[\"']?\b\w*(?:password|passwd|pwd)[\"']?\s*[=:]")
_BARE_END = frozenset(" \t\r\n")


def scrub_credentials(text: str) -> str:
    """`text` with URI userinfo and password fields replaced by `***`."""
    text = _URI_USERINFO.sub(lambda m: f"{m['scheme']}***@", text)
    out: list[str] = []
    done = 0
    for key in _PASSWORD_KEY.finditer(text):
        if key.start() < done:
            continue
        start = key.end()
        value = start
        while value < len(text) and text[value].isspace():  # any, newlines too, as libpq
            value += 1
        end = _value_end(text, value)
        if end is None:
            continue
        out.append(text[done:value] + "***")
        done = end
    out.append(text[done:])
    return "".join(out)


def _value_end(text: str, value: int) -> int | None:
    """Where the value beginning at `value` ends, or None where the field has no value."""
    if value >= len(text):
        return None
    opener = text[value]
    if opener in "'\"":
        end = value + 1
        while end < len(text) and text[end] != opener:
            end += 2 if text[end] == "\\" else 1
        return min(end + 1, len(text))
    if opener == "{":
        end = value + 1
        while end < len(text):
            if text[end] == "}":
                if text[end + 1:end + 2] == "}":  # ODBC's escaped brace, inside the value
                    end += 2
                    continue
                return end + 1
            end += 1
        return len(text)
    end = value
    while end < len(text) and text[end] not in _BARE_END:
        end += 2 if text[end] == "\\" else 1  # libpq's backslash escape: `\ ` is in the value
    return min(end, len(text)) if end > value else None


# What a connection string becomes in a driver's error. It names where the source is -- host, port, database, service --
# and nothing of who connects or how: no user, password or option. Keys by allow-list, and a value only when it is
# plain (letters, digits and `._-:,/[]%`), so no value shown can hold a key=value pair or a URI of its own. A PostgreSQL
# source is attached by the same keys, the rest given to DuckDB apart (`mnemiq.adapters.duckdb._attach_by_its_place`).
WITHHELD = "connection string withheld"
SHOWN_KEYS = ("host", "hostaddr", "port", "dbname", "service")
_PLAIN_VALUE = re.compile(r"[\w.\-:,/\[\]%]{1,255}")
# The rest of a message that quotes a connection string this cannot read, or could not tell where one ends.
_WITHHELD_TO_THE_END = f"<{WITHHELD}, with the rest of this message>"
# Where a driver quotes a connection string, or a token of one a credential can reach, right after its own words;
# withheld from there to the end of the message wherever what follows is not a placeholder or an empty quoted string.
# The Postgres scanner's connect error quotes the string it attached by. python-oracledb's catalogue has eight messages
# that quote a token of a connect string a credential can reach, each here by its code: an alias it cannot find
# (DPY-4000, which a leading `@` with a config directory reaches, the password after the `@`), a descriptor
# (DPY-4017), a string it cannot parse (DPY-4018, which a `user/password@` string reaches), a descriptor with no
# address (DPY-2049, unquoted, to the end of its message), a protocol handler's argument, the string after
# `protocol://` (DPY-2056), a network name (DPY-3029), a protocol (DPY-4021) and an option's value it cannot read as
# one of its choices (DPY-4022, unquoted). Its other messages name parsed fields -- a service, a SID, a host, a port, a
# file -- or what the server sent, none of which a credential reaches.
_QUOTED_AFTER = (
    'Unable to connect to Postgres at "',
    'DPY-4000: unable to find "',
    'DPY-4017: invalid connect descriptor "',
    'DPY-4018: cannot parse connect string "',
    "DPY-2049: no addresses are defined in connect descriptor: ",
    'DPY-2056: registered handler for protocol "',
    'DPY-3029: "',
    'DPY-4021: invalid protocol "',
    "DPY-4022: invalid value for enumeration ",
)
# A placeholder a string was withheld to inside another placeholder, whose place holds that string's: read as one, the
# words around the inner one taken out and nothing it shows.
_PLACEHOLDER_WITHIN = re.compile(rf"(<{WITHHELD}: [^<>]*)<{WITHHELD}(?:: ([^<>]*))?>")
# DuckDB's excerpt of a statement it could not parse, a window of the statement's own text: of an ATTACH, a window of
# its connection string, which can begin or end inside the password.
_STATEMENT_EXCERPT = re.compile(r"\n+LINE \d+:")


def _placeholder(connection_string: str) -> str | None:
    """What `connection_string` is shown as: its host, port, database and service, as libpq's parser reads them; None
    where that parser cannot read it -- an Oracle connect string, an unparseable PostgreSQL one -- and nothing of it can
    be shown."""
    from psycopg.conninfo import conninfo_to_dict

    try:
        parsed = conninfo_to_dict(connection_string)
    except Exception:  # noqa: BLE001 -- its message can quote the string, and is not kept
        return None
    named = " ".join(f"{key}={parsed[key]}" for key in SHOWN_KEYS
                     if isinstance(parsed.get(key), str) and _PLAIN_VALUE.fullmatch(parsed[key]))
    return f"<{WITHHELD}: {named}>" if named else f"<{WITHHELD}>"


def shown_as(connection_string: str) -> str:
    """`connection_string` as a message of this engine's own names it: by where it is, as a driver's message quoting it
    is rewritten to (`_placeholder`), or the placeholder alone where libpq's parser cannot read it."""
    return _placeholder(connection_string) or f"<{WITHHELD}>"


def withhold_connection_strings(text: str, connection_strings: Iterable[str] = (), *,
                                statement_excerpts: bool = False) -> str:
    """`text` with no connection string in it.

    Each of `connection_strings` becomes a placeholder naming its host, port, database and service, wherever it
    appears, in every spelling a driver may quote: as given, stripped of surrounding whitespace (python-oracledb strips
    a connect string before quoting it), and either as an SQL string literal spells it (a `'` doubled). One libpq's
    parser cannot read is withheld with everything after it: the parser's own words about such a string quote pieces
    of it. Then wherever a driver quotes a string whole (`_QUOTED_AFTER`) and the string is not one of these -- the
    connection could not be asked what it attached, or the door was not told -- the text is withheld from that string
    to the end, since nothing marks where a string holding `": ` ends. With
    `statement_excerpts`, for the statements that carry a connection string (an ATTACH), DuckDB's excerpt of the
    statement goes too. Last, any credential field or URI userinfo left (`scrub_credentials`).

    Every other word stays, the driver's diagnosis above all -- `password authentication failed for user "reader"`,
    `Connection refused`, `too many connections` -- since it is what the operator acts on."""
    for string in sorted({s for s in connection_strings if s}, key=len, reverse=True):
        shown = _placeholder(string)
        spellings = (spelling for written in (string, string.strip())
                     for spelling in (written, written.replace("'", "''")) if spelling)
        for spelling in dict.fromkeys(spellings):
            at = text.find(spelling)
            if at < 0:
                continue
            if shown is None:
                return scrub_credentials(text[:at]) + _WITHHELD_TO_THE_END
            text = _PLACEHOLDER_WITHIN.sub(r"\1\2", text.replace(spelling, shown))
    if statement_excerpts and (excerpt := _STATEMENT_EXCERPT.search(text)):
        text = text[:excerpt.start()] + "\n(the statement's excerpt is withheld: the statement holds a connection string)"
    cut = None
    for words in _QUOTED_AFTER:
        start = 0
        while (at := text.find(words, start)) >= 0:
            start = at + len(words)
            # A placeholder is already the string withheld, and an empty quoted string (libpq's environment) is no
            # secret: a quote that closes at once, the message ending or going on after it. A string that only begins
            # with a quote (`"scott"/"…"@…`) is not one.
            if text.startswith(f"<{WITHHELD}", start) or (
                    words.endswith('"') and text.startswith('"', start) and text[start + 1:start + 2] in ("", ":", " ", "\n")):
                continue
            cut = start if cut is None else min(cut, start)
            break
    if cut is not None:
        return scrub_credentials(text[:cut]) + _WITHHELD_TO_THE_END
    return scrub_credentials(text)


def withhold_from(exc: BaseException, connection_strings: Iterable[str] = (), *,
                  statement_excerpts: bool = False, clear_frames: bool = False) -> None:
    """Take every connection string out of `exc`'s text, in place (`withhold_connection_strings`), and out of each
    exception it carries as its cause or context, a context `from None` suppresses included. In place, so its type,
    traceback and attributes stay, and with them each reading of it: whether the source answered, a timeout, a cancel.
    A copy raised in its stead would carry the original as its `__context__`, which hiding from a printed traceback
    does not remove.

    The text is rewritten where the exception makes it from: a driver's payload where its one argument is one -- a
    python-oracledb error's `_Error`, whose `message` is rewritten so its `full_code`, `code` and `isrecoverable`
    stay -- else its arguments. An exception whose text is made from neither keeps it; none of DuckDB's, psycopg's or
    python-oracledb's is. And a connection an exception keeps -- psycopg keeps the one a connect failed on, the password
    among its settings -- is let go, as psycopg lets it go itself when it pickles one.

    With `clear_frames`, at a door where a connection is made, the frames of each exception's traceback that have
    finished -- the driver's, below the door -- are cleared of their locals (`traceback.clear_frames`), keeping their
    file and line for a traceback: the driver's `connect` held the string as an argument, a pool's `acquire` as the
    pool's own. The frames still running hold it as mnemiq does, as an argument or a setting in memory: clearing a
    running frame is refused, and those keep theirs. A statement's door clears nothing: its errors keep their locals
    for whoever debugs them, and no frame below it holds a connection string."""
    strings = tuple(connection_strings)
    seen: set[int] = set()
    pending: list[BaseException | None] = [exc]
    while pending:
        current = pending.pop()
        if current is None or id(current) in seen:
            continue
        seen.add(id(current))
        try:
            text = str(current)
        except Exception:  # noqa: BLE001 -- a text that cannot be made shows nothing
            text = None
        if text is not None:
            clean = withhold_connection_strings(text, strings, statement_excerpts=statement_excerpts)
            if clean != text:
                _rewrite(current, clean)
        if getattr(current, "_pgconn", None) is not None:
            current._pgconn = None
        if clear_frames:
            traceback.clear_frames(current.__traceback__)
        pending += [current.__cause__, current.__context__]


def _rewrite(exc: BaseException, clean: str) -> None:
    """`exc`'s text made `clean`: in its payload when its one argument is a driver's object holding a `message`, so
    the payload's other fields stay; else as its arguments."""
    payload = exc.args[0] if len(exc.args) == 1 else None
    if payload is not None and not isinstance(payload, str) and isinstance(getattr(payload, "message", None), str):
        try:
            payload.message = clean
        except Exception:  # noqa: BLE001 -- a payload that will not take it: the arguments are replaced instead
            pass
        else:
            if str(exc) == clean:
                return
    exc.args = (clean,)


@contextmanager
def connection_strings_withheld(known: Iterable[str] = (), *, attached: Callable[[], Iterable[str]] | None = None,
                                statement_excerpts: bool = False, clear_frames: bool = False) -> Iterator[None]:
    """The door a driver's error enters mnemiq by: whatever is raised inside leaves with no connection string in it
    (`withhold_from`), so no caller has to remember to scrub one. `known` is read when the error passes, so a string
    made inside the block can join it; `attached`, where given, is asked then for the strings a connection attached
    by. `clear_frames` at a door where a connection is made: the driver's finished frames are cleared of their locals
    (`withhold_from`)."""
    try:
        yield
    except Exception as exc:
        found = list(known)
        if attached is not None:
            try:
                found += attached()
            except Exception:  # noqa: BLE001 -- not asked: the scanner's message is withheld by its shape instead
                pass
        withhold_from(exc, found, statement_excerpts=statement_excerpts, clear_frames=clear_frames)
        raise


# Each engine's own class, read only at the very start where that engine writes it, so neither
# pattern can reach into the message that follows: DuckDB begins every message with its exception
# type, letters and spaces then ` Error:`; Oracle's driver with the server's code or its own. Keyed
# on the engine, never on the text's shape -- another engine whose messages happened to begin the
# same way would hand the model whatever words led them. An engine missing here keeps nothing.
_ERROR_CLASS = {
    "duckdb": re.compile(r"(?:[A-Za-z]+ ){0,3}[A-Za-z]+ Error(?=:)"),
    "oracle": re.compile(r"(?:ORA|DPY)-\d{4,5}\b"),
}


def policy_safe_detail(detail: str | None, *, asked: str | None, executed: str,
                       dialect: str) -> str | None:
    """`detail` as the model may read it when the source ran `executed` in place of `asked`.

    Under a policy, the engine's error class (`Conversion Error`, `ORA-01722`) and nothing more;
    None where the text does not begin with `dialect`'s class. Fail-closed, because no reading of
    the rest can tell data from words. #153 tried: it cut the statement's echo and withheld text
    naming any word only the policy wrote, and Codex's review of it measured the hole -- a policy
    that raises on data with its column wrapped (`CAST(UPPER(region) AS INTEGER) > 0`) gets
    "Could not convert string 'SECRET_HIDDEN_VALUE' to INT32", a row the caller may not see, naming
    no column at all. DuckDB prints values unquoted too ("with value 31337"), and Oracle runs the
    caller's own predicate on rows the policy removes and quotes a character of them (M160), so
    neither the policy's words nor quotation marks find the data. A class is the engine's fixed
    vocabulary: it says what kind of rewrite to try and carries no row.

    Costs the repair the source's detail on every statement a policy changed -- the candidate list,
    the column a cast failed on -- and only there: most of what a repair fixes is refused by the
    decider in our own words before the source sees it. The full text is in the operator's log on
    both paths. It does not close M160's channel, which is whether an error fires at all; the
    policy fence that bounds the caller's predicates is the rewrite's, and a policy that raises on
    data stays M159's to refuse.

    `asked == executed`: the policy changed nothing and `detail` comes back untouched, so a
    benchmark, which clears every policy, sends the same bytes. No record of `asked` cannot say so,
    and counts as changed.
    """
    if detail is None or (asked is not None and asked == executed):
        return detail
    pattern = _ERROR_CLASS.get(dialect)
    found = pattern.match(detail) if pattern is not None else None
    if found is None:
        return None
    return f"Error class: {found.group(0)}. The rest of the source's message is not shown."
