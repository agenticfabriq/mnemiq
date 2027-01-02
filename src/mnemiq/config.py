from __future__ import annotations

import json
import re
import typing
from dataclasses import dataclass, field
from urllib.parse import unquote, unquote_plus, urlsplit

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, field_validator, Field, model_validator, PrivateAttr
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

# The Verity endpoint the certified pull needs, as a VALUE. It is the one that accepts `since`
# and returns a `watermark`; its sibling `/api/semantic/records` does neither, so a deployment
# pointed there either 400s on every page (at this pull's default page size) or -- at any limit
# that endpoint tolerates, 0 included, since none is then sent -- drains happily and merges a
# full dump as though it were a delta, forever (M82).
#
# A constant rather than a sentence, and the field's description is BUILT from it. Three rounds
# of review found a phrasing that defeated a prose guard: `/open` appearing somewhere is
# satisfied by a description warning against it, and `/open` appearing FIRST is satisfied by
# "/open is deprecated, set the other one". A rule about how prose goes wrong is prose.
#
# It lives here rather than beside the pull because the description needs it at class-definition
# time, and this module imports nothing from `mnemiq` -- so the pull imports it and there is no
# cycle, where the other direction would drag the contract models into settings import.
CERTIFIED_RECORDS_PATH = "/api/semantic/records/open"

DEFAULT_MODEL = "openai.gpt-5.5"
DEFAULT_EMBED_MODEL = "openai.text-embedding-3-small"
# Measured on the full Spider 2.0-lite sweep against a variance control; see
# tests/test_config.py::test_the_retrieval_k_default_is_the_measured_one.
DEFAULT_RETRIEVAL_K = 24
# The longest question every stage reads whole (M147). One constant, because the Agent falls back to it when a
# construction site passes no limit: a second copy of the number is a second thing to forget.
DEFAULT_MAX_QUESTION_CHARS = 4_000

_SECRET_HINTS = ("api_key", "dsn", "password", "secret", "connection_key")  # fields whose value is never printed in .env.example
# A URL query parameter named like one of these carries a credential: the secret fields' hints, and the words a query
# uses besides (`token`, `auth`, `sig` for a signed URL's signature, and `pwd` and `passwd` for a password).
_CREDENTIAL_HINTS = (*_SECRET_HINTS, "key", "token", "auth", "sig", "pwd", "passwd")
# Names a credential only as a whole word of the name (`pass`, `db_pass`): inside a longer word (`passfile`, `bypass`)
# it names something else.
_CREDENTIAL_WORDS = frozenset({"pass"})
_NAME_WORDS = re.compile(r"[a-z0-9]+")
_WEB_SCHEMES = ("http", "https")
_KEYWORD_PASSWORD = re.compile(r"""(?i)(?:^|\s)password\s*=\s*(?:'(?:[^'\\]|\\.)*'|\S*)""")


def names_a_credential(name: str) -> bool:
    """Whether a URL query parameter called `name` carries a credential."""
    lowered = name.lower()
    return (any(hint in lowered for hint in _CREDENTIAL_HINTS)
            or not _CREDENTIAL_WORDS.isdisjoint(_NAME_WORDS.findall(lowered)))


_HOST_CHARACTERS = re.compile(r"[\w.-]+")  # letters, digits, `_`, `.` and `-`: a name or an IPv4 address


def _reads_as_host(value: str) -> bool:
    """Whether `value`, read the standard way (`urlsplit`), has a netloc that is a host, with a port that parses if it
    has one. A host is letters, digits, `-`, `.` and `_` (a name or an IPv4 address), or a bracketed IPv6 address, its
    zone included."""
    import ipaddress

    try:
        parts = urlsplit(value)
        _ = parts.port  # raises for a port that is not a number
    except ValueError:
        return False
    host = parts.hostname
    if not host:
        return False
    if not parts.netloc.rpartition("@")[2].startswith("["):
        return _HOST_CHARACTERS.fullmatch(host) is not None
    try:
        ipaddress.IPv6Address(host)  # `hostname` drops the brackets and keeps the zone
    except ValueError:
        return False
    return True


def _split_userinfo(value: str) -> tuple[str, str | None, str]:
    """`value` cut as (its `scheme://` or nothing, its user and password or None, what follows their `@`).

    A URL is read the standard way first. When its netloc reads as a host (`_reads_as_host`: host characters or an IP
    literal, and a port that parses if there is one), that reading stands: the user and password are whatever precedes
    the netloc's `@`, and an `@` in the path, query or fragment is theirs. Otherwise (a password holding a raw `/`
    leaves a netloc such as `user:abc`, whose port does not parse, or `AbC+dE`, which is no host) they run to the last
    `@` before whitespace, `?` or `#`, the rule `mnemiq.redact` documents for a source's words, so the password is
    taken whole. With no scheme, an Easy Connect string's `user/password@host` is read by that rule too.
    """
    scheme, sep, rest = value.partition("://")
    if sep and _reads_as_host(value):
        end = re.search(r"[/?#]", rest)
        userinfo, at, _ = (rest[:end.start()] if end else rest).rpartition("@")
        return (scheme + sep, userinfo, rest[len(userinfo) + 1:]) if at else (scheme + sep, None, rest)
    prefix, rest = (scheme + sep, rest) if sep else ("", value)
    end = re.search(r"[\s?#]", rest)
    at = rest.rfind("@", 0, end.start() if end else len(rest))
    return (prefix, rest[:at], rest[at + 1:]) if at != -1 else (prefix, None, rest)


def userinfo_unplaced(value: str) -> bool:
    """Whether `value` is a URL holding an `@` that neither reading places: its netloc does not read as a host
    (`_reads_as_host`), and every `@` comes after whitespace, a `?` or a `#` (a password holding a raw `?` or `#`, or a
    broken URL)."""
    return "://" in value and "@" in value and not _reads_as_host(value) and _split_userinfo(value)[1] is None


def without_credentials(value: str, *, keyword_dsn: bool = True) -> str:
    """A URL or DSN as a message, a log or a fingerprint may show it.

    No user or password before the host's `@` (a database URL keeps its user, which names who reads and is no secret),
    as `_split_userinfo` places them; no query parameter named like a credential; and no `password=` in a keyword DSN.
    Everything else stays as written. So a URL whose netloc reads as a host and port comes back unchanged unless it
    holds a credential, an `@` in its path, query or fragment included. A URL whose netloc does not read loses
    everything up to the last `@` before whitespace, `?` or `#`, its credentials with it, even when no parser accepts
    it. With `keyword_dsn` False (`shown_url_setting`), the value is read as a URL whatever it holds: a `password=` in
    it is still taken out, and the rest is then read as a URL is, never kept whole as a keyword DSN.
    """
    if "://" not in value and _KEYWORD_PASSWORD.search(value):
        value = " ".join(_KEYWORD_PASSWORD.sub(" ", value).split())
        if keyword_dsn:
            return value
    if keyword_dsn and "://" not in value and any(c.isspace() for c in value):
        return value  # a keyword DSN with no password in it
    prefix, userinfo, rest = _split_userinfo(value)
    kept_user = ""
    if userinfo is not None:
        # A database URL keeps its user, which names who reads; a web URL's user is part of its credential. A "user"
        # holding a `/` is no user: the read ran across a path.
        user = userinfo.split(":", 1)[0]
        if prefix and prefix[:-3].lower() not in _WEB_SCHEMES and user and "/" not in user:
            kept_user = f"{user}@"
    before_fragment, hash_, fragment = rest.partition("#")
    path, question, query = before_fragment.partition("?")
    if question:
        pairs = query.split("&")
        kept = [pair for pair in pairs if not names_a_credential(unquote_plus(pair.split("=", 1)[0]))]
        if len(kept) < len(pairs):
            before_fragment = path + ("?" + "&".join(kept) if kept else "")
    if hash_:
        # A fragment written as parameters (`#access_token=...&state=...`) is read as a query is; one that is not, such
        # as `#section`, holds no parameter and stays.
        pairs = fragment.split("&")
        kept = [pair for pair in pairs
                if "=" not in pair or not names_a_credential(unquote_plus(pair.split("=", 1)[0]))]
        if len(kept) < len(pairs):
            hash_, fragment = ("#", "&".join(kept)) if kept else ("", "")
    return f"{prefix}{kept_user}{before_fragment}{hash_}{fragment}"


def shown_url(value: str) -> str:
    """A URL or DSN as a message, a log or a record may show it: `without_credentials`, or `(unreadable url)` for a URL
    holding an `@` that neither reading places (`userinfo_unplaced`, a password holding a raw `?` or `#`), since which
    part of it is the password cannot be told."""
    return "(unreadable url)" if userinfo_unplaced(value) else without_credentials(value)


def shown_url_setting(value: str) -> str:
    """A URL setting's value as a message or a record may show it: `shown_url` of the value with the whitespace at its
    ends trimmed, so a leading space reads no scheme as ` https` (one that is not the web's), and read as a URL always,
    never as a keyword DSN (`host=... password=...`), which only a DSN setting holds. The value as written where that
    takes nothing out, so a setting with nothing to hide shows, and hashes, as it always did; the code that connects
    reads the setting itself."""
    trimmed = value.strip()
    shown = "(unreadable url)" if userinfo_unplaced(trimmed) else without_credentials(trimmed, keyword_dsn=False)
    return value if shown == trimmed else shown


_HOST_IN_USERINFO = ("the only host it gives is read from inside its user and password, which are not percent-encoded, "
                     "so it is not named")


def _without_userinfo(text: str, url: str) -> str:
    """`text`, a parser's message about `url`, with whatever `url` holds before its host's `@` taken out: a parse error
    can quote the URL's netloc."""
    userinfo = _split_userinfo(url)[1]
    return text if userinfo is None else text.replace(f"{userinfo}@", "")


# Every `Settings` field `assert_local_only` checks, by name. Nothing enforces that a NEW field
# whose name ends in `_url` gets added here -- a future verity_*_url (or any other) setting would
# otherwise be silently exempt while the run still prints "verified". That is what
# tests/test_local_only.py::test_every_url_field_is_checked_or_explicitly_exempted is for: it
# fails on any `_url` field that is neither in this tuple nor in that test's own EXEMPTED set,
# which is where a field goes instead of here when checking it would be wrong (one today: the
# end-session URL only the browser visits; MNEMIQ_LOCAL_ONLY's whole premise is that every URL the
# engine itself calls is accounted for).
_LOCAL_ONLY_CHECKED_URL_FIELDS = (
    "llm_base_url", "embed_base_url", "verify_base_url", "metric_base_url",
    "verity_records_url", "verity_token_url", "verity_traces_url",
    # The signing-key fetch. The issuer itself is only compared with `iss`, never fetched.
    "oidc_jwks_url",
    # Superset mode sends every query, and each person's token, to Superset's MCP service.
    "superset_mcp_url",
)

# The Verity endpoints, which mnemiq calls through urllib (`mnemiq.verity_http`). `verity_url_problem` says which of
# them urllib cannot call as written; `Settings.assert_verity_urls` refuses those at startup.
VERITY_URL_FIELDS = ("verity_records_url", "verity_token_url", "verity_traces_url")


def verity_url_problem(url: str) -> str | None:
    """Why urllib cannot send a request to `url` as written, or None, decided from what urllib itself sends: the URL
    with the whitespace at its ends stripped and its fragment cut off at the last `#`, as `urllib.request.Request`
    cuts it (neither leaves this machine); its port read from its authority (up to the first `/`, `?` or `#`) decoded,
    as urllib decodes the host it connects to (`:8%30` is port 80); and an `@` in that authority a user, which urllib
    never sends but reads as part of the host, so no request succeeds.
    Each refusal is one whose own error would quote the URL: whitespace or a control character in what is sent, or a
    character outside ASCII (http.client refuses the request line, quoting it, the query included); no http or https
    scheme (urllib's error quotes the whole URL); a port that is not a number or an unreadable host (http.client's
    error quotes what it read as the port, which can be part of a password); or a user or password. Whether a URL is
    SHOWN with its user is a separate, more cautious reading (`shown_url_setting`)."""
    written = url.strip()
    head, cut, _fragment = written.rpartition("#")
    sent = head if cut else written
    if any(ch.isspace() or not ch.isprintable() for ch in sent):
        return "holds whitespace or a control character in what is sent, which urllib cannot send"
    if not sent.isascii():
        return ("holds a character outside ASCII, which urllib cannot send: write a host in its xn-- form, and "
                "percent-encode the rest")
    try:
        parts = urlsplit(sent)
        _ = urlsplit(f"//{unquote(parts.netloc)}").port  # raises for a port that is not a number
    except ValueError:  # urlsplit's own errors quote none of the URL
        return "is not a URL that can be read: its host or its port does not parse"
    if parts.scheme.lower() not in _WEB_SCHEMES:
        return "is not an http or https URL"
    if "@" in parts.netloc:
        return "carries a user or password, which urllib never sends: it reads them as part of the host"
    return None


class ManifestError(ValueError):
    """A sources manifest (or the single source the settings name) the engine cannot read as written: said in a
    sentence and refused before anything is written. A `ValueError`, as the manifest's refusals always were; the
    commands catch it and exit with their refusal code rather than a traceback."""


@dataclass(frozen=True)
class SamePlace:
    """Another place that an entry's `same_as` says is the same database: what the entry gives where it says nothing, `target`
    the entry's own address, and `database` what the database there calls itself (`mnemiq.adapters.place`)."""

    target: str | None = field(default=None, repr=False)  # as a source's, which can carry a password
    kind: str | None = None
    schema: str | None = None
    database: str | None = None


@dataclass(frozen=True)
class SourceSpec:
    id: str
    kind: str  # one of adapters.resolve.KINDS: "postgres" | "sqlite" | "duckdb" | "oracle"
    # dsn (postgres), file path (sqlite/duckdb), Easy Connect or TNS alias (oracle). Left out of the repr: a DSN carries
    # its password.
    target: str = field(repr=False)
    catalog: str  # DuckDB attach alias AND the object_id prefix in a federated store
    schema: str  # source schema: "public" (postgres) / "main" (sqlite)
    # The tables enrichment may see, exact names or shell patterns, without regard to case (M110);
    # empty means every table the source reports. See `mnemiq.adapters.scoped`.
    tables: tuple[str, ...] = ()
    # How enrichment profiles the source: "" when the manifest says nothing (exact, and on Oracle
    # only after `mnemiq.enrichment.size_check` finds no large table), "exact", or "statistics"
    # (Oracle's optimizer statistics, reading no table data).
    profile: str = ""
    # Under "statistics", the tables still profiled exactly: names or shell patterns, as `tables`.
    exact_tables: tuple[str, ...] = ()
    # The other places this source's database is, or was, reached at: a snapshot made at one of them is used here.
    same_as: tuple[SamePlace, ...] = ()
    # Whether the operator trusts a DuckDB file: its views and macros are then read, with what they read beside the file.
    # False reads its plain tables alone (`mnemiq.adapters.duckdb_file`). Given by its name alone, and as a bool.
    trust_views: bool = field(default=False, kw_only=True)

    def __post_init__(self) -> None:
        if not isinstance(self.trust_views, bool):
            raise ManifestError(f'source {self.id!r}: "trust_views" must be true or false')
        # Reserved: a federated build keeps the merged copies of every member's values under this source id, so a
        # source of that name would have its own rows taken for copies (M525). Refused before anything is written.
        if self.id == "federated":
            raise ManifestError("'federated' is reserved as a source id (the merged store keeps its copies under it): "
                             "name the source otherwise")


# A catalog as the adapters attach it, unquoted (`ATTACH ... AS sales`), and so read as written: an ASCII letter or an
# underscore, then letters, digits or underscores. Any other spelling is parsed into another name (`"Sales"`, ` sales`),
# a dotted path (`p.b`), or one of two names for the same word (the composed and decomposed `cafe`, with its accent).
_PLAIN_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def refuse_ambiguous_sources(specs: list[SourceSpec]) -> list[SourceSpec]:
    """`specs`, refused before anything is written where a catalog is not the name DuckDB attaches, or where two sources
    of a federation could be read as each other (M525): a catalog that is not a plain name, or that DuckDB will not
    attach by that name (a reserved word, a name it keeps for itself), refused for a lone source too; and in a
    federation, one source id twice, a source without a catalog or a schema, or one catalog twice in any case. A plain
    name holds no dot, so no catalog can nest in another. A lone source given no catalog is attached as `src`."""
    given = [spec.catalog for spec in specs if spec.catalog is not None and spec.catalog != ""]
    if (odd := next((c for c in given if not isinstance(c, str) or not _PLAIN_NAME.fullmatch(c)), None)) is not None:
        raise ManifestError(f"catalog {odd!r} is not a plain name, which is how it is attached: give it ASCII letters, "
                            "digits and underscores, beginning with a letter or an underscore")
    if len(specs) > 1:
        ids = [spec.id for spec in specs]
        if (twice := sorted({sid for sid in ids if ids.count(sid) > 1})):
            raise ManifestError(f"source id {twice[0]!r} is named more than once in the manifest: name each source "
                                "once")
        for needed in ("catalog", "schema"):
            if (bare := next((spec.id for spec in specs if not getattr(spec, needed)), None)) is not None:
                raise ManifestError(f"source {bare!r} gives no {needed}, which each source of a federation needs: give "
                                    "it one")
        folded = [catalog.lower() for catalog in given]  # plain names: DuckDB folds their ASCII case, and nothing else
        if (twice := next((c for c, key in zip(given, folded) if folded.count(key) > 1), None)) is not None:
            raise ManifestError(f"catalog {twice!r} is given to more than one source (catalogs are read without regard "
                                "to case): give each its own")
    _refuse_unattachable(given)
    return specs


def _refuse_unattachable(catalogs: list[str]) -> None:
    """Each of `catalogs` attached as the adapters attach a source, unquoted, on an in-memory DuckDB connection of its
    own: a reserved word, or a name DuckDB keeps for itself (`memory`, `system`, `temp`), is refused here, where the
    manifest is read, rather than when a source is first opened, after a run may have removed what it replaces."""
    import duckdb

    from mnemiq.duckdb_extensions import connect_duckdb

    con = connect_duckdb(local_only=True)  # it loads nothing: no extension is fetched for a dry run
    try:
        for catalog in catalogs:
            try:
                con.execute(f"ATTACH ':memory:' AS {catalog}")
            except duckdb.Error as exc:
                raise ManifestError(f"catalog {catalog!r} cannot be attached by that name ({type(exc).__name__}): "
                                    "rename it") from None
    finally:
        con.close()


# Every key a source entry may carry. Any other is refused: an unknown key used to be ignored
# without a word, so a misspelled "profile" fell back to exact profiling, which on a production
# database reads every table in full many times.
MANIFEST_KEYS = frozenset({"id", "kind", "target", "catalog", "schema", "tables", "profile",
                           "exact_tables", "same_as", "trust_views"})
_SAME_AS_KEYS = ("target", "kind", "schema", "database")


def _manifest_names(entry: dict, key: str, where: str) -> tuple[str, ...]:
    """A source's optional list of table names or patterns under `key`, refused unless it is
    non-empty strings: a bare string would iterate as one-letter patterns, and an empty list would
    read as 'no tables'. Refused by `where` the entry is, never with what it holds."""
    names = entry.get(key)
    if names is None:
        return ()
    if (not isinstance(names, list) or not names
            or not all(isinstance(t, str) and t.strip() for t in names)):
        raise ManifestError(f"{where}: \"{key}\" must be a non-empty list of table names or patterns")
    return tuple(t.strip() for t in names)


def _manifest_tables(entry: dict, where: str) -> tuple[str, ...]:
    return _manifest_names(entry, "tables", where)


def _manifest_trust(entry: dict, where: str) -> bool:
    """A DuckDB file's `trust_views`, refused for any other source, and where it is not true or false."""
    if "trust_views" not in entry:
        return False
    if entry.get("kind") != "duckdb":
        raise ManifestError(f'{where}: "trust_views" says whether the views and macros a DuckDB file keeps are read, and '
                            f'this source is {entry.get("kind")!r}; leave it out')
    if not isinstance(entry["trust_views"], bool):
        raise ManifestError(f'{where}: "trust_views" must be true or false')
    return entry["trust_views"]


def _manifest_profile(entry: dict, where: str) -> dict:
    """A source's `profile` and `exact_tables`, refused unless they agree with each other and with
    the source's kind; and the entry refused if it carries a key no source takes. Refused by `where` the entry is,
    never with a value it holds."""
    unknown = sorted(set(entry) - MANIFEST_KEYS)
    if unknown:
        raise ManifestError(
            f"{where}: unknown key{'s' if len(unknown) > 1 else ''} "
            f"{', '.join(repr(k) for k in unknown)}; a source entry takes "
            + ", ".join(f'"{k}"' for k in sorted(MANIFEST_KEYS)))
    profile = entry.get("profile", "")
    if "profile" in entry and profile not in ("exact", "statistics"):
        raise ManifestError(f'{where}: "profile" must be "exact" or "statistics"')
    if profile == "statistics" and entry.get("kind") != "oracle":
        raise ManifestError(
            f'{where}: "profile": "statistics" reads Oracle\'s optimizer statistics, and '
            f'this source is {entry.get("kind")!r}; leave "profile" out, or set it to "exact"')
    if "exact_tables" in entry and profile != "statistics":
        raise ManifestError(
            f'{where}: "exact_tables" names the tables a source profiled from its '
            f'statistics still counts exactly; it needs "profile": "statistics"')
    return {"profile": profile, "exact_tables": _manifest_names(entry, "exact_tables", where)}


def _manifest_same_as(entry: dict, where: str) -> tuple[SamePlace, ...]:
    """A source's `same_as`. Refused by `where` the entry is and by what is wrong, never with a value it holds."""
    if "same_as" not in entry:
        return ()
    given = entry["same_as"]
    if not isinstance(given, list) or not given or not all(isinstance(item, dict) for item in given):
        raise ManifestError(f'{where}: "same_as" must be a non-empty list of places, each an object')
    for item in given:
        if not item or set(item) - set(_SAME_AS_KEYS):
            raise ManifestError(f'{where}: an item of "same_as" is empty or has an unknown key; it takes '
                                + ", ".join(map(json.dumps, _SAME_AS_KEYS)))
        if wrong := [key for key in _SAME_AS_KEYS if key in item and not (isinstance(item[key], str) and item[key].strip())]:
            raise ManifestError(f'{where}: in "same_as", {", ".join(repr(key) for key in wrong)} must be text')
        if item.get("kind", "sqlite") not in ("postgres", "sqlite", "duckdb", "oracle"):
            raise ManifestError(f'{where}: in "same_as", "kind" is no kind of source')
    return tuple(SamePlace(**item) for item in given)


def manifest_specs(raw, path: str) -> list[SourceSpec]:
    """The sources `raw`, the manifest read from `path`, names; or `ManifestError`, a sentence that repeats no value of it."""
    required = ("id", "kind", "target", "catalog", "schema")
    if not isinstance(raw, list) or not all(isinstance(d, dict) for d in raw):
        raise ManifestError(f"the sources manifest {path} is not a list of source entries")
    if not raw:
        raise ManifestError(f"the sources manifest {path} names no source")
    # An entry is named by its place, never by a value not yet known to be text: a misplaced object's
    # contents would otherwise be printed, logged and shown.
    for n, d in enumerate(raw, start=1):
        if (lacking := [key for key in required if key not in d]):
            raise ManifestError(f"entry {n} of the manifest {path} lacks "
                                f"{', '.join(repr(k) for k in lacking)}: each entry takes "
                                + ", ".join(repr(k) for k in required))
        if (wrong := [key for key in ("id", "kind", "target") if not isinstance(d[key], str) or not d[key]]
                + [key for key in ("catalog", "schema") if d[key] is not None and not isinstance(d[key], str)]):
            raise ManifestError(f"entry {n} of the manifest {path}: "
                                f"{', '.join(repr(k) for k in wrong)} must be text")
    specs = []
    for n, d in enumerate(raw, start=1):
        where = f"entry {n} of the manifest {path} (source {d['id']!r})"
        specs.append(SourceSpec(id=d["id"], kind=d["kind"], target=d["target"], catalog=d["catalog"],
                                schema=d["schema"], tables=_manifest_tables(d, where),
                                **_manifest_profile(d, where), same_as=_manifest_same_as(d, where),
                                trust_views=_manifest_trust(d, where)))
    return refuse_ambiguous_sources(specs)


class ModeSettings(BaseModel):
    """One mode's settings, as an operator sets them: `agent.modes.modes_for` applies what is set here over the
    mode's own value. Refused rather than ignored, each of them: a benchmark arm whose setting never ran scores
    cleanly and reads as "no effect", a finding about nothing."""

    model_config = ConfigDict(extra="forbid")

    card_style: Literal["cards", "ddl", "bare"] | None = None
    candidates: int | None = Field(default=None, ge=1)
    corrector: bool | None = None
    judge: bool | None = None
    min_agreement: float | None = Field(default=None, ge=0, le=1)
    budget_s: float | None = Field(default=None, gt=0)
    max_attempts: int | None = Field(default=None, ge=1)
    verify: Literal["off", "sanity", "full"] | None = None
    plan_attempts: int | None = Field(default=None, ge=1)
    prose: bool | None = None
    empty_retries: int | None = Field(default=None, ge=0)
    retry_answered_empties: bool | None = None
    repair_hints: bool | None = None
    metric_step: bool | None = None
    short_vote: Literal["decline", "fallback", "reask"] | None = None

    @model_validator(mode="after")
    def _null_only_where_it_means_something(self):
        # `card_style` null is "this deployment's form", `min_agreement` null is "no agreement gate"; on any other
        # setting a null names no value, so it could only be a mistake for leaving the setting out.
        for name in self.model_fields_set - {"card_style", "min_agreement"}:
            if getattr(self, name) is None:
                raise ValueError(f"{name} cannot be null: leave it out to keep the mode's own value")
        return self


def _optional_non_text(model: type[BaseModel]) -> frozenset[str]:
    """The fields of `model` that accept None and hold something other than text."""
    return frozenset(
        name for name, info in model.model_fields.items()
        if type(None) in typing.get_args(info.annotation) and str not in typing.get_args(info.annotation))


class Settings(BaseSettings):
    """All engine configuration, one source of truth. `env_prefix="MNEMIQ_"` maps each field to its
    env var (llm_base_url -> MNEMIQ_LLM_BASE_URL), so every historical name is preserved. No env_file:
    Settings() reads os.environ only (scripts `source .env`), which also keeps tests isolated.

    A setting that can hold a credential is declared `repr=False`, so the settings' repr and str, and those of anything
    holding them, never show it: each setting named like a credential, as `names_a_credential` reads a name (a key,
    token, password or secret), each DSN, and each setting ending in `_url`, since a URL can carry a user and password
    or a key in its query. Its value is unchanged, so the code that connects reads it as set, and so is `model_dump`,
    which a sweep's fingerprint reads (`mnemiq.sweep.config`) with its own rule for these.
    tests/test_settings_print_no_credentials.py holds every field to this, a new one included, and names the two that
    are named like a credential and hold none."""

    model_config = SettingsConfigDict(
        env_prefix="MNEMIQ_", extra="ignore", populate_by_name=True)

    # --- safety ---
    # Scoped to HTTP endpoints deliberately, not every network setting: llm/embed/verify_base_url
    # and the three verity_* URLs are all ordinary URLs a hostname can be read from. pg_dsn and
    # control_dsn are NOT checked -- libpq's keyword form, multi-host URIs and unix sockets are
    # not URLs `urlparse` can read a hostname from, and the raised message says so explicitly
    # rather than let its silence imply completeness. A libpq-aware DSN check is separate work.
    local_only: bool = Field(
        default=False,
        description="refuse to start if a chat, embedding, judge or Verity endpoint would leave "
                     "this machine or network, or a DuckDB extension it loads is not pre-seeded "
                     "(`mnemiq extensions fetch`; see assert_local_only for exactly what this "
                     "checks and what it deliberately does not)",
    )
    # --- connection ---
    llm_base_url: str | None = Field(default=None, repr=False, description="chat/generation OpenAI-compat base URL")
    llm_api_key: str | None = Field(default=None, repr=False, description="chat/generation API key")
    llm_model: str | None = Field(default=None, description="chat/generation model id")
    pg_dsn: str | None = Field(default=None, repr=False, description="source Postgres DSN")
    pg_pool_max: int | None = Field(default=None, ge=1, description="calls running at once on each Postgres source attached through DuckDB, and the connections its pool keeps open; unset, 90 // (1 + DuckDB's threads counted up to 8), at most 12 (12 at 6 threads or fewer, 11 at 7, 10 at 8 or more); a call waits to be let in no longer than its own time limit (one without, the statement time limit), then is answered as the source not answering; a call let in takes a free pooled connection or opens one of its own, one beyond pg_pool_max closed when the call ends; the server holds at most pg_pool_max x (2 + k) - 1 connections to the source, k the most scans of large tables (2,000 pages or more) in one statement reading the source more than once; a call needing a new connection when the server has none left is answered as the source not answering")
    oracle_user: str | None = Field(default=None, description="source Oracle user (Easy Connect carries no credentials)")
    oracle_password: str | None = Field(default=None, repr=False, description="source Oracle password")
    oracle_config_dir: str | None = Field(default=None, description="directory holding tnsnames.ora and, for a TLS target, the wallet; on-prem TNS aliases and Autonomous mTLS both use it")
    oracle_wallet_password: str | None = Field(default=None, repr=False, description="password for the wallet's ewallet.pem (thin mode cannot use cwallet.sso)")
    oracle_pool_max: int = Field(default=4, description="max pooled Oracle connections; concurrency above this queues for one, bounded by oracle_acquire_timeout_s")
    oracle_acquire_timeout_s: float = Field(default=10.0, description="how long a request waits for a pooled Oracle connection before failing; a bounded wait, because the alternative is every worker blocking on one stalled statement")
    oracle_probe_timeout_s: float = Field(default=30.0, description="call timeout for Oracle statements the engine issues about ITSELF -- validation parses and boot advisories -- which have no legitimate reason to run long; 0 disables. Data queries are NOT bounded by this")
    oracle_read_only_ttl_s: float = Field(default=300.0, description="how long a `constrained` read-only verdict stands before the adapter re-probes the database's open mode; the window is the exposure, since a database reopened READ WRITE reopens M66's PL/SQL write path. 0 disables re-probing")
    ack_advisories: str | None = Field(default=None, description="boot advisories to log at INFO instead of WARNING, comma-separated as <advisory>:<verdict> (e.g. read-only-basis:unverifiable, window:too-small, window:trims); a CHANGED verdict still warns")
    acme_data_dir: str | None = Field(default=None, description="ACME golden dataset dir (tests)")
    embed_model: str | None = Field(default=None, description="embedding model id")
    embed_base_url: str | None = Field(default=None, repr=False, description="embedding endpoint (defaults to chat)")
    embed_api_key: str | None = Field(default=None, repr=False, description="embedding API key (defaults to chat)")
    # --- store / sources / identity defaults ---
    authz_path: str | None = Field(default=None, description="local authz grants JSON path")
    sources_path: str | None = Field(default=None, description="multi-source manifest JSON path")
    control_dsn: str | None = Field(default=None, repr=False, description="control Postgres DSN (L2 cache + version pointer)")
    source_id: str | None = Field(default=None, description="single-source id")
    store_path: str | None = Field(default=None, description="DuckDB semantic store path")
    default_mode: str | None = Field(default=None, validation_alias="MNEMIQ_MODE",
                                     description="default answer mode: instant|thinking|deep")
    write_enabled: bool = Field(default=False, description="attach the source read-write (governed writes)")
    # --- behavior levers / MCP standalone identity ---
    # Validated, not free text: `style != "ddl"` in the renderer means `DDL` or `ddl ` would
    # silently select the OTHER form, and the run record would not say which one produced the
    # score -- a 35.7% form and a 50.5% form told apart only by shell history.
    card_style: Literal["cards", "ddl", "bare"] = Field(default="cards",
                            description="schema card form for the GENERATOR: cards|ddl|bare. "
                                        "`ddl` renders CREATE TABLE for a model fine-tuned "
                                        "on DDL; `bare` is CREATE TABLE with names, types and "
                                        "keys alone; the retrieval index always embeds `cards`.")
    profiles_path: str | None = Field(default=None,
                            description="TOML file of named profiles, each a model and its settings per mode, and the "
                                        "roles that may pick it; unset runs these settings as one default profile")
    # NoDecode, read by `_read_mode_settings`: pydantic-settings would otherwise JSON-decode the raw variable and fail
    # on the empty line a copied `.env.example` holds, before any validator could say what it means.
    mode_settings: Annotated[dict[str, ModeSettings] | None, NoDecode] = Field(default=None,
                            description="per-mode settings as JSON, e.g. {\"instant\": {\"card_style\": \"bare\"}}: "
                                        "card_style, candidates, corrector, judge, min_agreement, budget_s, "
                                        "max_attempts, verify, plan_attempts, prose, metric_step; unset keeps the mode's own. With MNEMIQ_PROFILES_PATH, state them in the file.")

    @field_validator("mode_settings", mode="before")
    @classmethod
    def _read_mode_settings(cls, value):
        if isinstance(value, str):
            return json.loads(value) if value.strip() else None
        return value

    writer_temperature: float | None = Field(default=None, ge=0, description="the SQL writer's sampling temperature; unset sends none, so the server's default applies (Qwen2.5: 0.7). Refused for a model that takes none, such as GPT-5, which would ignore it")
    prompt_layout: Literal["question_first", "question_last"] = Field(default="question_first", description="how the writer's prompt is arranged: question_first sends the question and its context as the user message; question_last sends the context first and the question after it, both as the user message")
    writer_reasoning: Literal["none", "before_sql"] = Field(default="none", description="room for the SQL writer to reason: none asks for the JSON reply alone; before_sql asks it to think the question through step by step first, and reads the last JSON object of its reply. Refused with guided_sql, which allows no text before the JSON")
    writer_rules: Literal["full", "none"] = Field(default="full", description="the rule text in the SQL writer's system prompt: full carries the persona, the hard rules and the coded-values guidance; none keeps only the task, the decline instruction and the reply format. The decider enforces the hard rules either way")
    guided_sql: bool = Field(default=False, description="constrained decoding: force non-empty sql (response_format json_schema; works on vLLM and OpenAI-compatible endpoints)")
    assertive_sql: bool = Field(default=False, description="assertive prompt: attempt an answer instead of deferring")
    # M35, off by default: withdrawn on its own pre-registered criterion. Beacon's answerable band
    # deferred 12 of 24 against a prior of 0 in 144, where the threshold named in advance was 2-3%.
    # See `plan_query` for what the number decomposes into and what reviving it would take.
    guard_undefined_terms: bool = Field(default=False, description="M35: refuse a declared business term with no certified definition (withdrawn -- see plan_query)")
    # M109. Unset means auto: on for a snapshot whose partitions were profiled, off for one
    # enriched before that, where current-row SCD joins would be refused until re-enrichment --
    # so an upgrade changes nothing until the snapshot can support the guard. A pre-registered
    # three-run measurement cleared both bars with it on: repairs on a multi-fact schema (net
    # +6, none broken, every run) and no harm on BIRD (mean broken 0.0 against 1.0). An explicit
    # 1 or 0 wins over auto. The default is pinned by a test.
    guard_fanout: bool | None = Field(default=None, description="M109: refuse an aggregate over rows a join has multiplied, as a repairable refusal; unset or auto = on when the snapshot's partitions were profiled, 1 = always, 0 = never")
    answer_markdown: bool = Field(default=False, description="let the answer use markdown (lists, tables) when the result has structure")
    enrich_facts: bool = Field(default=False, description="eval: table-facts enrichment phase (plan-20, default off)")
    enrich_examples: bool = Field(default=False, description="eval: verified-example enrichment phase (plan-20, default off)")
    enrich_statement_timeout_s: float = Field(
        default=600.0, ge=0,
        description="seconds each statement enrich sends to a source may run before it is cut (0: no limit)")
    enrich_concurrency: int = Field(
        # 1 by default: measured on a five-table, 1,527-column schema with a 27B model on vLLM, four calls at once
        # described 3.2 times as fast and about 5% fewer columns, the shortfall on its widest table; the cause is not
        # settled. Set it to trade coverage for speed (docs/settings.md).
        default=1, ge=1,
        description="description calls enrich runs at once against the model server (chunks of every table); 1 is "
                    "one after another")
    dictionary_path: str | None = Field(default=None, description="operator code data-dictionary JSON path (grounds code meanings)")
    metrics_path: str | None = Field(default=None, description="operator metrics JSON path (metrics, dimensions and relationships this deployment defines; read at enrich, never certified)")
    corrections_path: str | None = Field(default=None, description="JSON file of the corrections people give with `mnemiq feedback` (defaults beside the store)")
    ontology_records_path: str | None = Field(default=None, description="ontology records JSON path (binds code schemes, grounds bare codes)")
    verity_records_url: str | None = Field(default=None, repr=False, description=f"Verity GET {CERTIFIED_RECORDS_PATH} endpoint (governed certified records). NOT the sibling without `/open`, and DO NOT change the page size to make that one fit: it accepts no `since`, so ANY page size it tolerates -- 0 included -- makes every pull a full dump merged as though it were a delta, silently, while this pull's default 500 makes it refuse outright. Loud is the better failure. Verity's published OpenAPI is where that endpoint's missing `since` and its own limit ceiling are declared")
    verity_watermark_path: str | None = Field(default=None, description="path to the Verity /open incremental-sync watermark sidecar JSON (defaults beside the store)")
    verity_page_size: int = Field(default=500, ge=0, description="Verity /open page size sent as ?limit= (0 = unbounded full dump: no ?limit is sent at all). NOT a way to make the sibling endpoint work -- it accepts no `since` at any page size, so lowering this to its ceiling or to 0 turns a loud 400 into a pull that has silently stopped being incremental")
    verity_full_resync_after_secs: int = Field(default=86400, ge=0, description="how stale the locally merged certified set may get before it is re-pulled in full; a withdrawal is invisible to an incremental delta, so this window is the only thing that removes one locally (0 = always full)")
    verity_traces_url: str | None = Field(default=None, repr=False, description="Verity POST /api/traces/batch endpoint; unset = emit nothing (the engine is unchanged)")
    # The disclosure tiers. Default-closed, and enforced in the EMITTER rather than by Verity
    # discarding on receipt: filtering at the receiver means the bytes already crossed the wire.
    verity_trace_send_text: bool = Field(default=False, description="opt-in: send question text, executed SQL, the answer prose and the deferral MESSAGE (all carry literals from the question and values from the database)")
    verity_trace_send_identity_detail: bool = Field(default=False, description="opt-in: send email, roles, groups and attributes; none is needed for audit and `attributes` is an open dict a deployment fills")
    verity_trace_send_rows: bool = Field(default=False, description="deepest opt-in: send result rows -- the customer's data itself, not a description of it")
    verity_token_url: str | None = Field(default=None, repr=False, description="Keycloak POST .../realms/<realm>/protocol/openid-connect/token endpoint (OAuth2 client-credentials grant)")
    verity_client_id: str | None = Field(default=None, description="Verity service client id (created in the workbench API Credentials page)")
    verity_client_secret: str | None = Field(default=None, repr=False, description="Verity service client secret; presented only to the token endpoint, never to the records endpoint")
    llm_seed: int | None = Field(default=None, description="sampling seed forwarded to the provider on every call; honoured by vLLM, IGNORED by the hosted endpoint (accepted, no system_fingerprint, output still varies) -- so it buys reproducibility on the local path only. Deep mode adds each candidate's index, so its 4th and 5th candidates, which repeat a strategy's prompt, do not repeat its sample")
    llm_prompt_cut_check: bool = Field(default=True, description="refuse an answer when the server cut the prompt to fit its context window without an error, as Ollama does (M119): a suspicious prompt-token count (far too few for the characters sent, or on a window size) that does not grow when the prompt is re-sent with padding; 0 only for a server or proxy whose prompt_tokens leaves out tokens it reused from a cache")
    llm_window_check: bool = Field(default=True, description="at boot, warn when the largest generation prompt this store can produce, plus the generator's reply budget, is longer than the server's context window (M119), for each role the access policy declares and from only what that role is shown: counted by the server where it can (vLLM's /tokenize), else bounded by its bytes against MNEMIQ_LLM_CONTEXT_WINDOW; a warning only, never a refusal")
    llm_context_window: int | None = Field(default=None, ge=1, description="the chat server's context window in tokens, for servers that do not report it (Ollama: your OLLAMA_CONTEXT_LENGTH or num_ctx); vLLM reports its own --max-model-len, and llama.cpp's server its slot's n_ctx, and this is then ignored")
    max_question_chars: int = Field(default=DEFAULT_MAX_QUESTION_CHARS, ge=1, description="the longest question, in characters, that mnemiq answers; every stage reads it whole, and a longer one is declined before retrieval, so no server is sent it (reason question_too_long), never cut (M147: a 500-character cut in the generator alone answered long questions as cut ones). The boot window check budgets this many tokens for the question, so lower it where the model's window is small")
    retrieval_k: int = Field(default=DEFAULT_RETRIEVAL_K, ge=1, description="schema cards retrieved into the generation packet")
    corrections_min_similarity: float | None = Field(default=None, gt=0, le=1, description="show the SQL writer the approved corrections (`mnemiq corrections`) whose question is at least this alike to the one asked, 5 at most; unset shows none. The number belongs to the embedder that measures it, so it is chosen for one. Refused in Superset mode, which shows the model no example")
    definition_index_max_concepts: int = Field(default=500, ge=0,
        description="per-scheme concept cap for the enrich-time definition-grounding index")
    binding_suggestions_path: str | None = Field(default=None,
        description="where enrich writes ontology binding-suggestions (defaults beside the store)")
    principal: str | None = Field(default=None, description="MCP standalone identity: principal id")
    roles: str | None = Field(default=None, description="MCP standalone identity: comma-separated roles")
    tenant: str | None = Field(default=None, description="MCP standalone identity: tenant id. With a token verifier configured it is required, and every verified token must carry this tenant; `*` accepts any")
    # --- verified identity: each request's identity from its own token, once an issuer is configured ---
    oidc_issuer: str | None = Field(default=None, description="the identity provider whose tokens the HTTP API and MCP over HTTP verify, matched exactly against `iss`; unset serves the settings identity above")
    oidc_audience: str | None = Field(default=None, description="the `aud` a token must carry on /v1 and MCP; under MNEMIQ_MCP_TRANSPORT=http it is the MCP door's own URL, https://<host>/mcp")
    oidc_jwks_url: str | None = Field(default=None, repr=False, description="where the provider's signing keys are fetched; unset means <issuer>/protocol/openid-connect/certs")
    oidc_jwks_file: str | None = Field(default=None, description="a JWKS file read instead of fetching the keys, for a deployment that may not reach the provider")
    oidc_tenant_claim: str = Field(default="tenant", description="the token claim holding the caller's tenant")
    oidc_roles_claim: str = Field(default="realm_access.roles", description="the dotted path of the token's roles claim; a token without it takes its roles from the identity map")
    oidc_groups_claim: str | None = Field(default=None, description="opt-in: pass this claim's groups through as the identity's groups, for a provider whose groups only administrators control; unset, a token's groups grant nothing except through the identity map")
    oidc_leeway_s: float = Field(default=30.0, ge=0, description="clock leeway, in seconds, on a token's exp, nbf and iat")
    oidc_end_session_url: str | None = Field(default=None, repr=False, description="the identity provider's end-session URL as the browser reaches it, with the sign-in proxy client's `client_id` where the provider needs it: the workbench's Sign out ends there, through the proxy's `rd`, so it ends the provider's session even when the proxy cannot. https, or http only for 127.0.0.1, [::1], localhost or a name under .localhost; its host a lowercase hostname whose last label starts with a letter, or one of those two addresses; a port only when not the scheme's default; printable ASCII")
    openwebui_audience: str | None = Field(default=None, description="the `aud` an identity provider's token must carry on Open WebUI's endpoint, distinct from MNEMIQ_OIDC_AUDIENCE; unset, that endpoint accepts no Bearer token")
    openwebui_jwt_secret: str | None = Field(default=None, repr=False, description="turns on Open WebUI's signed user header: the HS256 secret it shares with Open WebUI, at least 32 bytes")
    openwebui_jwt_header: str = Field(default="X-OpenWebUI-User-Jwt", description="the header carrying Open WebUI's signed user token")
    openwebui_jwt_max_lifetime_s: int = Field(default=300, ge=1, description="the longest lifetime, exp minus iat, accepted on Open WebUI's signed user token")
    openwebui_user_headers: str = Field(default="X-OpenWebUI-User-Id,X-OpenWebUI-User-Email,X-OpenWebUI-User-Name,X-OpenWebUI-User-Role", description="Open WebUI's unsigned user headers, comma-separated; a request carrying any of them is refused once an issuer is configured")
    openwebui_connection_key_header: str | None = Field(default=None, description="the custom header on mnemiq's Open WebUI connection that carries the connection key")
    openwebui_connection_key: str | None = Field(default=None, repr=False, description="the connection key, at least 32 bytes, which tells mnemiq a request came through its own Open WebUI connection; required with the signed user header")
    openwebui_task_header: str = Field(default="X-Mnemiq-Task", description="the custom header on mnemiq's Open WebUI connection that carries `{{TASK}}`: every /openai/v1 request must carry it, empty for a chat turn, and a request whose value is not empty is a background task, answered with an empty completion and never asked")
    identity_map_path: str | None = Field(default=None, description="a JSON file mapping each issuer's subjects, groups and verified emails to roles, for tokens that carry no roles claim")
    mcp_transport: Literal["stdio", "http"] = Field(default="stdio", description="stdio runs the MCP server for one local caller; http serves it at /mcp on the HTTP API, each request judged by its own token")
    # --- Superset mode: every query runs through Superset as the person asking ---
    # Startup rules for these live in `mnemiq.superset.settings.check_superset_settings`.
    superset_mcp_url: str | None = Field(default=None, repr=False, description="turns on Superset mode: the http or https URL of Superset's MCP service, through which mnemiq answers each question as the signed-in Superset user, holding no database credential of its own; unset reads the source directly")
    superset_database_id: int | None = Field(default=None, ge=1, description="Superset mode: the id of the Superset database mnemiq answers from, as Superset numbers it; required with MNEMIQ_SUPERSET_MCP_URL")
    superset_schema: str = Field(default="public", description="Superset mode: the schema mnemiq reads in that database, its name as Superset shows it, case included: on PostgreSQL the name as stored, on Oracle a name stored in upper case shown in lower case (SHOP as shop); a plain identifier of letters, digits and _, not starting with a digit")
    superset_currency: str = Field(default="USD", pattern=r"^[A-Z]{3}$", description="Superset mode: the ISO 4217 code (USD, EUR) a currency measure is shown in, never a symbol, since Superset's renderer drops a symbol that is not a code")
    # --- verifier ---
    answer_log_path: str | None = Field(default=None, description="where each answer's record goes: which profile, version, model and engine commit produced it, as one JSON line each, with no question text, SQL or rows; unset keeps it beside the store as <store_path>.answers.jsonl, `off` writes none. Not rotated")
    answer_log_text: bool = Field(default=False, description="opt-in: the answer log also holds the question and the SQL as asked, which carry literals from the question and values from the database; rows are never logged")
    engine_commit: str | None = Field(default=None, description="the commit this engine runs, for a build with no git checkout to read it from; stamped on every answer beside the profile's version")
    verify_override: str | None = Field(default=None, validation_alias="MNEMIQ_VERIFY",
                                        description="verify override: unset=mode defaults, 0=force off, 1=force full")
    verify_threshold: float = Field(default=0.5, ge=0.0, le=1.0, description="judge-confidence defer cutoff")
    verify_sanity: bool = Field(default=True, description="deterministic empty/null layer, in every mode a verifier runs in, on the product and eval paths alike: declines an empty or null result unless every string value it filters on is grounded in the value index (M146); 0 answers every such result, the judge kept where a mode runs one")
    verify_grounding: bool = Field(default=False, description="question-literal grounding layer (opt-in)")
    verify_judge: bool = Field(default=False, description="LLM judge layer (eval path)")
    verify_fail_closed: bool = Field(default=True, description="an unreachable judge stops the answer (recorded as a failure, not a deferral) instead of returning it unchecked; 0 restores the fail-open behaviour")
    verify_base_url: str | None = Field(default=None, repr=False, description="judge endpoint (defaults to chat)")
    verify_model: str | None = Field(default=None, description="judge model (defaults to chat)")
    verify_api_key: str | None = Field(default=None, repr=False, description="judge API key (defaults to chat)")
    metric_base_url: str | None = Field(default=None, repr=False, description="metric step endpoint (defaults to chat)")
    metric_model: str | None = Field(default=None, description="metric step model (defaults to chat)")
    metric_api_key: str | None = Field(default=None, repr=False, description="metric step API key (defaults to chat)")

    @model_validator(mode="after")
    def _fill_defaults(self) -> "Settings":
        if not self.llm_model:
            self.llm_model = DEFAULT_MODEL
        if not self.embed_model:
            self.embed_model = DEFAULT_EMBED_MODEL
        if not self.source_id:
            self.source_id = "acme"
        if not self.store_path:
            self.store_path = "mnemiq.duckdb"
        # Filled here rather than where the keys are fetched, so MNEMIQ_LOCAL_ONLY checks the URL actually used.
        if self.oidc_issuer and not self.oidc_jwks_url and not self.oidc_jwks_file:
            self.oidc_jwks_url = self.oidc_issuer.rstrip("/") + "/protocol/openid-connect/certs"
        return self

    # NB: default_mode is validated at boot by build_runtime (raising UnknownMode with the valid
    # set) -- its established contract. We don't duplicate it here.

    @property
    def verify(self) -> bool:  # eval back-compat: MNEMIQ_VERIFY=1 means "verify on"
        return self.verify_override == "1"

    @property
    def superset_mode(self) -> bool:
        """Whether this deployment answers through Superset: true exactly when MNEMIQ_SUPERSET_MCP_URL is set. Blank
        reads as unset, since a sourced copy of `.env.example` sets every unset setting to the empty string."""
        return bool(self.superset_mcp_url and self.superset_mcp_url.strip())

    @classmethod
    def from_env(cls) -> "Settings":
        return cls()

    def local_only_offenders(self) -> list[str]:
        """The endpoints that would leave this network under MNEMIQ_LOCAL_ONLY; empty when it is off. For a profile's
        resolved copy, whose endpoints `assert_local_only` on the deployment's settings never sees."""
        return self._local_only_walk()[0] if self.local_only else []

    def _local_only_walk(self) -> tuple[list[str], list[str]]:
        """(offenders, cleared), each endpoint judged independently of the others."""
        import ipaddress
        from urllib.parse import urlparse

        rfc1918 = (
            ipaddress.ip_network("10.0.0.0/8"),
            ipaddress.ip_network("172.16.0.0/12"),
            ipaddress.ip_network("192.168.0.0/16"),
        )
        # RFC 4193 unique-local addresses -- IPv6's own analog of RFC1918, not merely something
        # `is_private` happens to also cover. fc00::/7 spans both the locally-assigned fd00::/8
        # in practice and the (never yet used) centrally-assigned fc00::/8 half of the range.
        ula = ipaddress.ip_network("fc00::/7")

        offenders: list[str] = []
        checked: list[str] = []
        for name in _LOCAL_ONLY_CHECKED_URL_FIELDS:
            url = getattr(self, name, None)
            if not url:
                continue
            # Named as a message may show it (`shown_url_setting`): this message reaches stderr and any log the operator
            # keeps.
            shown = shown_url_setting(url)
            try:
                host = urlparse(url).hostname
            except ValueError as exc:
                # `urlparse` raises for a malformed IPv6 host literal (e.g. an unterminated
                # `[`) BEFORE `.hostname` is reached -- a different failure point than the
                # `host is None` case below, and one an earlier version of this method let
                # propagate uncaught, discarding every offender already collected for a field
                # visited before this one in loop order.
                # The parse error can quote the netloc, which holds part of a password no reading places.
                detail = "" if userinfo_unplaced(url) else f": {_without_userinfo(str(exc), url)}"
                offenders.append(f"{name}={shown!r} (not a parseable URL{detail})")
                continue
            if host is None:
                offenders.append(f"{name}={shown!r} (no host could be parsed)")
                continue
            if host in ("localhost", "localhost.localdomain"):
                checked.append(name)
                continue
            # Where the netloc does not read as a host and port (`_reads_as_host`), a parser can read a password holding
            # a raw `/` as the host and a path, so the host it gives can be part of the credential; a host found inside
            # the user and password is then not named, nor is any host where no reading places the `@`
            # (`userinfo_unplaced`), since the host a parser gives is then read from before it. Where the netloc reads,
            # its host is named. The decision is the same either way.
            userinfo = None if _reads_as_host(url) else _split_userinfo(url)[1]
            if userinfo_unplaced(url) or (userinfo is not None and host in userinfo.lower()):
                host_named = None
            else:
                host_named = host
            try:
                addr = ipaddress.ip_address(host)
            except ValueError:
                offenders.append(
                    f"{name}={shown!r} (host {host_named!r} is a DNS name; this check does not "
                    "resolve names, so it cannot confirm one stays on this network)"
                    if host_named is not None else f"{name}={shown!r} ({_HOST_IN_USERINFO})"
                )
                continue
            # An IPv4-mapped IPv6 literal (`::ffff:10.0.0.1`) is IPv4's 10.0.0.1 by another
            # spelling -- an IPv6-preferring resolver or proxy can hand one back for an ordinary
            # RFC1918 host, and `addr.version` alone would read it as IPv6 and refuse it. Judge
            # RFC1918 membership on the address it actually maps to; `ipv4_mapped` is None (and
            # this is a no-op) for anything that is not one.
            mapped = getattr(addr, "ipv4_mapped", None)
            v4_equivalent = mapped if mapped is not None else addr
            in_rfc1918 = v4_equivalent.version == 4 and any(v4_equivalent in net for net in rfc1918)
            in_ula = addr.version == 6 and addr in ula
            if not (v4_equivalent.is_loopback or in_rfc1918 or in_ula):
                offenders.append(f"{name}={shown!r} (host {host_named} is publicly routable)"
                                 if host_named is not None else f"{name}={shown!r} ({_HOST_IN_USERINFO})")
                continue
            checked.append(name)
        return offenders, checked

    def assert_local_only(self, *, also: tuple[str, ...] = (), sources: bool = True, extensions: bool = True) -> None:
        """Refuse to run when a chat, embedding, judge or Verity endpoint would carry data off
        the network.

        For a deployment whose whole premise is that nothing leaves, a mistyped base URL is not
        a misconfiguration that fails -- it is one that SUCCEEDS, quietly, having sent every
        schema card to a third party. This turns that into a startup error.

        Checked: llm_base_url, embed_base_url, verify_base_url, and the three verity_* endpoints
        (verity_records_url, verity_token_url, verity_traces_url) -- trace_sink POSTs to
        verity_traces_url on every ask/serve, and even with the text/rows disclosure opt-ins off
        that body still carries question hashes, timings, policy hashes and identity, so leaving
        it unchecked would be telemetry escaping under a flag named LOCAL_ONLY. NOT checked:
        pg_dsn and control_dsn -- see the trailing line of the raised message for why, which is
        the answer an operator actually needs, not a comment only a reader of this source sees.

        Loopback, the RFC1918 private ranges, and their IPv6 counterparts pass, because a data
        centre runs the model on another host on its own network -- fc00::/7 (RFC 4193's
        "unique local address" range, which `fd00::/8` in practice always comes from) is
        RFC1918's own IPv6 analog, not a narrower or looser thing, so an IPv6-only deployment
        gets the same allowance an IPv4 one does. An IPv4-mapped IPv6 literal (`::ffff:10.0.0.1`)
        is judged on the IPv4 address it maps to, for the same reason: it is that address, just
        spelled by a resolver or proxy that prefers IPv6 syntax. This is deliberately narrower
        than `ipaddress`'s own `is_private`, which also accepts several IANA special-purpose
        ranges we do NOT want to wave through silently -- 169.254.169.254 above all, the
        link-local address several cloud providers use to serve their metadata API, which is
        exactly the kind of off-box hop this check exists to catch. Anything we cannot place
        inside loopback, RFC1918 or its IPv6 analog is refused:
        a URL `urlparse` itself cannot parse (a malformed IPv6 host literal raises INSIDE
        `urlparse`, before `.hostname` is ever read -- not the same failure as `.hostname`
        returning None, and both have to be caught, not just the second one), an unresolved DNS
        name (public or internal -- this performs no lookup, so an internal name is refused for
        the same reason a public one is, not because it looks suspicious), and every other IANA
        special range are all refused the same way, because none of them is evidence of being on
        this network. Every offender is collected and named together, and each is evaluated
        independently of the others -- one endpoint's `urlparse` failure must not discard an
        offender already found for an earlier one, which is exactly the bug an unguarded
        `urlparse(url).hostname` produced. An operator who fixes one and reruns only to be told
        about the next will conclude the check itself is flaky and disable it.

        A passing, enforced check still writes one line to stderr naming what it verified.
        Silence otherwise means two things that must not look alike: "enforced, verified clean"
        and "MNEMIQ_LOCALONLY (no underscore) was typo'd, so `local_only` is False and this
        method returned on its first line." A typo is inert in exactly the same way a correct,
        clean run is, and only one of them is safe.
        """
        if not self.local_only:
            return
        import sys

        offenders, checked = self._local_only_walk()
        if offenders:
            raise RuntimeError(
                "MNEMIQ_LOCAL_ONLY is set and these endpoints would leave this network:\n  "
                + "\n  ".join(offenders)
                + "\n\nFix: point each of these at a loopback address, an RFC1918 private range, "
                  "or an RFC 4193 IPv6 unique-local address (fc00::/7, in practice fd00::/8), "
                  "or unset MNEMIQ_LOCAL_ONLY to disable this check.\n"
                  "Not checked here: pg_dsn and control_dsn. libpq accepts keyword form "
                  "(`host=... port=...`), multi-host URIs and unix-socket targets, none of "
                  "which `urlparse` can read as a hostname -- a fail-closed check on them would "
                  "refuse every legitimate keyword DSN. Verify those separately."
            )
        # **M107.** Every DuckDB extension this deployment loads -- the store's one and each
        # source's scanner -- is loaded once here, so a machine missing one refuses before the
        # verified line rather than after it, mid-build. A manifest that cannot be read is left
        # to fail where it always has, with its own message; the store's one is checked anyway.
        from mnemiq.duckdb_extensions import SOURCE_EXTENSIONS, STORE_EXTENSIONS, check_extensions

        try:
            # A command that reads no source loads no scanner; a server's runtime loads its own, under this same
            # setting, from the reading it is built with.
            kinds = {spec.kind for spec in self.source_specs()} if sources else set()
        except (OSError, ValueError, KeyError, TypeError):
            kinds = set()
        # `also`: what the command loads beyond the deployment's sources (Codex's review of M107). A server
        # (`extensions=False`) loads every one as it builds its runtime, from the reading it is built with, where a
        # missing one is a setup failure it starts through and retries (`runtime.build_runtime`).
        loaded = check_extensions(
            [*STORE_EXTENSIONS, *(SOURCE_EXTENSIONS[k] for k in sorted(kinds) if k in SOURCE_EXTENSIONS),
             *also]) if extensions else None
        cleared = ", ".join(checked) if checked else "(no chat/embedding/judge/verity endpoint configured)"
        shown = ("DuckDB extensions are loaded as the runtime is built, none downloaded" if loaded is None
                 else f"DuckDB extensions loaded, none downloaded: {', '.join(sorted(loaded))}")
        print(
            f"MNEMIQ_LOCAL_ONLY verified: {cleared}; {shown} -- pg_dsn/control_dsn are not checked here",
            file=sys.stderr,
        )

    def assert_verity_urls(self) -> None:
        """Refuse to run when a Verity endpoint is one urllib cannot call as written (`verity_url_problem`): not http or
        https, or holding a user or password. No request to it could succeed, and the service client's credentials have
        settings of their own. Each is named as a message may show it (`shown_url`)."""
        offenders = [f"{name}={shown_url_setting(url)!r} {problem}" for name in VERITY_URL_FIELDS
                     if (url := getattr(self, name)) and (problem := verity_url_problem(url))]
        if offenders:
            raise RuntimeError(
                "These Verity endpoints cannot be called as written (mnemiq calls Verity through urllib):\n  "
                + "\n  ".join(offenders)
                + "\n\nFix: give each as an http or https URL with no user or password. The token endpoint is given "
                  "the service client's id and secret from MNEMIQ_VERITY_CLIENT_ID and MNEMIQ_VERITY_CLIENT_SECRET.")

    def embed_endpoint(self) -> tuple[str | None, str | None]:
        """The endpoint embeddings use. Defaults to the chat endpoint; set MNEMIQ_EMBED_BASE_URL/KEY to
        hold embeddings on a separate endpoint while chat/generation points elsewhere."""
        return (self.embed_base_url or self.llm_base_url, self.embed_api_key or self.llm_api_key)

    def verify_endpoint(self) -> tuple[str | None, str | None]:
        """The endpoint the verifier's judge uses. Defaults to the chat endpoint; set
        MNEMIQ_VERIFY_BASE_URL/KEY to run the judge on a separate (e.g. local) model."""
        return (self.verify_base_url or self.llm_base_url, self.verify_api_key or self.llm_api_key)

    def metric_endpoint(self) -> tuple[str | None, str | None]:
        """The endpoint the metric step calls (`mnemiq.metrics`). Defaults to the chat endpoint; set
        MNEMIQ_METRIC_BASE_URL/MODEL/KEY to run the step on another model, e.g. where the writer is a fine-tune that
        fills a structured reply poorly."""
        return (self.metric_base_url or self.llm_base_url, self.metric_api_key or self.llm_api_key)

    # The sources a running server was built with (`pin_sources`), with what named them (`_sources_named`). While that
    # is unchanged, `source_specs` returns the pinned list and never reads the manifest again, and a copy keeps it; a
    # copy that names other sources (another manifest, or with none another source id or connection string) reads its own.
    _pinned_specs: tuple[tuple, list] | None = PrivateAttr(default=None)

    def _sources_named(self) -> tuple:
        """What names the sources: the manifest's path when there is one (it alone names them), else the legacy single
        source's id and connection string."""
        return ("manifest", self.sources_path) if self.sources_path else ("legacy", self.source_id, self.pg_dsn)

    def pin_sources(self) -> "Settings":
        """A copy whose sources are read once, now, and never again while the settings naming them stay the same: what
        a server is built from. Its adapter is built once, so its reloads read the same list, and a manifest edited
        under it takes effect on a restart, never as another source's snapshot read for the adapter it started with."""
        if self._pinned_specs is not None and self._pinned_specs[0] == self._sources_named():
            return self  # already read once for these sources: read again, an edit since would change them part way
        pinned = self.model_copy()
        pinned._pinned_specs = None  # read for these settings, never inherited from the ones copied
        pinned._pinned_specs = (pinned._sources_named(), pinned.source_specs())
        return pinned

    def source_specs(self) -> list["SourceSpec"]:
        """Resolved source list. A manifest wins; otherwise synthesize the single legacy source from
        source_id + pg_dsn (today's behavior -> exactly one spec). Pinned settings (`pin_sources`) return the list
        they were pinned with."""
        if self._pinned_specs is not None and self._pinned_specs[0] == self._sources_named():
            return list(self._pinned_specs[1])
        if self.sources_path:
            try:
                with open(self.sources_path, encoding="utf-8") as fh:
                    raw = json.load(fh)
            except json.JSONDecodeError as exc:
                raise ManifestError(f"the sources manifest {self.sources_path} is not JSON: {exc.msg}, line "
                                    f"{exc.lineno}") from None
            except (OSError, UnicodeDecodeError) as exc:  # its words, never its contents
                raise ManifestError(f"the sources manifest {self.sources_path} cannot be read "
                                    f"({type(exc).__name__})") from None
            return manifest_specs(raw, self.sources_path)
        return [SourceSpec(id=self.source_id or "acme", kind="postgres",
                           target=self.pg_dsn or "", catalog="src", schema="public")]

    @field_validator("*", mode="before")
    @classmethod
    def _blank_optional_number_is_unset(cls, value, info):
        # `.env.example` renders each unset optional setting as `MNEMIQ_<NAME>=`, and a sourced copy sets the variable to
        # "", which an optional number refuses, failing every boot. One rule for every optional field that is not text,
        # rather than one validator per field: a number added later with no default is covered without anyone
        # remembering to, and tests/test_blank_optional_settings.py loads the whole template to prove it. A text
        # setting keeps the blank it was given, and a bad value is still refused, not read as unset.
        if isinstance(value, str) and not value.strip() and info.field_name in _OPTIONAL_NON_TEXT:
            return None
        return value

    @field_validator("corrections_min_similarity", mode="before")
    @classmethod
    def _blank_similarity_is_unset(cls, value):  # as a sourced copy of `.env.example` sets it, for the reason above
        return None if isinstance(value, str) and not value.strip() else value

    @field_validator("guard_fanout", mode="before")
    @classmethod
    def _auto_is_unset(cls, value):
        # `.env.example` renders an unset default as `MNEMIQ_GUARD_FANOUT=`, and a sourced copy
        # sets the variable to "" -- which a plain optional bool refuses, failing every boot.
        if isinstance(value, str) and value.strip().lower() in ("", "auto"):
            return None
        return value

    @classmethod
    def env_example(cls) -> str:
        """A `.env.example` template rendered from the schema: one MNEMIQ_<NAME>=<default> line per
        field with its description. Secrets render with an empty value (never a real one)."""
        lines = ["# mnemiq configuration -- generated by `mnemiq config`. Copy to .env.",
                 "# Secrets show empty; fill them in your own .env (never commit real values).", ""]
        for name, info in cls.model_fields.items():
            env = (info.validation_alias if isinstance(info.validation_alias, str)
                   else f"MNEMIQ_{name.upper()}")
            secret = any(h in name for h in _SECRET_HINTS)
            default = "" if (secret or info.default is None) else info.default
            desc = info.description or ""
            lines.append(f"{env}={default}  # {desc}".rstrip())
        return "\n".join(lines) + "\n"


def identity_from_settings(settings: "Settings | None"):
    """Standalone (no-AF) identity from config. AF replaces this with a JWT-carried identity."""
    from mnemiq.auth.roles import normalize_roles
    from mnemiq.contract import IdentityContext

    return IdentityContext(
        tenant_id=(settings.tenant if settings else None) or "local",
        principal_id=(settings.principal if settings else None) or "local",
        # STRIPPED, because `MNEMIQ_ROLES=analyst, viewer` is what a person writes and it yielded a
        # role named " viewer" -- which matches nothing in the policy, grants nothing, and produces
        # the same accurate-sounding "no tables are available" that #4 was filed about. The same
        # normalizer reads a token's roles claim and the identity map, so no surface strips differently.
        roles=normalize_roles(((settings.roles if settings else "") or "").split(",")),
    )


_OPTIONAL_NON_TEXT = _optional_non_text(Settings)
