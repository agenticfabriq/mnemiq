"""Which database a snapshot was made from, and whether the one a deployment reads is another.

A source is known by its id everywhere, and an id can be pointed at another database. A snapshot's checks hold for the
database it was made from: whether a join repeats rows, which values a column holds. So each snapshot says which that was
(`Snapshot.made_from`), and no door uses it on one known to be another, unless the source's entry says, under `same_as`,
that the two are one."""

from __future__ import annotations

import json
import logging
import os
import re
import string
from dataclasses import replace

from mnemiq.config import SamePlace, Settings, SourceSpec
from mnemiq.contract.semantic import Place
from mnemiq.redact import SHOWN_KEYS

logger = logging.getLogger(__name__)

_FILES = ("sqlite", "duckdb")
_DEFAULT_SCHEMA = {"postgres": "public", "sqlite": "main", "duckdb": "main"}
_URL = re.compile(r"[A-Za-z][A-Za-z0-9+.\-]+:")  # a scheme of two letters or more, which no drive is
# libpq reads a URI's user up to its first `@` or `/`, so one left unescaped in a password leaves the rest of it in a part kept
# here; and it takes a whole connection string written as a database's name for that name.
_MAY_HOLD_A_PASSWORD = re.compile(r"[@=]|://")
_ASCII_CASE = str.maketrans(string.ascii_uppercase, string.ascii_lowercase)
_EASY = re.compile(r"[A-Za-z0-9_.\-]*")  # what a host or a service may hold in Oracle's short form, `host:port/service`
_CREDENTIAL = re.compile(r"(password|secret|secret_access_key|token)\s*=", re.IGNORECASE)  # how such an option's name ends
_SAYS_WHERE = re.compile(r"[/(:]")  # an Oracle connect string that is no alias of a `tnsnames.ora`


def read(kind: str, target: str, schema: str | None, *, database: str | None = None, config_dir: str | None = None) -> Place:
    """The place `target` names, of its parts that say where it is: never a user, a password or an option, nor any piece of a
    string that cannot be read, whose address is unknown."""
    return Place(kind=kind, source_schema=schema or _DEFAULT_SCHEMA.get(kind), database=database,
                 address=_address(kind, target, config_dir))


def place_of(spec: SourceSpec, settings: Settings, database: str | None = None) -> Place:
    """The place `spec` names, where the database there calls itself `database`: None where it was not asked."""
    schema = spec.schema or (settings.oracle_user if spec.kind == "oracle" else None)
    return read(spec.kind, spec.target, schema, database=database, config_dir=settings.oracle_config_dir)


def oracle_address(target: str, config_dir: str | None = None) -> str:
    """Where the Oracle connect string `target` leads, as a target of its own that says nothing else: what a DuckDB copy records
    of its source. Empty where it cannot be read as one place, or as the same one once it is written so."""
    found = read("oracle", target, None, config_dir=config_dir)
    said = "" if found.address is None else _target(found)
    again = read("oracle", said, None)
    return said if again.address is not None and not differences(found, again) else ""


def holds_a_password(target: str) -> bool:
    """Whether an Oracle connect string that a copy was made by has a password in it, as an option. Never a user's: mnemiq
    gives the user and the password apart from the string, and one that names them too does not connect (measured)."""
    return _CREDENTIAL.search(target) is not None


def by_dsn(spec: SourceSpec, settings: Settings) -> SourceSpec:
    """`spec` as a script reads it that connects by MNEMIQ_PG_DSN, in `public`, whatever the entry says. What the entry says
    under `same_as` is of the entry's own database, so it goes with the DSN only where both name one, and the same."""
    read_as = replace(spec, kind="postgres", target=settings.pg_dsn or "", schema="public")
    own, this = place_of(spec, settings), place_of(read_as, settings)
    named = own.address is not None and this.address is not None and ("dbname" in this.address or "service" in this.address)
    return read_as if named and not differences(own, this) and _written(own) == _written(this) else replace(read_as, same_as=())


def connected(adapter, specs: list[SourceSpec], settings: Settings) -> dict[str, Place]:
    """Where `adapter` reached each source of `specs`, and what the database there calls itself. Read once it is connected and
    kept: a link or an alias can lead elsewhere afterwards, and the connection stays where it is."""
    found = {}
    for spec in specs:
        here = place_of(spec, settings, _asked(adapter, spec))
        if "path" in (here.address or {}):
            here = here.model_copy(update={"address": {"path": _where(here)[0]}})
        found[spec.id] = here
    return found


def _asked(adapter, spec: SourceSpec) -> str | None:
    """What the database behind `spec` calls itself, asked through `adapter`. None where it has no such name or did not say:
    it is then told by its address alone."""
    if (ask := getattr(adapter, "database_name", None)) is None:  # one built by hand, as an evaluation's
        return None
    try:
        return ask(spec.catalog) or None
    except Exception as exc:  # noqa: BLE001 -- its class alone: a driver's words can quote the connection string
        logger.warning("source %r did not say which database it is (%s), so it is told by its address alone", spec.id,
                       type(exc).__name__)
        return None


def made_from(spec: SourceSpec, settings: Settings, adapter) -> list[Place]:
    """What a snapshot made through `adapter` records: the source's place, and, for a DuckDB copy of an Oracle source, that of
    the source it is a copy of, since the store made on the copy is served there."""
    found = [place_of(spec, settings, _asked(adapter, spec))]
    if spec.kind == "duckdb" and (copied := adapter.copied_from()) is not None:
        target, owner, database = copied
        if holds_a_password(target):
            logger.warning("source %r is a copy that holds a password: an earlier version of the copy script recorded the whole "
                           "connection string it was given. Make the copy again in a new file, delete this one, and change the "
                           "password if the file has been anywhere else", spec.id)
        # An earlier version recorded an alias as it was written. It led where the `tnsnames.ora` of that machine says, and this
        # may be another.
        says_where = _SAYS_WHERE.search(target) is not None
        found.append(origin := read("oracle", target if says_where else "", owner, database=database))
        if origin.address is None:
            logger.warning("source %r is a copy of an Oracle source, and %s. So a store made on it is told from another database's by "
                           "%s alone: %s", spec.id,
                           "its address could not be read here" if says_where else "it does not record that one's address",
                           "the schema and the pluggable database's name" if database else "the schema",
                           "install mnemiq[oracle], which reads it, and enrich again" if says_where else
                           "make the copy again, from a connection string that names one service")
    return found


def another_copy(kept: list[Place], here: list[Place]) -> bool:
    """Whether a DuckDB file is a copy of another source than the file a snapshot made from `kept` was made on: its path tells the
    file, and not what was copied into it since."""
    if not kept or here[0].kind != "duckdb":
        return False
    its, mine = ([one for one in places if one.kind == "oracle"] for places in (kept, here))
    return bool(its) != bool(mine) or any(differences(*pair) for pair in zip(its, mine, strict=False))


def differences(here: Place, there: Place) -> list[str]:
    """What is known to differ between two places, named; none where they may be one. Known: an address that cannot be read
    and a name that was not asked differ from nothing, and a setting a string leaves out differs from one written."""
    if here.kind != there.kind:
        return ["kind"]
    found = []
    if here.source_schema and there.source_schema and _schema(here.kind, here.source_schema) != _schema(there.kind, there.source_schema):
        found.append("schema")
    if here.address is not None and there.address is not None and _where(here) != _where(there):
        found.append("path" if there.kind in _FILES else "address")
    if _another_name(here, there):
        found.append("database")
    return found


def elsewhere(settings: Settings, spec: SourceSpec, places: list[Place], here: Place | None = None) -> str | None:
    """Why a snapshot made from `places` is not used on the source `spec` names, or None. `here` is where that was reached
    (`connected`); without it, nothing has connected, and what is written is compared. A snapshot that says no place is from
    before snapshots did, and is used as it was. Superset mode holds one to its own record of the Superset database
    (`runtime.superset_source_refusal`)."""
    if settings.superset_mode or not places:
        return None
    here = here or place_of(spec, settings)
    if any(not differences(here, there) for there in places):
        return None
    if any(_same(item, here, there, settings.oracle_config_dir) for there in places for item in spec.same_as):
        return None
    there = next((one for one in places if one.kind == here.kind), places[0])
    item = json.dumps([_item(here, there)], ensure_ascii=False)
    manifest = "" if settings.sources_path else " (this deployment names its source by MNEMIQ_PG_DSN: write it in a manifest, " \
                                                "MNEMIQ_SOURCES_PATH, to say so)"
    # The parts of the entry that differ and not what it holds there: nothing may have connected by it yet, and a string typed
    # wrong can hold a password where a host is read.
    return (f"the snapshot of source {spec.id!r} was made from another database than the one it names now: from {_shown(there)}. "
            f"What differs: {', '.join(differences(here, there))}. What it says of one database does not hold for another. Run "
            f"`mnemiq enrich`, then `mnemiq build`, to describe this one; or, if they are one database, say so in the source's "
            f"entry{manifest}:\n  \"same_as\": {item}")


def _address(kind: str, target: str, config_dir: str | None) -> dict[str, str] | None:
    if not target:  # a deployment that names no source yet: it says nothing, and not that the defaults are meant
        return None
    if kind == "postgres":
        from mnemiq.adapters.duckdb import UnparseableDSN, parse_dsn

        try:
            given = parse_dsn(target)
        except UnparseableDSN:
            return None
        found = {key: str(given[key]) for key in SHOWN_KEYS if given.get(key)}
        return None if any(_MAY_HOLD_A_PASSWORD.search(value) for value in found.values()) else found
    if kind == "oracle":
        return _oracle_address(target, config_dir)
    if not _URL.match(target):  # each `..` is kept: after a link, it leads up from where the link does
        parts = "/".join(part for part in target.split("/") if part not in ("", "."))
        return {"path": f"/{parts}" if target.startswith("/") else parts or "."}
    # Its query can hold a key; and what stands before an `@` cannot be told from a password that holds a `/` or a `?`.
    return None if "@" in target else {"path": target.partition("?")[0]}


def _oracle_address(target: str, config_dir: str | None) -> dict[str, str] | None:
    """As the driver reads it, an alias through `tnsnames.ora`; None where it cannot, or is not installed. What it takes for a
    host and a service is where it connects, so of a string that did connect no part of them is anything else."""
    try:
        import oracledb

        params = oracledb.ConnectParams(**({"config_dir": config_dir} if config_dir else {}))
        params.parse_connect_string(target)
    except Exception:  # noqa: BLE001 -- its message can quote the string, and is not kept
        return None

    def listed(value) -> list[str]:  # one for each address or description, empty where that gives none
        return [str(one or "") for one in (value if isinstance(value, (list, tuple)) else [value])]

    services, sids = listed(params.service_name), listed(params.sid)
    if not params.host or any(len({_fold(one) for one in given}) > 1 for given in (services, sids)):
        return None  # its descriptions lead to several databases, which is no one place
    found = {"host": ",".join(listed(params.host)), "port": ",".join(listed(params.port)), "service": services[0], "sid": sids[0]}
    return {key: value for key, value in found.items() if value}


def _fold(name: str) -> str:
    """Without regard to ASCII case, as DuckDB compares names: `casefold` also makes one of two schemas a database can hold."""
    return name.translate(_ASCII_CASE)


def _schema(kind: str, name: str) -> str:
    return name.upper() if kind == "oracle" else _fold(name)  # as `OracleAdapter` reads an owner's name


def _where(place: Place) -> tuple:
    """Its address as two places are compared by it: several hosts are the set of them, each with its port."""
    at = place.address
    if place.kind in _FILES:
        path = at.get("path", "")
        return (path if _URL.match(path) else os.path.realpath(path),)
    hosts, addresses, ports = (at.get(key, "").split(",") for key in ("host", "hostaddr", "port"))
    default = "5432" if place.kind == "postgres" else ""

    def nth(given: list[str], n: int) -> str:
        return given[0] if len(given) == 1 else given[n] if n < len(given) else ""

    each = {(host if (host := nth(hosts, n)).startswith("/") else _fold(host), nth(addresses, n), nth(ports, n) or default)
            for n in range(max(len(hosts), len(addresses)))}
    service = at.get("service", "")
    return (frozenset(each), service if place.kind == "postgres" else _fold(service), _fold(at.get("sid", "")))


def _another_name(here: Place, there: Place) -> bool:
    """Whether the two databases are known by different names: the ones they give themselves, else the ones written."""
    if here.database and there.database:
        return not _same_name(here.kind, here.database, there.database)
    written = [(place.address or {}).get("dbname") for place in (here, there)]
    return all(written) and written[0] != written[1]


def _same_name(kind: str, one: str, other: str) -> bool:
    if kind != "oracle":
        return one == other
    # The container's name and the pluggable database's, or the second alone, which is all a copy records.
    (container, _, name), (another, _, its) = _fold(one).rpartition("/"), _fold(other).rpartition("/")
    return name == its and (not container or not another or container == another)


def _written(place: Place) -> tuple:
    return _where(place), place.address.get("dbname")


def _same(item: SamePlace, here: Place, there: Place, config_dir: str | None) -> bool:
    """Whether `item` of the source at `here` says that `there` is that source: only what it says. An address it names was this
    database's, and not every database's that answers there: one known by another name has to be named too, by `database` or
    in the target."""
    kind, schema = item.kind or here.kind, item.schema or here.source_schema
    if kind != there.kind or _schema(kind, schema or "") != _schema(kind, there.source_schema or ""):
        return False
    named = None
    if item.target is None:
        if there.address is not None and (here.address is None or here.kind != kind or _written(here) != _written(there)):
            return False
    else:
        said = read(kind, item.target, schema, config_dir=config_dir)
        if said.address is None or there.address is None or _written(said) != _written(there):
            return False
        if here.kind != kind or here.address is None or _written(said) != _written(here):  # else it names what the entry does
            named = said.address.get("dbname")
    if item.database:
        return not there.database or _same_name(kind, item.database, there.database)
    return not _another_name(here, there) or (named is not None and there.database in (None, named))


def _item(here: Place, there: Place) -> dict[str, str]:
    """The `same_as` item that says `there` is the source at `here`."""
    found = {} if there.kind == here.kind else {"kind": there.kind}
    own = there.address is None or (here.kind == there.kind and here.address is not None and _written(here) == _written(there))
    if not own:
        found["target"] = _target(there)
    if there.source_schema and _schema(there.kind, there.source_schema) != _schema(there.kind, here.source_schema or ""):
        found["schema"] = there.source_schema
    # Unless it goes without saying: neither the database here says another name nor the target printed, which can hold a
    # pooler's. Where the one here was not asked, as at a build, and the target holds none, it may say another when a server asks.
    written = None if own else there.address.get("dbname")
    unlike = _another_name(here, there) or (written != there.database if written else here.database is None)
    if there.database and unlike:
        found["database"] = there.database
    return found


def _target(place: Place) -> str:
    """A target that names `place`'s address, as a manifest's entry gives one."""
    at = place.address
    if place.kind in _FILES:
        return at.get("path", "")
    if place.kind == "postgres":
        from psycopg.conninfo import make_conninfo

        return make_conninfo(**{key: at[key] for key in SHOWN_KEYS if key in at}) or "port=5432"  # the client's own defaults, which an entry cannot give as nothing
    hosts, ports = at.get("host", "").split(","), at.get("port", "").split(",")
    if "sid" not in at and all(_EASY.fullmatch(part) for part in (*(host.replace(":", "") for host in hosts), at.get("service", ""))):
        hosts = [f"[{host}]" if ":" in host else host for host in hosts]  # as this form alone writes an IPv6 address
        # Its `/` stays where there is no service: without one the driver takes the whole for an alias.
        return f"{','.join(f'{host}:{port}' for host, port in zip(hosts, ports, strict=False))}/{at.get('service', '')}"
    each = "".join(f"(ADDRESS=(PROTOCOL=TCP)(HOST={host})(PORT={port}))" for host, port in zip(hosts, ports, strict=False))
    named = "".join(f"({name}={at[key]})" for name, key in (("SERVICE_NAME", "service"), ("SID", "sid")) if key in at)
    return f"(DESCRIPTION=(ADDRESS_LIST={each})(CONNECT_DATA={named}))"


def _shown(place: Place) -> str:
    where = "an address that could not be read" if place.address is None else _target(place)
    named = f", a database that calls itself {place.database!r}" if place.database else ""
    return f"{place.kind} at {where}, schema {place.source_schema!r}{named}"
