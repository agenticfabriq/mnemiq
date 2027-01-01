"""**M107.** Loading a DuckDB extension without reaching the network when nothing may.

`INSTALL x` fetches `x` from extensions.duckdb.org when it is not already in the extension
directory, and DuckDB also installs a known extension on demand by itself
(`autoinstall_known_extensions`, on by default). So under MNEMIQ_LOCAL_ONLY the store's
`INSTALL fts` -- and an adapter's `INSTALL postgres` -- reached the internet on a
fresh machine, after `assert_local_only` had printed that the deployment was verified local.

Under local-only an extension is LOADED only if it is already installed (or built in), and
refused otherwise, naming what to pre-seed; DuckDB's own auto-install is switched off on the
connection. Everywhere else it is `INSTALL` then `LOAD`, as before.

How a local-only machine gets its extensions is the owner's call, 2026-10-12: the operator
pre-seeds them, not mnemiq bundling them -- the three come to about 63 MB per platform and DuckDB
version (measured, osx_arm64, DuckDB 1.5.4). `fetch_extensions` (`mnemiq extensions fetch`) is
the one command that does it on a connected machine, and `check_extensions` is the boot check
that loads each one this deployment needs before anything runs.
"""

from __future__ import annotations

import gzip
import re
import urllib.request
import zlib
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager, suppress
from pathlib import Path

import duckdb

# What every deployment loads: the store's full-text index.
STORE_EXTENSIONS = ("fts",)
# The scanner each source kind attaches through, by the name an adapter asks for -- DuckDB files
# `postgres` as `postgres_scanner`. `adapters.resolve` and `adapters.federated` read it from here.
SOURCE_EXTENSIONS = {"postgres": "postgres", "sqlite": "sqlite"}
# Everything mnemiq can load: what `mnemiq extensions fetch` downloads when given no names.
ALL_EXTENSIONS = (*STORE_EXTENSIONS, *SOURCE_EXTENSIONS.values())
# Where DuckDB's own `INSTALL` downloads from. It answers Python's default User-Agent,
# `Python-urllib/3.x`, with 403 and other agents with 200 (measured 2026-10-12), so the fetch names
# itself.
_REPOSITORY = "https://extensions.duckdb.org"
_USER_AGENT = f"mnemiq-extensions-fetch (DuckDB {duckdb.__version__})"
# A DuckDB platform name -- `linux_amd64`, `osx_arm64`, `windows_amd64_mingw` -- and nothing a path
# could be made of: it becomes a directory under `--out` (Codex's review of M107).
_PLATFORM = re.compile(r"[a-z0-9_]+")


def connect_duckdb(database: str = ":memory:", *, local_only: bool,
                   settings: Mapping[str, object] | None = None) -> duckdb.DuckDBPyConnection:
    """Every DuckDB connection mnemiq opens. **Codex's review of M107**: auto-install was switched
    off only inside `load_extension`, so a connection that loads no extension -- a native DuckDB
    source -- kept it on, and model-written SQL needing a known extension (`read_csv` on a URL needs
    `httpfs`) installed it by download. Under local-only it is off in the connection's config, so
    it holds before any ATTACH or query. `local_only` has no default: a caller decides.

    Auto-LOAD is off too (review gate): where `httpfs` was already installed, the same `read_csv`
    loaded it and fetched the URL -- measured, the request reached the server -- which is network
    egress from model-written SQL, and a query can carry data out in a URL. What stays usable is
    what is built in (`core_functions`, `icu`, `json`, `parquet`) and what is loaded by name
    through `load_extension`. The cost: an auto-loadable extension that never touches the network
    is no longer loaded on demand either -- measured with `sqlite_scan`, which auto-loads
    `sqlite_scanner` on an ordinary connection and is refused on a local-only one -- so a
    local-only query needing such an extension fails until it is loaded by name. Telling the two
    kinds apart per extension is not something DuckDB offers, and the network ones are the reason
    for local-only.

    `settings` are more of DuckDB's own, by name, that hold before anything is run on it."""
    config = dict(settings or {})
    if local_only:
        config |= {"autoinstall_known_extensions": False, "autoload_known_extensions": False}
    return duckdb.connect(database, config=config)


@contextmanager
def statement_cursor(con: duckdb.DuckDBPyConnection, setup: Sequence[str] = (), *,
                     transaction: bool = False) -> Iterator[duckdb.DuckDBPyConnection]:
    """A cursor of `con` for one call, closed after it: the call runs its statement and reads its result on a
    connection of its own on `con`'s database, the way DuckDB documents for using one database from several threads.
    The server answers requests on worker threads that share a source adapter's connection and the store's, and every
    call they make on either runs on one of these, so calls run side by side and an interrupt reaches the call's own
    statement.

    A cursor shares the database: its attached catalogs, its loaded extensions and every setting of GLOBAL scope, the
    extension switches and `lock_configuration` among them (measured on DuckDB 1.5.4). What a connection keeps for
    itself starts afresh on a cursor: `USE`'s catalog, schema and search path, and every setting of LOCAL scope. So
    `setup`, the statements that set that state on `con`, run on the cursor first, and a statement binds and runs on
    every call as it does on `con`.

    With `transaction`, the call is one transaction, its setup included, committed when it ends, unless the caller rolls
    that one back after the setup and is set up in another (`admitted_cursor`). One a fault leaves open is rolled back
    before the cursor closes, by a statement of its own, whose failure is left there: rolling back as it closes, DuckDB
    ends the process where a source has ended the transaction's connection (DuckDB 1.5.4). A connection with a pooled
    source attached (PostgreSQL) asks for it: the source's connection is the transaction's, so a call holds one at a
    time, its statements all on the same one, and the calls running at once bound the connections they hold. So
    does one with SQLite files alone, for each file to be to the statement as it was when it was asked for its views.
    Without one, each statement runs alone, at no cost of its own."""
    cursor = con.cursor()
    ended = not transaction
    try:
        if transaction:
            cursor.execute("BEGIN")
        for statement in setup:
            cursor.execute(statement)
        yield cursor
        if transaction:
            cursor.execute("COMMIT")
            ended = True
    finally:
        try:
            if not ended:
                with suppress(duckdb.Error):
                    cursor.execute("ROLLBACK")
        finally:
            cursor.close()


class ExtensionNotInstalled(RuntimeError):
    """MNEMIQ_LOCAL_ONLY is set and loading this extension would download it."""


class ExtensionsNotReady(RuntimeError):
    """MNEMIQ_LOCAL_ONLY is set and an extension this deployment loads is missing or will not load."""


def _extension_row(con: duckdb.DuckDBPyConnection, name: str) -> tuple[str, bool] | None:
    # By name or alias: an adapter asks for `postgres`, which DuckDB lists as `postgres_scanner`. DuckDB's functions named
    # in full, as every reading of its catalogue is where a source is attached (`mnemiq.adapters.duckdb.COLUMNS`).
    return con.execute(
        "SELECT extension_name, installed FROM system.main.duckdb_extensions() "
        "WHERE extension_name = ? OR system.main.list_contains(aliases, ?)",
        [name, name],
    ).fetchone()


def _platform(con: duckdb.DuckDBPyConnection) -> str:
    return con.execute("SELECT platform FROM system.main.pragma_platform()").fetchone()[0]


def _preseed(con: duckdb.DuckDBPyConnection, names: Iterable[str]) -> str:
    """How to pre-seed `names` here: where DuckDB looks -- a versioned, per-platform directory under
    the extension directory -- and the command that fetches them on a connected machine."""
    root = con.execute("SELECT system.main.current_setting('extension_directory')").fetchone()[0]
    platform, version = _platform(con), f"v{duckdb.__version__}"
    return (f"On a connected machine, run `mnemiq extensions fetch --platform {platform} --out "
            f"<dir> {' '.join(names)}` (the same mnemiq release, so DuckDB {duckdb.__version__}), "
            f"then copy <dir>/{version}/{platform}/ into "
            f"{root or '~/.duckdb/extensions'}/{version}/{platform}/ on this one.")


def load_extension(con: duckdb.DuckDBPyConnection, name: str, *, local_only: bool) -> None:
    if not local_only:
        con.execute(f"INSTALL {name}; LOAD {name};")
        return
    con.execute("SET autoinstall_known_extensions = false")
    row = _extension_row(con, name)
    if not (row and row[1]):
        # The file carries the extension's own name -- `postgres_scanner`, not `postgres`.
        file = f"{row[0] if row else name}.duckdb_extension"
        raise ExtensionNotInstalled(
            f"MNEMIQ_LOCAL_ONLY is set and the DuckDB extension {name!r} is not installed "
            f"({file}); installing it would download it from extensions.duckdb.org. Pre-seed it: "
            + _preseed(con, [name])
        )
    con.execute(f"LOAD {name}")


def check_extensions(names: Iterable[str]) -> list[str]:
    """The boot check under MNEMIQ_LOCAL_ONLY: load each of `names` on a throwaway local-only
    connection, so a deployment missing one refuses to start rather than mid-build (M107). Returns
    the extensions loaded, by DuckDB's names; raises `ExtensionsNotReady` naming every one that is
    missing or will not load.

    Loaded, not only looked up: a file of the right name that is not an extension, or is for
    another platform or DuckDB version, reads as installed and fails only at LOAD -- measured, a
    stray file reads `installed` and LOAD refuses it. Loading all three took 45 ms."""
    names = list(dict.fromkeys(names))
    con = connect_duckdb(local_only=True)
    try:
        loaded, problems = [], []
        for name in names:
            row = _extension_row(con, name)
            label = row[0] if row else name
            try:
                load_extension(con, name, local_only=True)
            except ExtensionNotInstalled:
                problems.append(f"{label}: not installed")
            except duckdb.Error as exc:
                problems.append(f"{label}: installed but does not load -- {str(exc).splitlines()[0]}")
            else:
                loaded.append(label)
        if problems:
            raise ExtensionsNotReady(
                "MNEMIQ_LOCAL_ONLY is set and DuckDB extensions this deployment loads are not "
                "ready; mnemiq never downloads one under local-only:\n  " + "\n  ".join(problems)
                + "\n\n" + _preseed(con, names)
            )
        return loaded
    finally:
        con.close()


def fetch_extensions(out: Path, names: Iterable[str] = ALL_EXTENSIONS, *,
                     platform: str | None = None,
                     urlopen: Callable = urllib.request.urlopen) -> list[Path]:
    """`mnemiq extensions fetch`: download `names` for `platform` -- this machine's by default --
    and this mnemiq's DuckDB, into `out/v<version>/<platform>/`, the layout DuckDB reads, to copy
    to a local-only machine. From the repository DuckDB's own `INSTALL` uses. The files are
    signed and DuckDB checks the signature at LOAD, so one altered in transit is refused where it
    is used; where `platform` is this machine's, each is loaded from `out` here as well, so a bad
    download is found before it is carried across."""
    if platform is not None and not _PLATFORM.fullmatch(platform):
        raise ValueError(f"not a DuckDB platform name: {platform!r} (e.g. linux_amd64, osx_arm64)")
    con = duckdb.connect(config={"autoinstall_known_extensions": False,
                                 "autoload_known_extensions": False})
    try:
        here, version = _platform(con), f"v{duckdb.__version__}"
        files = []
        for name in dict.fromkeys(names):
            row = _extension_row(con, name)
            if row is None:
                raise ValueError(f"DuckDB {duckdb.__version__} knows no extension {name!r}")
            files.append(row[0])
    finally:
        con.close()
    platform = platform or here
    target = Path(out) / version / platform
    target.mkdir(parents=True, exist_ok=True)
    written = []
    for file in files:
        url = f"{_REPOSITORY}/{version}/{platform}/{file}.duckdb_extension.gz"
        request = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
        try:
            with urlopen(request, timeout=60) as response:
                data = gzip.decompress(response.read())
        except (OSError, EOFError, zlib.error) as exc:  # the fetch, or a truncated/bad gzip
            raise RuntimeError(f"could not fetch {url}: {exc}") from exc
        path = target / f"{file}.duckdb_extension"
        part = path.with_name(path.name + ".part")
        part.write_bytes(data)
        part.replace(path)
        written.append(path)
    if platform == here:
        check = duckdb.connect(config={"autoinstall_known_extensions": False,
                                       "autoload_known_extensions": False,
                                       "extension_directory": str(out)})
        bad = []
        try:
            for path in written:
                try:
                    check.execute(f"LOAD {path.name.removesuffix('.duckdb_extension')}")
                except duckdb.Error as exc:
                    bad.append((path, str(exc).splitlines()[0]))
        finally:
            check.close()
        # Every file checked first, then each that failed removed: none is left in `out` to be
        # carried across, where the boot check would refuse it.
        for path, _ in bad:
            path.unlink()
        if bad:
            raise RuntimeError("downloaded but does not load, so removed:\n  " + "\n  ".join(
                f"{path.name}: {reason}" for path, reason in bad))
    return written


# The two settings a locked configuration still takes. A call sets each on its own cursor, for itself alone
# (`mnemiq.adapters.call_locks`), and neither lets a statement read anything it otherwise may not:
#
# * `pg_use_ctid_scan`: whether DuckDB reads a large PostgreSQL table in parts, each on a connection of its own. Open for a
#   read that gives way to a change, which reads such a table on the call's connection. Who sets it otherwise has a read
#   take more connections, or longer.
# * `catalog_error_max_schemas`: in how many schemas DuckDB looks for a name like one it does not find, for its error's "Did
#   you mean". Open for a look-up of a name that need not be there, for which DuckDB would open every source. Who raises it
#   again has a source opened that need not be, and at most a name of its in an error that by default has one already.
OPEN_SETTINGS = ("pg_use_ctid_scan", "catalog_error_max_schemas")


def external_access_off(con: duckdb.DuckDBPyConnection) -> None:
    """Once a connection's sources are attached, for good: DuckDB reads and writes no file but the sources' and its own
    temporary ones by its own means for a statement (`COPY`, `IMPORT`, `read_csv`), finds no variable of the process by
    a name, installs and loads no extension, keeps no secret, and takes no other temporary folder. That is all it stops,
    and takes the place of no check of a statement: which may be sent is for the deciders and the check right before it is
    sent, as before. The sources are read, written and connected to as before, a file attached is read as it is now, and
    DuckDB still writes what does not fit in memory to its own temporary folder (measured, DuckDB 1.5.4)."""
    for setting in ("python_enable_replacements", "autoinstall_known_extensions", "autoload_known_extensions",
                    "enable_external_access"):
        con.execute(f"SET GLOBAL {setting} = false")  # for each cursor of the connection too, which calls run on


def lock_configuration(con: duckdb.DuckDBPyConnection, *, local_only: bool) -> None:
    """The last step of a local-only connection's setup that runs model-written SQL: no later
    `SET` but of `schema` or `search_path` -- `SET autoload_known_extensions = true` above all --
    changes its configuration (Codex's review of #92). The deciders already refuse `SET` by shape; this makes the engine
    refuse it too.

    Measured on DuckDB 1.5.4: after it 158 of the 160 settings refuse a `SET`, unlocking
    included; `schema` and `search_path` still take one, and `LOAD`, `ATTACH` and `USE` still run --
    so the deciders' refusal of those stays the guard for them. `OPEN_SETTINGS` take one by our leave.
    The setting is the database's, not the connection's: it holds on every cursor of `con` too, which
    is where an adapter runs each statement (`statement_cursor`; measured).
    Last, because `load_extension` runs a `SET` of its own. Not the store's connection, which runs
    no model-written SQL."""
    if local_only:
        con.execute(f"SET allowed_configs = {list(OPEN_SETTINGS)}")
        con.execute("SET lock_configuration = true")
