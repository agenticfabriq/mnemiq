"""The functions an Oracle schema behind Superset defines, what each name a statement calls reaches through a synonym, and
the schema's virtual columns, read live from Oracle's data dictionary, in the shapes the guards read them
(`mnemiq.sql.functions`): a statement's calls asked by name, as direct mode asks Oracle (`resolve_called_functions`).

They are read through the extension's `catalogue_read` (`mnemiq.superset.extension.catalogue_read`), never through
`execute_sql`. Superset's access check refuses a person granted datasets, rather than the database, every table that is
not a dataset of theirs, so Oracle's dictionary views (`ALL_OBJECTS`, `ALL_PROCEDURES`, `ALL_SYNONYMS`, `ALL_TAB_COLS`)
would be refused them. The tool runs fixed statements on the connection `execute_sql` opens for the person, and takes
no statement from its caller. No `DBMS_UTILITY.NAME_RESOLVE`: each name's synonym is followed a hop at a time in the
dictionary, and one that cannot be followed to its end (over a database link, around a cycle, to nothing, or to a name
in another schema the session's dictionary lists nothing for) refuses a call naming it.

Each kind is read a page at a time, each page continuing after the last row read, as `PostgresCatalogue` continues: no
row is read twice, and none present from the first page to the last is skipped, though a row the dictionary gains
between two pages, ordered before the last row read, is not read until the next request asks again. A read that fails
raises, whatever the page: a catalogue that could not be read is never answered as an empty one.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from functools import cached_property

from mnemiq.sql.functions import CalledFunctions, split_qualified
from mnemiq.superset.extension import MAX_CALLED_NAMES, CatalogueRefused
from mnemiq.superset.payload import SupersetQueryFailed


class NotReadOnOracle(SupersetQueryFailed):
    """A part of the catalogue Superset mode does not read on Oracle, asked for: refused, never answered as empty."""


# What each part not read on Oracle is refused with.
_NO_WHOLE_INVENTORY = ("on Oracle the functions a statement may call are read for the names it calls, and this one's "
                       "could not be read from it, so it was not decided; write the statement so its calls can be read")
_NO_BUILTINS = ("Oracle's builtins are not read: Oracle takes a builtin before a schema function of the same name, so "
                "no call can reach a user function under a builtin's name (`binder_prefers_builtins`), as direct mode "
                "reads none either")
_NO_TABLE_CATALOGUE = ("Superset mode on Oracle reads no tables, columns, keys or views of its own: the snapshot it "
                       "serves was enriched directly from Oracle")

# The longest name Oracle stores, in characters: a longer one names nothing a call could reach.
MAX_ORACLE_NAME = 128
# What a qualified call the tool left unanswered is refused with.
_UNANSWERED_PAIR = ("Superset's mnemiq extension gave an answer this mnemiq cannot read about the Oracle schema's "
                    "catalogue: an operator checks that the extension and mnemiq are the same release")

def _askable(name: str) -> bool:
    """Whether `name` could be a name Oracle stores: not blank once its spaces are taken off, nor longer than
    `MAX_ORACLE_NAME`. One that could not names no synonym, and is never sent."""
    return bool(name.strip()) and len(name) <= MAX_ORACLE_NAME


# One page of a kind: its rows, and whether rows are left after them.
Page = tuple[list[tuple[str, ...]], bool]


class OracleCatalogue:
    """What the guards read of the Oracle schema `read` reads, in the shapes direct mode's `OracleAdapter` gives them.
    `read(kind, after, asked)` reads one page of one kind of the extension's `catalogue_read`, after the row `after`
    (None for the first), for the synonyms of the names `asked`, or the qualified calls of the parts
    `asked` (None for any other kind), as the database has it now, and raises where it cannot.

    The functions and the virtual columns are read once, and each name's synonym and each qualified call once, on the
    first answer made of it; a read that raises is not remembered, and the next call asks again."""

    def __init__(self, read: Callable[[str, tuple[str, ...] | None, list | None], Page]) -> None:
        self._read_page = read
        # What each name asked of the synonyms reaches: `function`, `link`, both, or neither (an empty set).
        self._reaches: dict[str, set[str]] = {}
        # What each qualified call asked reaches: `function`, `oracle`, `link` or `placed`, by its parts as stored.
        self._placed: dict[tuple[str, ...], str] = {}

    def resolve_called_functions(self, names: Iterable[str]) -> CalledFunctions:
        """(defined, unresolvable) among `names`, folded to lower case, as direct mode's `resolve_called_functions`
        answers for exactly these names: defined, the schema's standalone functions, its packages' members and the
        synonyms whose chain ends at a function; unresolvable, the synonyms that cannot be followed to their end,
        which refuse a call naming them without counting as the schema's functions. A name both is defined.

        A qualified call (`qualified_call`'s `qualifier.name`) is answered by its qualifier and name as Oracle stores
        them (the extension's `qualified` kind): defined where it runs a user's code, and where it runs Oracle's own
        that mnemiq does not allow, then in `oracle_code` too; unresolvable where it cannot be followed; and in neither
        where it runs none (`resolves_qualified_calls`). A name longer than Oracle stores
        (`MAX_ORACLE_NAME`), or blank once its spaces are taken off, names no synonym and is not sent; a qualified one
        with such a part, or of more than three parts, is unresolvable, unasked.

        The synonyms and the qualified calls are read only for names not asked before, `MAX_CALLED_NAMES` a call."""
        asked = sorted({str(name) for name in names})
        qualified = {name: pair for name in asked if (pair := split_qualified(name)) is not None}
        wanted = sorted({name.lower() for name in asked if name not in qualified})
        if not asked:
            return CalledFunctions([], [])
        defined_qualified, unresolvable_qualified, oracle = self._resolve_qualified(qualified)
        if not wanted:
            return CalledFunctions(defined_qualified, unresolvable_qualified, oracle)
        own = {name for (name,) in self._functions}
        missing = [name for name in wanted if name not in self._reaches and _askable(name)]
        self._reaches.update({name: set() for name in wanted if not _askable(name)})
        for start in range(0, len(missing), MAX_CALLED_NAMES):
            batch = missing[start:start + MAX_CALLED_NAMES]
            told: dict[str, set[str]] = {name: set() for name in batch}
            for name, reaches in self._read("synonyms", batch):
                told[name].add(reaches)
            self._reaches.update(told)
        defined = sorted(name for name in wanted if name in own or "function" in self._reaches[name])
        unresolvable = sorted(name for name in wanted if "link" in self._reaches[name] and name not in defined)
        return CalledFunctions(sorted(defined + defined_qualified), sorted(unresolvable + unresolvable_qualified),
                               oracle)

    def _resolve_qualified(self, asked: dict[str, tuple[str, ...]]) -> tuple[list[str], list[str], list[str]]:
        """(defined, unresolvable, oracle) among the qualified calls `asked` (each called name with its parts), answered
        by the name as asked, a call of Oracle's own code mnemiq does not allow in `defined` and `oracle` alike; every
        call asked must be answered, and one the tool leaves out ends the request as an answer
        this mnemiq cannot read (`CatalogueRefused`). A call of more than three parts, or with a part no Oracle name
        can be (blank once its spaces are taken off, or longer than `MAX_ORACLE_NAME`), is unresolvable, unasked."""
        unaskable = {call for call in asked.values()
                     if len(call) > 3 or any(not part.strip() or len(part) > MAX_ORACLE_NAME for part in call)}
        self._placed.update({call: "link" for call in unaskable})
        missing = sorted({call for call in asked.values() if call not in self._placed})
        for start in range(0, len(missing), MAX_CALLED_NAMES):
            batch = missing[start:start + MAX_CALLED_NAMES]
            told = {tuple(part for part in row[:3] if part): row[3] for row in
                    self._read("qualified", [list(call) for call in batch])}
            if set(told) != set(batch):
                raise CatalogueRefused(_UNANSWERED_PAIR, detail=f"{len(set(batch) - set(told))} qualified calls left out")
            self._placed.update(told)
        defined = [name for name, pair in asked.items() if self._placed[pair] in ("function", "oracle")]
        unresolvable = [name for name, pair in asked.items() if self._placed[pair] == "link"]
        oracle = [name for name, pair in asked.items() if self._placed[pair] == "oracle"]
        return sorted(defined), sorted(unresolvable), sorted(oracle)

    def user_functions(self) -> list[str]:
        """Raises: see `_NO_WHOLE_INVENTORY`. The whole inventory would need every synonym the session can see, which is
        never read, and an answer without them would read a synonym of a function as a builtin."""
        raise NotReadOnOracle(_NO_WHOLE_INVENTORY)

    def unresolvable_aliases(self) -> list[str]:
        """Raises, as `user_functions` does."""
        raise NotReadOnOracle(_NO_WHOLE_INVENTORY)

    def reachable_user_functions(self) -> list[str]:
        """Raises, as `user_functions` does."""
        raise NotReadOnOracle(_NO_WHOLE_INVENTORY)

    def builtin_functions(self) -> list[str]:
        """Raises: see `_NO_BUILTINS`."""
        raise NotReadOnOracle(_NO_BUILTINS)

    def virtual_columns(self) -> list[tuple[str, str, str]]:
        """(table, column, expression) for each virtual column of the schema's tables Superset lets the person read,
        the names and the expression as the dictionary stores them, as direct mode's `virtual_columns`."""
        return [(table, column, expression) for table, column, expression in self._virtual_columns]

    def tables(self) -> list[str]:
        """Raises: see `_NO_TABLE_CATALOGUE`."""
        raise NotReadOnOracle(_NO_TABLE_CATALOGUE)

    def columns(self) -> list[tuple[str, str, str]]:
        """Raises, as `tables` does."""
        raise NotReadOnOracle(_NO_TABLE_CATALOGUE)

    def foreign_keys(self) -> list[tuple[str, str, str, str, str]]:
        """Raises, as `tables` does."""
        raise NotReadOnOracle(_NO_TABLE_CATALOGUE)

    def views(self) -> list[tuple[str, str, str]]:
        """Raises, as `tables` does."""
        raise NotReadOnOracle(_NO_TABLE_CATALOGUE)

    @cached_property
    def _functions(self) -> tuple[tuple[str, ...], ...]:
        return tuple(self._read("functions"))

    @cached_property
    def _virtual_columns(self) -> tuple[tuple[str, ...], ...]:
        return tuple(self._read("stored_virtual_columns"))

    def _read(self, kind: str, names: list | None = None) -> list[tuple[str, ...]]:
        """Every row of `kind` (for `names`, the synonyms' names or the qualified calls' parts), a page at a time, each
        page after the last row read, until a page says none are left."""
        rows: list[tuple[str, ...]] = []
        after: tuple[str, ...] | None = None
        while True:
            page, more = self._read_page(kind, after, names)
            rows.extend(page)
            if not more:
                return rows
            after = page[-1]
