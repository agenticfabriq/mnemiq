"""A table name spelled as each engine stores it unquoted, for tests that run one statement on several.

The deciders decide a table reference only where the engine reads it as a name the grant holds, as
written (M223): Oracle stores an unquoted `claim` as CLAIM and reads `claim` as CLAIM, so a grant
keyed `claim` there is a quoted lowercase table. A test whose subject is not the table's name writes
it once and spells it per engine with these.
"""
from __future__ import annotations

import re

from mnemiq.sql.identifiers import resolve


def stored(name: str, engine: str | None) -> str:
    """How `engine` stores the unquoted `name`."""
    return resolve(name, quoted=False, dialect=engine)


def as_stored(text: str, engine: str | None, *names: str) -> str:
    """`text` with each of `names`, as a whole word, spelled as `engine` stores it unquoted."""
    for name in names:
        text = re.sub(rf"(?<![\w.\"]){re.escape(name)}(?![\w\"])", stored(name, engine), text)
    return text


def columns_stored(mapping: dict, engine: str | None) -> dict:
    """`mapping`, table to column names, with every column name spelled as `engine` stores it unquoted: on Oracle a
    column the grant lists `id` was created quoted, and an unquoted `id` reads ID."""
    return {table: {stored(column, engine) for column in names} for table, names in mapping.items()}


def keyed(mapping: dict, engine: str | None, *names: str) -> dict:
    """`mapping` with each key among `names` spelled as `engine` stores it unquoted."""
    return {stored(k, engine) if k in names else k: v for k, v in mapping.items()}


def policy_keyed(policy, engine: str | None, *names: str):
    """An `AccessPolicy` with each table among `names` spelled as `engine` stores it unquoted."""
    from dataclasses import replace

    def table(t: str) -> str:
        return stored(t, engine) if t in names else t

    return replace(policy,
                   denied={(table(t), c) for t, c in policy.denied},
                   masked={(table(t), c) for t, c in policy.masked},
                   row_filters=keyed(policy.row_filters, engine, *names),
                   policy_schema=keyed(policy.policy_schema or {}, engine, *names))


def policy_columns_stored(policy, engine: str | None, *columns: str):
    """An `AccessPolicy` with every column name spelled as `engine` stores it unquoted, and each of `columns`, as a
    whole word, spelled so in its row filters' texts."""
    from dataclasses import replace

    return replace(policy,
                   denied={(t, stored(c, engine)) for t, c in policy.denied},
                   masked={(t, stored(c, engine)) for t, c in policy.masked},
                   row_filters={t: as_stored(f, engine, *columns) for t, f in policy.row_filters.items()},
                   policy_schema=columns_stored(policy.policy_schema or {}, engine))
