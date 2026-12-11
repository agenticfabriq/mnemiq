"""A column's name is held to the grant as the engine reads it: an unquoted name folded as the engine folds it, a quoted
one as written.

PostgreSQL folds an unquoted name to lower case and keeps a quoted one, so with a column created as "Ssn" an unquoted
`Ssn` is the column ssn: where the table also has ssn, that one, granted or not; where another source of the FROM has
ssn, that source's; and where none has it, no column at all. The grant check matched the name as written, so a grant
of "Ssn" approved a bare `Ssn` while PostgreSQL read an ssn the grant leaves out, in the same table or in another source
of the FROM, through a row filter or a mask as well as without one. The shared binding and the grant check now read a
column's name as the engine does (`identifiers.columns_read`), and a name written as a granted column but read as
another is refused saying how to write it, in the same words whether or not a column of the name it is read as exists.
Oracle folds the other way and was already read so; DuckDB and SQLite read every spelling of a name alike, and a
schema holding two names that differ in case alone, which no catalog of theirs holds, is refused as the engine's choice;
an engine this package has no rules for reads a column's name as written, as before.

The cases that run their statements run them on the PostgreSQL server MNEMIQ_TEST_PG_KEYS_DSN names, directly and
through DuckDB's attachment, in schemas they make and drop; without it they skip, or fail where
MNEMIQ_TEST_PG_KEYS_REQUIRED is 1 (`tests/pg_server.py`). Each approved statement is run over the tables with every
column and over the same tables holding the granted columns alone, and must answer alike there and as the statement
asked answers there with no policy: a statement that reads a column the grant leaves out answers otherwise once that
column is gone.
"""

from __future__ import annotations

import uuid
from pathlib import Path

import duckdb
import pytest

from mnemiq.authz.grants import GrantSet
from mnemiq.sql.decide import decide
from mnemiq.sql.decide_write import decide_write
from mnemiq.sql.policy import AccessPolicy
from mnemiq.sql.verdict import Refusal
from tests.pg_server import server_dsn

SINK = {"sink": {"id", "x"}}


def _policy(schema, kind, filtered="claim", masked=("claim", "Ssn")):
    schema = {t: set(c) for t, c in schema.items()}
    if kind == "filter":
        return AccessPolicy(row_filters={filtered: "id > 0"}, policy_schema=schema)
    if kind == "mask":
        return AccessPolicy(masked={masked}, policy_schema=schema)
    return AccessPolicy(policy_schema=schema)


def _decided(sql, grant, schema, kind="none", engine="postgres", **policy):
    visible = {t: set(c) for t, c in grant.items()}
    if sql.split()[0].upper() in ("INSERT", "UPDATE", "DELETE"):
        return decide_write(sql, visible, GrantSet(frozenset(visible), writable=frozenset(visible)),
                            policy=_policy(schema, kind, **policy), dialect=engine, target=engine,
                            writes_enabled=True)
    return decide(sql, visible, dialect=engine, target=engine, policy=_policy(schema, kind, **policy))


# --- the one reading ---------------------------------------------------------------------------------------------

@pytest.mark.parametrize("engine,name,quoted,stored,read", [
    ("postgres", "Ssn", False, {"Ssn", "ssn"}, ("ssn",)),
    ("postgres", "Ssn", True, {"Ssn", "ssn"}, ("Ssn",)),
    ("postgres", "Ssn", False, {"Ssn"}, ()),
    ("postgres", "ID", False, {"id"}, ("id",)),
    ("postgresql", "Ssn", False, {"Ssn", "ssn"}, ("ssn",)),
    ("oracle", "ssn", False, {"Ssn", "SSN"}, ("SSN",)),
    ("oracle", "Ssn", True, {"Ssn", "SSN"}, ("Ssn",)),
    ("duckdb", "SSN", True, {"Ssn"}, ("Ssn",)),
    ("duckdb", "ssn", False, {"Ssn", "ssn"}, ("Ssn", "ssn")),  # two: the engine's choice, not told here
    ("sqlite", "SSN", False, {"ssn"}, ("ssn",)),
    ("mysql", "Ssn", False, {"Ssn", "ssn"}, ("Ssn",)),  # no rules held for it: as written, as before
])
def test_a_column_s_name_is_read_as_the_engine_reads_it(engine, name, quoted, stored, read):
    from mnemiq.sql.identifiers import columns_read

    assert sorted(columns_read(name, quoted=quoted, stored=stored, dialect=engine)) == sorted(read)


# --- PostgreSQL: a case twin in the same table ----------------------------------------------------------------------

TWIN = {"claim": {"id", "Ssn", "ssn", "note"}, **SINK}
SSN_GRANTED = {"claim": {"id", "Ssn", "note"}, **SINK}  # "Ssn" granted, its twin ssn left out
TWIN_GRANTED = {"claim": {"id", "ssn", "note"}, **SINK}  # ssn granted, "Ssn" left out

BARE = [
    "SELECT id, Ssn FROM claim",
    "SELECT id FROM claim WHERE Ssn = 'x'",
    "SELECT id FROM claim ORDER BY Ssn",
    "SELECT c.id, c.Ssn FROM claim c",
    "SELECT id FROM claim WHERE id IN (SELECT id FROM claim WHERE Ssn LIKE 'x%')",
    "WITH w AS (SELECT id, Ssn FROM claim) SELECT id, Ssn FROM w",
    "SELECT id, Ssn FROM claim UNION ALL SELECT id, Ssn FROM claim",
    "SELECT COUNT(*) FROM claim GROUP BY Ssn",
    "SELECT MAX(Ssn) FROM claim",
    "SELECT DISTINCT ON (Ssn) id FROM claim ORDER BY Ssn, id",
    "SELECT id FROM claim GROUP BY id HAVING MAX(Ssn) > ''",
    "SELECT d.Ssn FROM (SELECT * FROM claim) d",
    'SELECT id AS "Ssn" FROM claim ORDER BY Ssn',  # an output named "Ssn" is no output Ssn: the column ssn
    "INSERT INTO sink (id, x) SELECT id, Ssn FROM claim",
    "UPDATE claim SET note = 'u' WHERE Ssn = 'x'",
    "UPDATE claim SET note = 'u' WHERE id = 1 RETURNING id, Ssn",
    "UPDATE claim SET Ssn = 'w' WHERE id = 1",
    "UPDATE claim SET note = Ssn WHERE id = 1",
    "DELETE FROM claim WHERE Ssn = 'x'",
    "DELETE FROM claim WHERE id = 1 RETURNING Ssn",
]


@pytest.mark.parametrize("kind", ["none", "filter", "mask"])
@pytest.mark.parametrize("sql", BARE)
def test_a_bare_name_written_as_a_granted_column_is_refused_where_postgresql_reads_its_twin(sql, kind):
    verdict = _decided(sql, SSN_GRANTED, TWIN, kind)
    assert isinstance(verdict, Refusal), verdict.target_sql
    # Or refused before the name is read: a WITH under a policy on PostgreSQL, a masked column a write reads.
    assert verdict.code.value in (_OTHERWISE[kind](sql) | {"unknown_column"}), verdict


def _under_a_policy(sql):
    return {"policy_target_unsupported"} if sql.startswith("WITH") else set()


_OTHERWISE = {
    "none": lambda sql: set(),
    "filter": _under_a_policy,
    "mask": lambda sql: _under_a_policy(sql) | {"masked_column_in_predicate"}
    | ({"unauthorized_column"} if sql.split()[0] in ("INSERT", "UPDATE", "DELETE") else set()),
}


@pytest.mark.parametrize("kind", ["none", "filter"])
@pytest.mark.parametrize("sql", BARE)
def test_the_same_statement_quoted_as_stored_is_approved(sql, kind):
    quoted = sql.replace("Ssn", '"Ssn"').replace('""Ssn""', '"Ssn"')
    verdict = _decided(quoted, SSN_GRANTED, TWIN, kind)
    assert not isinstance(verdict, Refusal) or verdict.code.value in _OTHERWISE[kind](sql), (quoted, verdict)


@pytest.mark.parametrize("kind", ["none", "filter", "mask"])
@pytest.mark.parametrize("sql", [s for s in BARE if "AS \"Ssn\"" not in s])
def test_a_bare_name_is_approved_where_postgresql_reads_a_granted_column(sql, kind):
    """With ssn granted and "Ssn" left out, the bare word reads the granted ssn: approved, where a statement the mask
    allows is (a masked column in a condition is refused for that reason alone)."""
    verdict = _decided(sql, TWIN_GRANTED, TWIN, kind, masked=("claim", "ssn"))
    assert not isinstance(verdict, Refusal) or verdict.code.value in _OTHERWISE[kind](sql), verdict
    quoted = sql.replace("Ssn", '"Ssn"')
    refused = _decided(quoted, TWIN_GRANTED, TWIN, kind, masked=("claim", "ssn"))
    assert isinstance(refused, Refusal), quoted


# --- PostgreSQL: the repair, and words that say nothing of a column left out ------------------------------------------

@pytest.mark.parametrize("schema", [{"claim": {"id", "Ssn"}}, {"claim": {"id", "Ssn", "ssn"}}],
                         ids=["no twin", "a twin left out"])
def test_the_refusal_says_how_to_write_the_name_in_the_same_words_whether_or_not_the_twin_exists(schema):
    verdict = _decided("SELECT id, Ssn FROM claim", {"claim": {"id", "Ssn"}}, schema)
    assert isinstance(verdict, Refusal), verdict
    assert verdict.message == ("Ssn is read by PostgreSQL as 'ssn', and the column is listed as 'Ssn' on 'claim'. "
                               'Write it as listed: "Ssn".'), verdict.message


def test_a_bare_upper_case_name_of_a_lower_case_column_is_read_as_it():
    """PostgreSQL reads `ID` as id: the column the grant lists, approved; a column created as "ID" is not it."""
    assert not isinstance(_decided("SELECT ID FROM claim", {"claim": {"id"}}, {"claim": {"id"}}), Refusal)
    refused = _decided("SELECT ID FROM claim", {"claim": {"ID"}}, {"claim": {"ID"}})
    assert isinstance(refused, Refusal) and 'Write it as listed: "ID".' in refused.message, refused


def test_a_bare_output_name_still_reads_its_own_select_s_alias():
    assert not isinstance(_decided("SELECT id AS Ssn FROM claim ORDER BY Ssn", SSN_GRANTED, TWIN), Refusal)


def test_a_using_key_is_read_as_postgresql_reads_it_where_the_grant_alone_lists_the_tables():
    """With no schema beyond the grant, a key the grant lists is the only check a USING key gets: `USING (Ssn)` joins
    on ssn, a column neither table is granted, and may hide; `USING ("Ssn")` on the granted one."""
    grant = {"claim": {"id", "Ssn"}, "other": {"id", "Ssn"}}
    refused = decide("SELECT o.id FROM other o JOIN claim c USING (Ssn)", {t: set(c) for t, c in grant.items()},
                     dialect="postgres", target="postgres")
    assert isinstance(refused, Refusal) and refused.code.value == "unknown_column", refused
    approved = decide('SELECT o.id FROM other o JOIN claim c USING ("Ssn")', {t: set(c) for t, c in grant.items()},
                      dialect="postgres", target="postgres")
    assert not isinstance(approved, Refusal), approved


# --- PostgreSQL: the twin in another source of the FROM ----------------------------------------------------------------

OTHER = {"claim": {"id", "Ssn", "note"}, "other": {"id", "ssn"}, **SINK}
OTHER_HIDDEN = {"claim": {"id", "Ssn", "note"}, "other": {"id"}, **SINK}
JOINED = [
    "SELECT o.id, Ssn FROM other o JOIN claim c ON o.id = c.id",
    "SELECT o.id, Ssn FROM other o, claim c WHERE o.id = c.id",
    "SELECT id, Ssn FROM other JOIN claim USING (id)",
    "SELECT o.id FROM other o JOIN claim c ON o.id = c.id WHERE Ssn LIKE 'x%'",
    "SELECT o.id FROM other o JOIN claim c ON o.id = c.id ORDER BY Ssn",
    "SELECT o.id, (SELECT MAX(Ssn) FROM claim) AS m FROM other o",
    "SELECT o.id FROM other o WHERE EXISTS (SELECT 1 FROM claim WHERE Ssn = 'x')",
    "SELECT o.id, (SELECT MAX(Ssn) FROM claim c WHERE c.id = o.id) AS m FROM other o",
    "SELECT o.id FROM other o WHERE o.id IN (SELECT id FROM claim WHERE Ssn LIKE 'x%')",
    "SELECT o.id, (SELECT Ssn) AS m FROM other o JOIN claim c ON o.id = c.id",
    "INSERT INTO sink (id, x) SELECT o.id, Ssn FROM other o JOIN claim c ON o.id = c.id",
    "UPDATE claim SET note = 'u' FROM other o WHERE o.id = claim.id AND Ssn = 'x'",
    "DELETE FROM claim USING other o WHERE o.id = claim.id AND Ssn = 'x'",
]


@pytest.mark.parametrize("kind", ["none", "filter", "mask"])
@pytest.mark.parametrize("sql", JOINED)
def test_a_bare_name_another_source_holds_is_that_source_s_column(sql, kind):
    """The bare `Ssn` reads other's ssn, which the grant leaves out: refused, with no policy and through a row filter or
    a mask, where the filter or the mask once projected "Ssn" alone and the name fell through to other's ssn."""
    verdict = _decided(sql, OTHER_HIDDEN, OTHER, kind)
    assert isinstance(verdict, Refusal), verdict.target_sql


@pytest.mark.parametrize("sql", JOINED[:5])
def test_a_bare_name_another_source_holds_is_approved_where_that_column_is_granted(sql):
    assert not isinstance(_decided(sql, OTHER, OTHER), Refusal)


# --- the other engines -----------------------------------------------------------------------------------------------

def test_on_oracle_a_bare_name_reads_its_upper_case_fold():
    schema = {"CLAIM": {"ID", "Ssn", "SSN"}}
    refused = _decided("SELECT ID, Ssn FROM CLAIM", {"CLAIM": {"ID", "Ssn"}}, schema, engine="oracle",
                       filtered="CLAIM", masked=("CLAIM", "Ssn"))
    assert isinstance(refused, Refusal), refused
    for sql in ("SELECT ID, Ssn FROM CLAIM", "SELECT ID, ssn FROM CLAIM"):
        assert not isinstance(_decided(sql, {"CLAIM": {"ID", "SSN"}}, schema, engine="oracle"), Refusal), sql
    assert not isinstance(_decided('SELECT ID, "Ssn" FROM CLAIM', {"CLAIM": {"ID", "Ssn"}}, schema, engine="oracle"),
                          Refusal)


def test_on_oracle_a_name_whose_fold_is_not_measured_is_held_where_it_is_listed_as_kept():
    """Which column Oracle reads an unquoted letter it may fold another way as is not known, so it is never told absent
    from a table that lists it as the rules keep it, and never bound past that table to an enclosing query."""
    import sqlglot
    from sqlglot import exp

    from mnemiq.sql.scope import column_tables

    tree = sqlglot.parse_one("SELECT o.ID FROM ORDERS o WHERE EXISTS (SELECT 1 FROM ITEMS WHERE \u1f80 = 1)",
                             read="oracle")
    resolved = column_tables(tree, "oracle", {"ORDERS": {"ID", "\u1f80"}, "ITEMS": {"ID", "\u1f80"}})
    name = next(c for c in tree.find_all(exp.Column) if c.name == "\u1f80")
    assert resolved.get(id(name)) == "ITEMS", resolved


@pytest.mark.parametrize("engine", ["duckdb", "sqlite"])
@pytest.mark.parametrize("sql", ["SELECT id, Ssn FROM claim", "SELECT id, ssn FROM claim", 'SELECT id, "SSN" FROM claim'])
def test_on_an_engine_that_reads_every_spelling_alike_two_names_alike_are_the_engine_s_choice(engine, sql):
    # Either of the pair granted, so the refusal holds whichever of the two a set happens to list first.
    for grant in (SSN_GRANTED, TWIN_GRANTED):
        refused = _decided(sql, grant, TWIN, engine=engine)
        assert isinstance(refused, Refusal) and "cannot be told" in refused.message, (sorted(grant["claim"]), refused)
    # As DuckDB names an attached table's pair (`ssn_1`), the second is another name, and every spelling the first.
    as_duckdb = {"claim": {"id", "Ssn", "ssn_1", "note"}}
    assert not isinstance(_decided(sql, {"claim": {"id", "Ssn"}}, as_duckdb, engine=engine), Refusal)
    assert isinstance(_decided(sql, {"claim": {"id", "ssn_1"}}, as_duckdb, engine=engine), Refusal)


@pytest.mark.parametrize("engine", ["duckdb", "sqlite"])
def test_on_an_engine_that_reads_every_spelling_alike_a_name_two_sources_hold_is_ambiguous(engine):
    refused = _decided("SELECT o.id, Ssn FROM other o JOIN claim c ON o.id = c.id", OTHER_HIDDEN, OTHER, engine=engine)
    assert isinstance(refused, Refusal), refused


def test_an_engine_without_rules_here_reads_a_column_as_written():
    schema = {"claim": {"id", "Ssn"}}
    assert not isinstance(_decided("SELECT id, Ssn FROM claim", schema, schema, engine="mysql"), Refusal)
    assert isinstance(_decided("SELECT id, ssn FROM claim", schema, schema, engine="mysql"), Refusal)
    # MySQL parses a double-quoted name after a qualifier as a string; its text is the name as written, as before,
    # bound to the table and held to the grant by it.
    for sql in ('SELECT c."Ssn" FROM claim c', 'WITH w AS (SELECT * FROM claim) SELECT w."Ssn" FROM w'):
        assert not isinstance(_decided(sql, schema, schema, engine="mysql"), Refusal), sql
        assert isinstance(_decided(sql, {"claim": {"id"}}, schema, engine="mysql"), Refusal), sql


@pytest.mark.parametrize("kind", ["none", "mask"])
def test_an_engine_without_rules_here_reads_an_output_name_as_before(kind):
    # MySQL reads an output name in any case: a bare `Ssn` in ORDER BY beside `note AS `Ssn`` sorts by that output,
    # and was read as it before the engines with rules read an output name as they do. Its quoted spelling was not,
    # and is not: no reading changes on an engine this package has no rules for.
    schema = {"claim": {"id", "Ssn", "note", "Group"}}
    grant = {"claim": {"id", "note", "Group"}}
    policy = {"masked": ("claim", "Group")}
    approved = _decided("SELECT note AS `Ssn` FROM claim ORDER BY Ssn", grant, schema, kind, engine="mysql", **policy)
    assert not isinstance(approved, Refusal), approved
    refused = _decided("SELECT note AS `Ssn` FROM claim ORDER BY `Ssn`", grant, schema, kind, engine="mysql", **policy)
    assert isinstance(refused, Refusal), refused


# --- PostgreSQL: a column named like one of its own functions ----------------------------------------------------------

# The words PostgreSQL reads as its own function wherever they stand unquoted, a column of the name or not (measured on
# PostgreSQL 16: each returned the session's role, schema or catalog, or the clock, from a table holding such a column).
FUNCTION_WORDS = ("current_catalog", "current_date", "current_role", "current_schema", "current_time",
                  "current_timestamp", "current_user", "localtime", "localtimestamp", "session_user", "system_user",
                  "user")
KW = {"kw": {"id", *FUNCTION_WORDS}}


def _spellings(word):
    return [word, word.upper(), word[:1].upper() + word[1:]]


@pytest.mark.parametrize("word", FUNCTION_WORDS)
def test_a_bare_word_postgresql_reads_as_its_function_is_refused_where_a_table_has_the_column(word):
    for spelled in _spellings(word):
        for sql in (f"SELECT id, {spelled} FROM kw", f"SELECT id FROM kw WHERE {spelled} IS NOT NULL"):
            refused = _decided(sql, KW, KW)
            if word == "current_time" and not isinstance(refused, Refusal):
                # sqlglot reads it as the function and sends it as a call, `CURRENT_TIME()`: no bare word stands
                # there, so the rule has nothing to hold.
                assert "CURRENT_TIME()" in refused.target_sql, refused.target_sql
                continue
            assert isinstance(refused, Refusal) and refused.code.value == "ambiguous_niladic_name", (sql, refused)
            assert f'kw.{word} or "{word}" for the column' in refused.message, refused.message
    # Quoted, it is the column. With no such column in the FROM nothing here fires: the word is the function where
    # the parse reads one, and where it reads a column (user, current_role, system_user) no table's, as before.
    assert not isinstance(_decided(f'SELECT id, "{word}" FROM kw', KW, KW), Refusal)
    plain = _decided(f"SELECT id, {word.upper()} FROM claim", SSN_GRANTED, TWIN)
    assert not isinstance(plain, Refusal) or (word in ("user", "current_role", "system_user")
                                              and plain.code.value == "unknown_column"), plain


@pytest.mark.parametrize("word", ["user", "current_date"])
def test_the_refusal_of_such_a_word_spells_the_column_only_as_the_grant_lists_it(word):
    """The repair names a spelling of the column the grant lists, the same one every time, and none where it lists
    none: with columns `user` and `USER` and `USER` alone granted it is `"USER"`, never the hidden `user`."""
    both = {"kw": {"id", word, word.upper()}}
    upper = _decided(f"SELECT id, {word} FROM kw", {"kw": {"id", word.upper()}}, both)
    assert isinstance(upper, Refusal) and upper.code.value == "ambiguous_niladic_name", upper
    assert f'Write kw."{word.upper()}" or "{word.upper()}" for the column' in upper.message, upper.message
    assert f'"{word}"' not in upper.message and f"kw.{word} " not in upper.message, upper.message
    assert not isinstance(_decided(f'SELECT id, "{word.upper()}" FROM kw', {"kw": {"id", word.upper()}}, both), Refusal)
    # Both granted: the word's own spelling, whatever order a set holds them in.
    each = _decided(f"SELECT id, {word} FROM kw", both, both)
    assert f'Write kw.{word} or "{word}" for the column' in each.message, each.message
    hidden = _decided(f"SELECT id, {word} FROM kw", {"kw": {"id"}}, {"kw": {"id", word}})
    assert isinstance(hidden, Refusal) and hidden.code.value == "ambiguous_niladic_name", hidden
    assert "for the column" not in hidden.message and f'"{word}"' not in hidden.message, hidden.message
    assert hidden.message.endswith("never the column." if word == "user" else "such as now()."), hidden.message
    # A write is refused in the same words.
    written = _decided(f"UPDATE kw SET id = 2 WHERE {word} IS NOT NULL", {"kw": {"id", word.upper()}}, both)
    assert isinstance(written, Refusal) and f'Write kw."{word.upper()}" or "{word.upper()}"' in written.message, written


# A word each engine refuses bare where a granted table read has a column of its name.
WORDS_BY_ENGINE = [("postgres", w) for w in ("user", "current_user", "current_role", "system_user", "current_schema",
                                             "session_user", "current_date")] + [
    ("duckdb", "current_date"), ("duckdb", "session_user"), ("duckdb", "current_catalog"), ("sqlite", "current_date"),
    ("sqlite", "true"), ("oracle", "current_date"), ("oracle", "localtimestamp"), ("oracle", "true"),
    ("mysql", "current_date"), ("mysql", "localtimestamp")]


@pytest.mark.parametrize("engine,word", WORDS_BY_ENGINE)
def test_a_table_the_grant_leaves_out_is_refused_as_a_table_that_does_not_exist(engine, word):
    """The rule for such a word asks only about tables the grant holds: a statement naming one it leaves out is refused
    by the table check, in the words a table that does not exist gets, never saying that the table exists and has a
    column of the word's name; a granted one keeps the word's refusal."""
    up = engine == "oracle"
    claim, payroll, ident, column = ("CLAIM", "PAYROLL", "ID", word.upper()) if up else ("claim", "payroll", "id", word)
    schema = {claim: {ident}, payroll: {ident, column}}
    grant = {claim: {ident}}

    def refused(sql, known):
        verdict = _decided(sql, grant, known, engine=engine)
        assert isinstance(verdict, Refusal), (sql, verdict)
        return verdict.code, verdict.message, verdict.subject

    for sql in (f"SELECT {ident}, {word} FROM {payroll}",
                f"SELECT c.{ident} FROM {claim} c JOIN {payroll} p ON c.{ident} = p.{ident} WHERE {word} IS NOT NULL",
                f"UPDATE {claim} SET {ident} = 1 WHERE EXISTS (SELECT 1 FROM {payroll} WHERE {word} IS NOT NULL)"):
        hidden = refused(sql, schema)
        assert hidden == refused(sql, {claim: {ident}}), sql  # the table not in the schema at all
        nosuch = refused(sql.replace(payroll, "NOSUCH" if up else "nosuch"), schema)
        assert hidden == tuple(x.replace("NOSUCH" if up else "nosuch", payroll) if isinstance(x, str) else x
                               for x in nosuch), (hidden, nosuch)
        assert hidden[0].value == "unauthorized_table" and word not in hidden[1].lower(), hidden
    granted = _decided(f"SELECT {ident}, {word} FROM {payroll}", schema, schema, engine=engine)
    assert isinstance(granted, Refusal) and granted.code.value == "ambiguous_niladic_name", granted


def test_a_federated_table_the_grant_holds_is_asked_about_as_the_table_check_reads_its_name():
    """A federated deployment keys a table `catalog.table` and says how the key splits (`registry`): the rule for such
    a word reads a granted table's name as the table check does, so a granted `ops.kw` is asked about, and its column
    named like a function is never read through the function's node; one the grant leaves out gets the table check's
    refusal."""
    registry, known = {"ops": "main"}, {"ops.kw": {"id", "current_date"}, "ops.claim": {"id"}}
    for sql in ("SELECT current_date FROM ops.kw", "SELECT id FROM ops.kw WHERE current_date IS NOT NULL"):
        granted = decide(sql, {t: set(c) for t, c in known.items()}, dialect="duckdb", target="duckdb",
                         registry=registry, policy=AccessPolicy(policy_schema=known))
        assert isinstance(granted, Refusal) and granted.code.value == "ambiguous_niladic_name", (sql, granted)
        left_out = decide(sql, {"ops.claim": {"id"}}, dialect="duckdb", target="duckdb", registry=registry,
                          policy=AccessPolicy(policy_schema=known))
        assert isinstance(left_out, Refusal) and left_out.code.value == "unauthorized_table", (sql, left_out)
    written = decide_write("UPDATE ops.claim SET id = 1 WHERE EXISTS (SELECT 1 FROM ops.kw WHERE current_date IS NOT "
                           "NULL)", {t: set(c) for t, c in known.items()},
                           GrantSet(frozenset(known), writable=frozenset({"ops.claim"})), dialect="duckdb",
                           target="duckdb", writes_enabled=True, registry=registry,
                           policy=AccessPolicy(policy_schema=known))
    assert isinstance(written, Refusal) and written.code.value == "ambiguous_niladic_name", written


def test_on_oracle_the_repair_of_a_word_read_as_a_literal_spells_the_column_as_the_grant_lists_it():
    """Oracle reads a bare `true` as a column TRUE where a table read has one; with columns "true" and TRUE and TRUE
    alone granted, the repair writes TRUE, never the hidden "true"."""
    schema = {"KW": {"ID", "TRUE", "true"}}
    refused = _decided("SELECT ID FROM KW WHERE true = 'x'", {"KW": {"ID", "TRUE"}}, schema, engine="oracle")
    assert isinstance(refused, Refusal) and refused.code.value == "ambiguous_niladic_name", refused
    assert 'Write KW."TRUE" for the column' in refused.message and '"true"' not in refused.message, refused.message


@pytest.mark.parametrize("filt", ["user = 'x'", "owner = user", "id > 0 AND current_user = 'x'"])
def test_a_row_filter_naming_such_a_word_bare_is_logged_as_the_function_postgresql_reads(filt, caplog):
    """A row filter runs as written, and PostgreSQL reads a bare `user` in it as the session's user, never the column
    the policy most likely meant: the policy is refused, and the operator's log says the engine reads the function
    and how to name the column, never that the engine reads the column."""
    import logging

    schema = {"kw": {"id", "owner", "user", "current_user"}}
    policy = AccessPolicy(row_filters={"kw": filt}, policy_schema={t: set(c) for t, c in schema.items()})
    with caplog.at_level(logging.WARNING, logger="mnemiq.sql.rls"):
        refused = decide("SELECT id FROM kw", {t: set(c) for t, c in schema.items()}, dialect="postgres",
                         target="postgres", policy=policy)
    assert isinstance(refused, Refusal) and refused.code.value == "invalid_row_filter", refused
    logged = " ".join(r.getMessage() for r in caplog.records if r.name == "mnemiq.sql.rls")
    word = "current_user" if "current_user" in filt else "user"
    assert "PostgreSQL reads as its own function" in logged and f'quote it in the policy as it is stored ("{word}"' \
        in logged, logged
    assert "reads as a column" not in logged and "write the function as a call" not in logged, logged


@pytest.fixture
def keyword_server():
    import psycopg

    con = psycopg.connect(server_dsn(), autocommit=True)
    con.execute("DROP TABLE IF EXISTS pg_temp.kw")
    con.execute(f"CREATE TEMPORARY TABLE kw (id INT, {', '.join(f'{chr(34)}{w}{chr(34)} VARCHAR' for w in FUNCTION_WORDS)})")
    con.execute(f"INSERT INTO kw VALUES (1, {', '.join(repr('col-' + w) for w in FUNCTION_WORDS)})")
    yield con
    con.close()


@pytest.mark.parametrize("word", FUNCTION_WORDS)
def test_on_postgresql_the_bare_word_reads_the_function_and_the_quoted_one_the_column(keyword_server, word):
    """Why the bare word is refused: PostgreSQL never reads it as the column, in any case of letter; the approved
    spelling, quoted, returns the column."""
    for spelled in _spellings(word):
        assert keyword_server.execute(f"SELECT {spelled} FROM kw").fetchall() != [(f"col-{word}",)], spelled
    approved = _decided(f'SELECT id, "{word}" FROM kw', KW, KW)
    assert not isinstance(approved, Refusal), approved
    assert keyword_server.execute(approved.target_sql).fetchall() == [(1, f"col-{word}")], approved.target_sql


# --- PostgreSQL: a bare name beside an output of the same spelling quoted ---------------------------------------------

ALIASED = ['SELECT note AS "Ssn" FROM claim ORDER BY Ssn', 'SELECT DISTINCT ON (Ssn) note AS "Ssn" FROM claim ORDER BY Ssn']


@pytest.mark.parametrize("sql", ALIASED)
def test_a_bare_name_beside_a_quoted_output_of_its_spelling_reads_the_column(sql):
    """`ORDER BY Ssn` beside `note AS "Ssn"` is no read of that output on PostgreSQL (it is ssn): it reads the column
    ssn, approved where ssn is granted; where it is not, the refusal names what is read and advises no spelling that
    would read the output instead."""
    assert not isinstance(_decided(sql, TWIN_GRANTED, TWIN), Refusal), sql
    refused = _decided(sql, SSN_GRANTED, TWIN)
    assert isinstance(refused, Refusal), refused
    assert "read by PostgreSQL as 'ssn'" in refused.message and "Write it as listed" not in refused.message, refused
    refused = _decided(sql, SSN_GRANTED, SSN_GRANTED)
    assert isinstance(refused, Refusal) and "a column 'ssn'" in refused.message, refused


@pytest.mark.parametrize("engine,table,ssn", [("postgres", "claim", "ssn"), ("oracle", "CLAIM", "SSN")])
@pytest.mark.parametrize("hidden", ["none", "Ssn", "ssn"])
def test_a_set_operation_s_order_by_name_no_output_has_is_refused_naming_the_outputs(engine, table, ssn, hidden):
    """A set operation's ORDER BY reads its outputs alone, by the names its first SELECT gives them: a bare `Ssn`
    beside an output `"Ssn"` is the output ssn on PostgreSQL (SSN on Oracle), which there is none of. The refusal
    says so, in the same words whichever of the table's columns the grant leaves out, and never says the table lacks
    a column it has, nor advises a spelling, since a quoted "Ssn" there names the output and no column."""
    schema = {table: {"id" if engine == "postgres" else "ID", "Ssn", ssn}}
    grant = {table: schema[table] - {"Ssn" if hidden == "Ssn" else ssn if hidden == "ssn" else ""}}
    for sql in (f'SELECT id AS "Ssn" FROM {table} UNION SELECT id FROM {table} ORDER BY Ssn',
                f'SELECT id AS x FROM {table} UNION ALL SELECT id FROM {table} ORDER BY Ssn'):
        refused = _decided(sql, grant, schema, engine=engine)
        assert isinstance(refused, Refusal), (sql, refused)
        engine_name = "PostgreSQL" if engine == "postgres" else "Oracle"
        assert refused.message.startswith(f"Ssn is read by {engine_name} as {ssn!r}, and no output of this set "
                                          f"operation is named {ssn!r}."), refused.message
        assert "table" not in refused.message and "Write it" not in refused.message, refused.message


@pytest.mark.parametrize("engine", ["duckdb", "sqlite"])
def test_on_an_engine_that_reads_every_spelling_alike_the_words_never_say_the_name_is_read_as_another(engine):
    """DuckDB and SQLite read a bare SECRET as the column listed as SECRET, so a refusal of it never says the engine
    reads it as another name."""
    schema = {"claim": {"id", "SECRET"}}
    refused = _decided("SELECT d.id FROM (SELECT id FROM claim) d WHERE SECRET = 1", schema, schema, engine=engine)
    assert isinstance(refused, Refusal) and "read here as" not in refused.message, refused


# --- PostgreSQL and DuckDB: a column whose name the engine reserves, under a policy -----------------------------------

RESERVED_SCHEMA = {"rw": {"id", "select", "order", "Group", "user"}}
RESERVED_READ = 'SELECT id, "select", "order", "Group", "user" FROM rw ORDER BY id'


@pytest.mark.parametrize("engine", ["postgres"])  # sqlglot already printed DuckDB's reserved words quoted
@pytest.mark.parametrize("kind", ["filter", "mask"])
def test_the_rewrite_names_a_reserved_column_quoted(engine, kind):
    from mnemiq.sql.identifiers import column_as_stored

    assert column_as_stored("select", engine).args.get("quoted"), engine
    verdict = _decided(RESERVED_READ, RESERVED_SCHEMA, RESERVED_SCHEMA, kind, engine=engine, filtered="rw",
                       masked=("rw", "Group"))
    assert not isinstance(verdict, Refusal), verdict
    for name in ("select", "order"):
        assert f'mnemiq_source."{name}"' in verdict.target_sql or kind == "mask" and name == "Group", verdict.target_sql


RESERVED_ROWS = [(1, "s1", "o1", "g1", "u1"), (2, "s2", "o2", "g2", "u2")]
RESERVED_DDL = 'CREATE TABLE rw (id INT, "select" VARCHAR, "order" VARCHAR, "Group" VARCHAR, "user" VARCHAR)'


def _reserved_answers(run, engine):
    """The rows the read returns with no policy, under a row filter admitting every row and under a mask of "Group"
    (its value NULL), as decided and sent for `engine`, each run by `run`."""
    out = {}
    for kind in ("none", "filter", "mask"):
        verdict = _decided(RESERVED_READ, RESERVED_SCHEMA, RESERVED_SCHEMA, kind, engine=engine, filtered="rw",
                           masked=("rw", "Group"))
        assert not isinstance(verdict, Refusal), (kind, verdict)
        out[kind] = run(verdict.target_sql)
    return out


def test_on_postgresql_a_filtered_or_masked_read_of_reserved_columns_answers_as_the_unpoliced_one():
    import psycopg

    con = psycopg.connect(server_dsn(), autocommit=True)
    try:
        con.execute("DROP TABLE IF EXISTS pg_temp.rw")
        con.execute(RESERVED_DDL.replace("CREATE TABLE", "CREATE TEMPORARY TABLE"))
        with con.cursor() as cursor:
            cursor.executemany("INSERT INTO rw VALUES (%s, %s, %s, %s, %s)", RESERVED_ROWS)
        got = _reserved_answers(lambda sql: con.execute(sql).fetchall(), "postgres")
    finally:
        con.close()
    assert got["none"] == RESERVED_ROWS and got["filter"] == RESERVED_ROWS, got
    assert got["mask"] == [(i, s, o, None, u) for i, s, o, _, u in RESERVED_ROWS], got


def test_on_duckdb_a_filtered_or_masked_read_of_reserved_columns_answers_as_the_unpoliced_one():
    con = duckdb.connect()
    con.execute(RESERVED_DDL)
    con.executemany("INSERT INTO rw VALUES (?, ?, ?, ?, ?)", RESERVED_ROWS)
    got = _reserved_answers(lambda sql: con.execute(sql).fetchall(), "duckdb")
    assert got["none"] == RESERVED_ROWS and got["filter"] == RESERVED_ROWS, got
    assert got["mask"] == [(i, s, o, None, u) for i, s, o, _, u in RESERVED_ROWS], got


# --- run on PostgreSQL, directly and through DuckDB ------------------------------------------------------------------

LIVE_TWIN = ['CREATE TABLE claim (id INT PRIMARY KEY, "Ssn" VARCHAR, ssn VARCHAR, note VARCHAR)',
             "INSERT INTO claim VALUES (1, 'Ssn-1', 'twin-3', 'n1'), (2, 'Ssn-2', 'twin-2', 'n2'), "
             "(3, 'Ssn-3', 'twin-1', 'n3')"]
LIVE_OTHER = ['CREATE TABLE claim (id INT PRIMARY KEY, "Ssn" VARCHAR, note VARCHAR)',
              "INSERT INTO claim VALUES (1, 'Ssn-1', 'n1'), (2, 'Ssn-2', 'n2')",
              "CREATE TABLE other (id INT PRIMARY KEY, ssn VARCHAR)",
              "INSERT INTO other VALUES (1, 'OTHER-1'), (2, 'OTHER-2')"]
LIVE_SINK = ["CREATE TABLE sink (id INT, x VARCHAR)", "INSERT INTO sink VALUES (100, 'pre')"]
LIVE = {
    # name: (DDL, the grant, the schema, the statements)
    '"Ssn" granted, ssn left out': (LIVE_TWIN, SSN_GRANTED, TWIN, [
        *(s + " ORDER BY 1" if "ORDER BY" not in s and s.startswith(("SELECT", "WITH")) else s for s in BARE),
        'SELECT id, "Ssn" FROM claim ORDER BY id', "SELECT id FROM claim WHERE \"Ssn\" = 'Ssn-2'",
        "SELECT id FROM claim WHERE Ssn = 'twin-2'", "SELECT id FROM claim ORDER BY Ssn DESC",
        'INSERT INTO sink (id, x) SELECT id, "Ssn" FROM claim']),
    'ssn granted, "Ssn" left out': (LIVE_TWIN, TWIN_GRANTED, TWIN, [
        "SELECT id, Ssn FROM claim ORDER BY id", "SELECT id FROM claim WHERE Ssn = 'twin-2' ORDER BY id",
        "SELECT id FROM claim ORDER BY Ssn DESC", 'SELECT id, "Ssn" FROM claim ORDER BY id',
        "INSERT INTO sink (id, x) SELECT id, Ssn FROM claim", "UPDATE claim SET note = Ssn WHERE id = 1",
        "DELETE FROM claim WHERE Ssn = 'twin-2' RETURNING id", *ALIASED]),
    "other's ssn left out": (LIVE_OTHER, OTHER_HIDDEN, OTHER, [
        *(s + " ORDER BY 1" if s.startswith("SELECT") else s for s in JOINED),
        'SELECT o.id, "Ssn" FROM other o JOIN claim c ON o.id = c.id ORDER BY 1']),
    "other's ssn granted": (LIVE_OTHER, OTHER, OTHER, [
        *(s + " ORDER BY 1" if s.startswith("SELECT") else s for s in JOINED[:5])]),
}
CELLS = [(name, kind) for name in LIVE for kind in ("none", "filter", "mask")]


class _Schemas:
    """The case's tables, in a schema of their own with every column and in another with the granted ones alone, on
    the PostgreSQL server, read directly (`search_path`) or through DuckDB's attachment (`USE`)."""

    def __init__(self, ddl, grant, schema):
        import psycopg

        self.dsn = server_dsn()
        self.con = psycopg.connect(self.dsn, autocommit=True)
        run = uuid.uuid4().hex[:10]
        self.full, self.granted = f"bare_{run}_full", f"bare_{run}_granted"
        for name in (self.full, self.granted):
            self.con.execute(f"CREATE SCHEMA {name}")
            self.con.execute(f"SET search_path TO {name}")
            for statement in [*ddl, *LIVE_SINK]:
                self.con.execute(statement)
        self.con.execute(f"SET search_path TO {self.granted}")
        for table, columns in schema.items():
            for column in sorted(set(columns) - set(grant[table])):
                self.con.execute(f'ALTER TABLE {table} DROP COLUMN "{column}"')
        self.grant = grant
        self.duck = None

    def on_postgresql(self, where, sql):
        self.con.execute(f"SET search_path TO {where}")
        self.con.execute("BEGIN")
        try:
            cursor = self.con.execute(sql)
            rows = cursor.fetchall() if cursor.description else None
            return rows, self._left(lambda q: self.con.execute(q).fetchall())
        except Exception as exc:  # noqa: BLE001 -- compared like the rows
            return type(exc).__name__
        finally:
            self.con.execute("ROLLBACK")

    def on_duckdb(self, where, sql):
        if self.duck is None:
            from mnemiq.duckdb_extensions import load_extension

            self.duck = duckdb.connect()
            load_extension(self.duck, "postgres", local_only=False)
            self.duck.execute("ATTACH '{}' AS source (TYPE postgres)".format(self.dsn.replace("'", "''")))
        self.duck.execute(f"USE source.{where}")
        self.duck.begin()
        try:
            rows = self.duck.execute(sql).fetchall()
            return rows, self._left(lambda q: self.duck.execute(q).fetchall())
        except duckdb.Error as exc:
            return type(exc).__name__
        finally:
            self.duck.rollback()

    def _left(self, read):
        """Each table's granted columns after the statement."""
        return [read(f'SELECT {", ".join(chr(34) + c + chr(34) for c in sorted(cols))} FROM {table} ORDER BY 1')
                for table, cols in sorted(self.grant.items())]

    def close(self):
        if self.duck is not None:
            self.duck.close()
        for name in (self.full, self.granted):
            self.con.execute(f"DROP SCHEMA IF EXISTS {name} CASCADE")
        self.con.close()


@pytest.fixture(scope="module", params=list(LIVE))
def schemas(request):
    ddl, grant, schema, _ = LIVE[request.param]
    made = _Schemas(ddl, grant, schema)
    yield request.param, made
    made.close()


@pytest.mark.parametrize("kind", ["none", "filter", "mask"])
def test_each_statement_approved_on_postgresql_reads_the_granted_columns_alone(schemas, kind):
    """Approved, a statement answers on the tables with every column as on those holding the granted columns alone,
    and (but under a mask, which reads NULL) as the statement asked answers there with no policy."""
    name, made = schemas
    _, grant, schema, statements = LIVE[name]
    approved, differing = 0, []
    for sql in statements:
        verdict = _decided(sql, grant, schema, kind)
        if isinstance(verdict, Refusal):
            continue
        approved += 1
        full = made.on_postgresql(made.full, verdict.target_sql)
        alone = made.on_postgresql(made.granted, verdict.target_sql)
        asked = made.on_postgresql(made.granted, sql)
        if full != alone or (kind != "mask" and full != asked):
            differing.append((sql, verdict.target_sql, full, alone, asked))
    assert approved, "no statement approved: the case says nothing"
    assert not differing, differing


@pytest.mark.parametrize("case", ['"Ssn" granted, ssn left out', 'ssn granted, "Ssn" left out'])
def test_through_duckdb_each_spelling_reads_the_column_duckdb_names_it(case):
    """DuckDB names an attached table's later column of a name its first has in another case `ssn_1`; the decider,
    given the names as DuckDB reads them, approves each spelling of the first only where the grant holds the first,
    and the statement answers through DuckDB as over the granted columns alone."""
    ddl, _, _, _ = LIVE[case]
    as_duckdb = {"claim": {"id", "Ssn", "ssn_1", "note"}, **SINK}
    first = "Ssn" if case.startswith('"Ssn"') else "ssn_1"
    grant = {"claim": {"id", first, "note"}, **SINK}
    made = _Schemas(ddl, {"claim": {"id", "Ssn", "ssn", "note"}, **SINK}, {"claim": {"id", "Ssn", "ssn", "note"}})
    try:
        made.grant = {"claim": {"id", first, "note"}}
        for sql in ("SELECT id, Ssn FROM claim ORDER BY id", "SELECT id, ssn FROM claim ORDER BY id",
                    'SELECT id, "SSN" FROM claim ORDER BY id', "SELECT id, ssn_1 FROM claim ORDER BY id"):
            verdict = _decided(sql, grant, as_duckdb, engine="duckdb")
            reads_first = "ssn_1" not in sql
            assert isinstance(verdict, Refusal) is (reads_first != (first == "Ssn")), (sql, verdict)
            if not isinstance(verdict, Refusal):
                rows, _ = made.on_duckdb(made.full, verdict.target_sql)
                wanted = "Ssn" if first == "Ssn" else "twin"
                assert rows and all(str(row[1]).startswith(wanted) for row in rows), rows
    finally:
        made.close()


def test_the_ci_job_with_a_postgresql_server_runs_this_module():
    workflow = Path(__file__).resolve().parents[1] / ".github" / "workflows" / "postgres-keys.yml"
    runs = [line.split() for line in workflow.read_text().splitlines() if line.lstrip().startswith("- run:")]
    assert any(f"tests/{Path(__file__).name}" in run for run in runs), runs
