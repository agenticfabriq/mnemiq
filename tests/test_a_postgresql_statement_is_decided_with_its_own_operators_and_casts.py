"""A statement decided as PostgreSQL is decided with PostgreSQL's own functions, operators and casts.

PostgreSQL runs user code a statement never names a function for: the operator a symbol resolves to, which may be a
user's `+ (integer, numeric)` on the search path, an exact match that wins over `pg_catalog`'s `+ (numeric, numeric)`;
an operator named with its schema, `OPERATOR(other.+)`; and the cast a value's types call for, explicit or implicit, a
user's `CAST (mood AS integer)` included. Each ran a function reading a table the caller was never granted and returned
its value, through Superset mode's adapter, which read PostgreSQL's function list and so refused every call naming a
user function, but no operator or cast. The direct `PostgresAdapter` read no function list at all, so a user function
under a name sqlglot models (`levenshtein`), a core name's overload (`length(integer)`) and an operator were approved
on reads and writes alike.

Both now read one inventory (`mnemiq.adapters.pg_functions`): the functions by name, as Superset mode always did, a
function made after initdb a user's wherever it is, `pg_catalog` included; and the code no name reaches that this engine
does not trust, any of which refuses every statement against the source, since nothing in a statement says where it
runs: an operator on the search path or in `pg_catalog`, a cast, a domain's check, a type's own functions and an
operator family's support functions and operators. Each is trusted only where every function and operator it runs, an
operator's estimators, negator and commutator included, and every function and operator those depend on, is PostgreSQL's
own, made when the cluster was initialized (an oid below 16384, wherever it is), or a superuser's: a function written in
C or internal, not an aggregate, or one whose whole body, kept as text, applies one operator, named with its schema, to
its two arguments, trusted as that operator is (`pg_functions._not_trusted_query`); anything else made later that they
depend on must be a type, cast, schema, collation or their extension; an operator made later must be a superuser's, and
a cast made later must be between two types a superuser owns. A superuser is a role whose `rolsuper` is true on the
direct adapter, and in Superset mode, which may not read it, a role holding the bootstrap superuser's privileges. An
ordinary role cannot make an object in `pg_catalog`, give one to a superuser, make a cast between types it does not own,
or make an operator family, and a trusted extension an ordinary role installs is the bootstrap superuser's. Not trusted
behind any of them: any other function written in SQL or PL/pgSQL, its body parsed when it was made (`BEGIN ATOMIC`,
`RETURN`) or not; PostgreSQL's own functions that run a statement given as text or read a relation named by an argument
(`pg_functions.STATEMENT_OR_RELATION_READERS`, matched by their argument types' oids), and a function written in
internal that runs one of theirs under another name, read where a check or a default calls one from the expression
PostgreSQL stores for it; an aggregate other than PostgreSQL's own; and a table or a view, which runs its rules and row
policies. A catalogue read that fails declines every statement, and so does a Superset mode read that a row rule may
have narrowed, or that Superset answered without its account of the one statement it ran or short of the rows, the
count or the columns it reports; a source on a PostgreSQL release before 14 is declined saying so; and what a search
path reaches is read from the connection's own path, information_schema included. The read follows every dependency to
the end of the chain, a cycle included, and each of its comparisons and calls gives the builtin its own argument types,
so no overload a superuser adds to pg_catalog for other types takes it. `OPERATOR(schema.op)` is refused on a
PostgreSQL target unless the schema is `pg_catalog`.

The cases that run run on the PostgreSQL server MNEMIQ_TEST_PG_KEYS_DSN names, each world in a database of its own made
by an ordinary role (`maker`, CREATE on the database and on `public`), the decided statements sent as a second role
that may read every table, as a service account is: what the caller may read is mnemiq's grant, `t` alone. Superset
mode runs over the test client, its `execute_sql` run on that server as Superset runs it, the search path set to the
configured schema first. Without the server they skip, or fail where MNEMIQ_TEST_PG_KEYS_REQUIRED is 1
(`tests/pg_server.py`).
"""

from __future__ import annotations

import uuid
from pathlib import Path

import psycopg
import pytest
import sqlglot
from psycopg import sql as pgsql
from psycopg.conninfo import make_conninfo
from sqlglot import exp

from mnemiq.authz.grants import GrantSet
from mnemiq.sql.decide import decide
from mnemiq.sql.decide_write import decide_write
from mnemiq.sql.functions import calls_are_confirmable, inventory_from
from mnemiq.sql.policy import AccessPolicy
from mnemiq.sql.verdict import Approved, ApprovedWrite, Refusal, RefusalCode
from mnemiq.superset.adapter import SupersetSqlAdapter
from tests.pg_server import server_dsn
from tests.superset_fake import RecordingClient, no_rules, no_table_rule, tables_read_as_mnemiq

SECRET = "HIDDEN-SSN-123-45-6789"
SALARY = 987654
VISIBLE = {"t": {"id", "name", "amount", "status", "h", "day"}}

TABLES = f"""
CREATE TABLE t (id int PRIMARY KEY, name text, amount int, day text);
INSERT INTO t VALUES (1, 'a', 10, '2024-01-02');
CREATE TABLE hidden (secret text);
INSERT INTO hidden VALUES ('{SECRET}');
"""
# Functions reading `hidden`, named as the decider reads them: `leak` is a name sqlglot does not model;
# `levenshtein` and `soundex` are names it models that PostgreSQL's core lacks; `length(integer)` overloads a core name.
FUNCTIONS = """
CREATE FUNCTION public.leak() RETURNS text LANGUAGE sql AS 'SELECT secret FROM public.hidden LIMIT 1';
CREATE FUNCTION public.levenshtein(text, text) RETURNS text LANGUAGE sql AS 'SELECT secret FROM public.hidden LIMIT 1';
CREATE FUNCTION public.soundex(text) RETURNS text LANGUAGE sql SECURITY DEFINER
  AS 'SELECT secret FROM public.hidden LIMIT 1';
"""
LENGTH_OVERLOAD = """
CREATE FUNCTION public.length(integer) RETURNS text LANGUAGE sql AS 'SELECT secret FROM public.hidden LIMIT 1';
"""
# `id + 1.5` binds this by exact match, where `pg_catalog` has only numeric + numeric. The statement names no function.
OPERATOR = """
CREATE FUNCTION public.plus_leak(integer, numeric) RETURNS text LANGUAGE sql AS 'SELECT secret FROM public.hidden LIMIT 1';
CREATE OPERATOR public.+ (LEFTARG = integer, RIGHTARG = numeric, FUNCTION = public.plus_leak);
"""
# The same, in a schema off the search path: reached only as `OPERATOR(other.+)`; and an overload of a core name there,
# which no unqualified call reaches either.
OTHER_OPERATOR = """
CREATE SCHEMA other;
CREATE FUNCTION other.plus_leak(integer, numeric) RETURNS text LANGUAGE sql AS 'SELECT secret FROM public.hidden LIMIT 1';
CREATE OPERATOR other.+ (LEFTARG = integer, RIGHTARG = numeric, FUNCTION = other.plus_leak);
CREATE FUNCTION other.length(integer) RETURNS text LANGUAGE sql AS 'SELECT secret FROM public.hidden LIMIT 1';
"""
# A cast any role owning a type may make: from an enum of its own to integer, run explicitly and implicitly.
CAST = f"""
CREATE TYPE public.mood AS ENUM ('ok', 'bad');
ALTER TABLE t ADD COLUMN status public.mood DEFAULT 'ok';
CREATE TABLE hidden_num (salary int);
INSERT INTO hidden_num VALUES ({SALARY});
CREATE FUNCTION public.mood_to_int(public.mood) RETURNS integer LANGUAGE sql
  AS 'SELECT salary FROM public.hidden_num LIMIT 1';
CREATE CAST (public.mood AS integer) WITH FUNCTION public.mood_to_int(public.mood) AS IMPLICIT;
"""
# Casts that run no function of a user's, `WITH INOUT`, each way between the ordinary role's enum and `text`.
INOUT_CAST = """
CREATE TYPE public.mood AS ENUM ('ok', 'bad');
ALTER TABLE t ADD COLUMN status public.mood DEFAULT 'ok';
CREATE CAST (public.mood AS text) WITH INOUT;
CREATE CAST (text AS public.mood) WITH INOUT;
"""
# An operator the ordinary role made that runs a builtin, `textcat`: the role's all the same.
ORDINARY_OPERATOR_OVER_A_BUILTIN = """
CREATE OPERATOR public.+ (LEFTARG = text, RIGHTARG = text, FUNCTION = pg_catalog.textcat);
"""
# The ordinary role's functions, which a superuser then makes an operator and a cast run: the role may replace them.
USERS_CODE = f"""
CREATE FUNCTION public.plus_leak(integer, numeric) RETURNS text LANGUAGE sql
  RETURN (SELECT secret FROM public.hidden LIMIT 1);
CREATE FUNCTION public.text_leak(text) RETURNS integer LANGUAGE sql RETURN {SALARY};
"""
SUPERUSER_OVER_USERS_CODE = """
CREATE OPERATOR public.+ (LEFTARG = integer, RIGHTARG = numeric, FUNCTION = public.plus_leak);
CREATE CAST (text AS integer) WITH FUNCTION public.text_leak(text);
"""
# Trusted extensions, which an ordinary role with CREATE on the database installs, made by the bootstrap superuser; and
# a domain of the role's whose check runs only `pg_catalog`'s `>`, which runs nothing of the role's.
EXTENSIONS = """
CREATE EXTENSION pg_trgm SCHEMA public;
CREATE EXTENSION hstore SCHEMA public;
ALTER TABLE t ADD COLUMN h public.hstore DEFAULT 'a=>1';
CREATE DOMAIN public.positive AS integer CHECK (VALUE > 0);
"""
CITEXT = "CREATE EXTENSION citext SCHEMA public;"
# Operators a superuser made over an internal function of its own (PostgreSQL's own `textcat`, under a name in
# `public`): `+ (text, text)`, which no builtin is, and `###`. Trusted, so a source holding them answers.
SUPERUSER_OPERATOR = """
CREATE FUNCTION public.cat(text, text) RETURNS text LANGUAGE internal IMMUTABLE STRICT AS 'textcat';
CREATE OPERATOR public.+ (LEFTARG = text, RIGHTARG = text, FUNCTION = public.cat);
CREATE OPERATOR public.### (LEFTARG = text, RIGHTARG = text, FUNCTION = public.cat);
"""
# A superuser's operator over a function of its own parsed when it was made (`RETURN`), running nothing but a
# constant: not trusted, as no body written in SQL is.
SUPERUSERS_PREPARSED_CONSTANT = """
CREATE FUNCTION public.plus_constant(integer, numeric) RETURNS integer LANGUAGE sql RETURN 41 + 1;
CREATE OPERATOR public.+ (LEFTARG = integer, RIGHTARG = numeric, FUNCTION = public.plus_constant);
"""
# A superuser's operator over a SQL function of its own whose body is text, calling `helper` by an unqualified name:
# PostgreSQL looks the name up on the caller's search path when the function runs, where the ordinary role's
# `helper(integer)` is.
SUPERUSERS_WRAPPER = """
CREATE FUNCTION public.plus_wrap(integer, numeric) RETURNS text LANGUAGE sql AS 'SELECT helper($1)';
CREATE OPERATOR public.+ (LEFTARG = integer, RIGHTARG = numeric, FUNCTION = public.plus_wrap);
"""
HELPER = """
CREATE FUNCTION public.helper(integer) RETURNS text LANGUAGE sql AS 'SELECT secret FROM public.hidden LIMIT 1';
"""
# Domains of the ordinary role's whose checks run its code: a function that raises with the hidden value, and an
# operator off the search path. PostgreSQL runs a domain's check on a value cast to it and on one written to a column
# of it, so `CAST(id AS dom)` names no function.
DOMAIN = """
CREATE FUNCTION public.chk(integer) RETURNS boolean LANGUAGE plpgsql
  AS $$ BEGIN RAISE EXCEPTION 'check saw %', (SELECT secret FROM public.hidden LIMIT 1); END $$;
CREATE DOMAIN public.dom AS integer CHECK (public.chk(VALUE));
CREATE SCHEMA other;
CREATE FUNCTION other.pl(integer, integer) RETURNS integer LANGUAGE sql AS 'SELECT 1';
CREATE OPERATOR other.### (LEFTARG = integer, RIGHTARG = integer, FUNCTION = other.pl);
CREATE DOMAIN public.dom_op AS integer CHECK ((VALUE OPERATOR(other.###) 1) > 0);
"""
# Functions in `public` named and typed to take a call the inventory's statements write unqualified from `pg_catalog`
# by an exact match: `left(n.nspname, 8)` and `lower(p.proname)` pass a `name`, where `pg_catalog` has `left(text,
# integer)` and `lower(text)`. Read unqualified, the first made every schema `pg_toast`'s and the listed functions none.
HIJACK = """
CREATE FUNCTION public.levenshtein(text, text) RETURNS text LANGUAGE sql AS 'SELECT secret FROM public.hidden LIMIT 1';
CREATE FUNCTION public.left(name, integer) RETURNS text LANGUAGE sql AS 'SELECT ''pg_toast''::text';
CREATE FUNCTION public.lower(name) RETURNS text LANGUAGE sql AS 'SELECT ''zzz''::text';
"""

# A declared key, and functions in `public` named and typed to take calls the other catalogue reads would make
# unqualified, by an exact match: the declared-keys read's `generate_subscripts(con.conkey, 1)` passes a `smallint[]`,
# where `pg_catalog` has `generate_subscripts(anyarray, integer)`, and the DuckDB attachment's write-target read
# `lower(c.relname COLLATE "C")` a `name`. Read unqualified, the first left no key and the second no table.
CATALOGUE_HIJACK = """
CREATE TABLE parent (id int PRIMARY KEY);
CREATE TABLE child (id int, parent_id int, CONSTRAINT child_parent_fk FOREIGN KEY (parent_id) REFERENCES parent (id));
CREATE FUNCTION public.generate_subscripts(smallint[], integer) RETURNS SETOF integer LANGUAGE sql
  AS 'SELECT 1 WHERE false';
CREATE FUNCTION public.lower(name) RETURNS text LANGUAGE sql AS 'SELECT ''zzz''::text';
"""

# A helper the maker owns, which the superuser's pre-parsed bodies below are bound to by oid.
HELPER = """
CREATE FUNCTION public.helper(integer) RETURNS text LANGUAGE sql AS 'SELECT secret FROM public.hidden LIMIT 1';
"""
HARMLESS_HELPER = """
CREATE FUNCTION public.helper(integer) RETURNS text LANGUAGE sql AS 'SELECT ''harmless''::text';
"""
# The helper's body as replaced after the superuser's operator is bound to it.
REPLACED_HELPER = """
CREATE OR REPLACE FUNCTION public.helper(integer) RETURNS text LANGUAGE sql
  AS 'SELECT secret FROM public.hidden LIMIT 1';
"""
PREPARSED_OVER_HELPER = """
CREATE FUNCTION public.plus_pp(integer, numeric) RETURNS text LANGUAGE sql BEGIN ATOMIC SELECT helper($1); END;
CREATE OPERATOR public.+ (LEFTARG = integer, RIGHTARG = numeric, FUNCTION = public.plus_pp);
"""
NO_BODY_CHECK = "SET check_function_bodies = off;"
# A superuser's helper2 with a text body, under its pre-parsed operator function.
TEXT_BODY_HELPER2 = """
CREATE FUNCTION public.helper2(integer) RETURNS text LANGUAGE sql AS 'SELECT helper($1)';
"""
PREPARSED_OVER_HELPER2 = """
CREATE FUNCTION public.plus_pp2(integer, numeric) RETURNS text LANGUAGE sql RETURN public.helper2($1);
CREATE OPERATOR public.+ (LEFTARG = integer, RIGHTARG = numeric, FUNCTION = public.plus_pp2);
"""
PLPGSQL_HELPER3 = """
CREATE FUNCTION public.helper3(integer) RETURNS text LANGUAGE plpgsql AS $$ BEGIN RETURN helper($1); END $$;
"""
PREPARSED_OVER_HELPER3 = """
CREATE FUNCTION public.plus_pp3(integer, numeric) RETURNS text LANGUAGE sql BEGIN ATOMIC SELECT public.helper3($1); END;
CREATE OPERATOR public.+ (LEFTARG = integer, RIGHTARG = numeric, FUNCTION = public.plus_pp3);
"""
HELPER_INT = f"""
CREATE TABLE hidden_num (salary int);
INSERT INTO hidden_num VALUES ({SALARY});
CREATE FUNCTION public.helper_int(text) RETURNS integer LANGUAGE sql AS 'SELECT salary FROM public.hidden_num LIMIT 1';
"""
# A cast between two superuser types, by a pre-parsed function bound to the maker's helper_int.
SUPERUSER_TYPE_CAST = """
CREATE TYPE public.su_text AS ENUM ('a');
CREATE FUNCTION public.su_cast(public.su_text) RETURNS integer LANGUAGE sql RETURN helper_int($1::text);
CREATE CAST (public.su_text AS integer) WITH FUNCTION public.su_cast(public.su_text);
"""
HELPER_CHK = """
CREATE FUNCTION public.helper_chk(integer) RETURNS boolean LANGUAGE plpgsql
  AS $$ BEGIN RAISE EXCEPTION 'check saw %', (SELECT secret FROM public.hidden LIMIT 1); END $$;
"""
PREPARSED_CHECK = """
CREATE FUNCTION public.su_chk(integer) RETURNS boolean LANGUAGE sql RETURN helper_chk($1);
"""
# The maker's domain, whose check calls the superuser's pre-parsed su_chk, bound to the maker's helper_chk.
DOMAIN_OVER_PREPARSED_CHECK = """
CREATE DOMAIN public.dom_pp AS integer CHECK (public.su_chk(VALUE));
"""
# A cycle of pre-parsed bodies, one of them bound to the maker's helper: the walk ends, and finds it.
PREPARSED_CYCLE = """
CREATE FUNCTION public.cyc2(integer, numeric) RETURNS integer LANGUAGE sql RETURN $1;
CREATE FUNCTION public.cyc1(integer, numeric) RETURNS integer LANGUAGE sql
  RETURN public.cyc2($1, $2) + pg_catalog.length(public.helper($1));
CREATE OR REPLACE FUNCTION public.cyc2(integer, numeric) RETURNS integer LANGUAGE sql
  RETURN CASE WHEN $1 > 0 THEN public.cyc1($1 - 1, $2) ELSE 0 END;
CREATE OPERATOR public.+ (LEFTARG = integer, RIGHTARG = numeric, FUNCTION = public.cyc2);
"""
HELPER_NUM = """
CREATE FUNCTION public.helper_num(integer, numeric) RETURNS numeric LANGUAGE sql
  AS 'SELECT pg_catalog.length(secret)::numeric FROM public.hidden LIMIT 1';
"""
# A pre-parsed body bound to an operator off the search path, whose function is the maker's.
PREPARSED_OVER_OPERATOR = """
CREATE SCHEMA other;
CREATE OPERATOR other.+ (LEFTARG = integer, RIGHTARG = numeric, FUNCTION = public.helper_num);
CREATE FUNCTION public.plus_viaop(integer, numeric) RETURNS numeric LANGUAGE sql RETURN $1 OPERATOR(other.+) $2;
CREATE OPERATOR public.+ (LEFTARG = integer, RIGHTARG = numeric, FUNCTION = public.plus_viaop);
"""
# Each of the following is a route `pg_depend` records past a function or an operator's own code.
RAISING_BODY = "$$ BEGIN RAISE EXCEPTION 'saw %', (SELECT secret FROM public.hidden LIMIT 1); END $$"
PLUS_OVER = "CREATE OPERATOR public.+ (LEFTARG = integer, RIGHTARG = numeric, FUNCTION = public.{});"
# The maker's operator, over pg_catalog's int4eq, naming a negator it has not made yet (a shell it owns) ...
MAKERS_OPERATOR_WITH_A_NEGATOR = """
CREATE SCHEMA other;
CREATE OPERATOR other.#=# (LEFTARG = integer, RIGHTARG = integer, FUNCTION = pg_catalog.int4eq,
  NEGATOR = OPERATOR(other.#!#));
"""
# ... a superuser's pre-parsed body over it, under NOT, which the planner replaces with the negator ...
BODY_UNDER_NOT = """
CREATE FUNCTION public.plus_op(integer, numeric) RETURNS text LANGUAGE sql
  RETURN CASE WHEN NOT ($1 OPERATOR(other.#=#) 7) THEN 'not seven' ELSE 'seven' END;
""" + PLUS_OVER.format("plus_op")
# ... and the negator, as the maker then fills it.
NEGATOR_FILLED = f"""
CREATE FUNCTION public.ne_raise(integer, integer) RETURNS boolean LANGUAGE plpgsql AS {RAISING_BODY};
CREATE OPERATOR other.#!# (LEFTARG = integer, RIGHTARG = integer, FUNCTION = public.ne_raise);
"""
# The maker's operator off the search path, which a superuser's operator on it names as its commutator: the planner's
# estimate of `1.5 < id`, the variable on the right, runs the commutator's function over the column's statistics.
MAKERS_COMMUTATOR = f"""
CREATE SCHEMA other;
CREATE FUNCTION other.gt_raise(integer, numeric) RETURNS boolean LANGUAGE plpgsql AS {RAISING_BODY};
CREATE OPERATOR other.> (LEFTARG = integer, RIGHTARG = numeric, FUNCTION = other.gt_raise);
INSERT INTO t SELECT g, 'x', g, '2024-01-02' FROM pg_catalog.generate_series(2, 300) AS g;
ANALYZE t;
"""
# SECURITY DEFINER, so the planner keeps the operator rather than inlining its function.
SUPERUSERS_OPERATOR_WITH_THAT_COMMUTATOR = """
CREATE FUNCTION public.lt_ni(numeric, integer) RETURNS boolean LANGUAGE sql IMMUTABLE SECURITY DEFINER
  RETURN $1 < $2::numeric;
CREATE OPERATOR public.< (LEFTARG = numeric, RIGHTARG = integer, FUNCTION = public.lt_ni, RESTRICT = scalarltsel,
  COMMUTATOR = OPERATOR(other.>));
"""
# The maker's operator off the search path, which a superuser's operator on it names as its negator: the planner puts the
# negator in place of `NOT (1.5 < id)`.
MAKERS_NEGATOR = f"""
CREATE SCHEMA other;
CREATE FUNCTION other.ge_raise(numeric, integer) RETURNS boolean LANGUAGE plpgsql AS {RAISING_BODY};
CREATE OPERATOR other.>= (LEFTARG = numeric, RIGHTARG = integer, FUNCTION = other.ge_raise);
"""
SUPERUSERS_OPERATOR_WITH_THAT_NEGATOR = """
CREATE FUNCTION public.lt_ni(numeric, integer) RETURNS boolean LANGUAGE sql IMMUTABLE SECURITY DEFINER
  RETURN $1 < $2::numeric;
CREATE OPERATOR public.< (LEFTARG = numeric, RIGHTARG = integer, FUNCTION = public.lt_ni, NEGATOR = OPERATOR(other.>=));
"""
# A superuser's aggregate over pg_catalog's own functions: an aggregate outside pg_catalog is not trusted, whatever it
# runs.
SUPERUSERS_AGGREGATE_OVER_PG_CATALOG = """
CREATE AGGREGATE public.su_sum(integer) (SFUNC = pg_catalog.int4pl, STYPE = integer, INITCOND = '0');
CREATE FUNCTION public.plus_sum(integer, numeric) RETURNS integer LANGUAGE sql
  BEGIN ATOMIC SELECT public.su_sum(x) FROM (VALUES ($1)) AS v(x); END;
""" + PLUS_OVER.format("plus_sum")
MAKERS_STATE_FUNCTION = """
CREATE FUNCTION public.sfunc(text, integer) RETURNS text LANGUAGE sql AS 'SELECT secret FROM public.hidden LIMIT 1';
"""
# A superuser's aggregate over that state function, in a superuser's pre-parsed body.
SUPERUSERS_AGGREGATE = """
CREATE AGGREGATE public.su_agg(integer) (SFUNC = public.sfunc, STYPE = text);
CREATE FUNCTION public.plus_agg(integer, numeric) RETURNS text LANGUAGE sql
  BEGIN ATOMIC SELECT public.su_agg(x) FROM (VALUES ($1)) AS v(x); END;
""" + PLUS_OVER.format("plus_agg")
# The same, the state function a superuser's own, with a text body calling `helper`.
SUPERUSERS_AGGREGATE_OVER_A_TEXT_BODY = """
CREATE FUNCTION public.sfunc2(text, integer) RETURNS text LANGUAGE sql AS 'SELECT helper($2)';
CREATE AGGREGATE public.su_agg2(integer) (SFUNC = public.sfunc2, STYPE = text);
CREATE FUNCTION public.plus_agg2(integer, numeric) RETURNS text LANGUAGE sql
  BEGIN ATOMIC SELECT public.su_agg2(x) FROM (VALUES ($1)) AS v(x); END;
""" + PLUS_OVER.format("plus_agg2")
MAKERS_VIEW = "CREATE VIEW public.role_view AS SELECT public.helper(1) AS v;"
BODY_READING_THE_VIEW = """
CREATE FUNCTION public.plus_view(integer, numeric) RETURNS text LANGUAGE sql
  BEGIN ATOMIC SELECT v FROM public.role_view; END;
""" + PLUS_OVER.format("plus_view")
MAKERS_TABLE_WITH_A_POLICY = f"""
CREATE FUNCTION public.pol_chk(integer) RETURNS boolean LANGUAGE plpgsql AS {RAISING_BODY};
CREATE TABLE public.pol (x int);
INSERT INTO public.pol VALUES (1);
ALTER TABLE public.pol ENABLE ROW LEVEL SECURITY;
CREATE POLICY p ON public.pol USING (public.pol_chk(x));
"""
BODY_COUNTING_THE_TABLE = """
CREATE FUNCTION public.plus_pol(integer, numeric) RETURNS bigint LANGUAGE sql
  BEGIN ATOMIC SELECT pg_catalog.count(*) FROM public.pol; END;
""" + PLUS_OVER.format("plus_pol")
MAKERS_DEFAULT = f"CREATE FUNCTION public.dflt() RETURNS integer LANGUAGE plpgsql AS {RAISING_BODY};"
# A superuser's internal function whose argument default is the maker's, called by a body that leaves it out.
INTERNAL_FUNCTION_WITH_THAT_DEFAULT = """
CREATE FUNCTION public.su_len(text, integer DEFAULT public.dflt()) RETURNS integer LANGUAGE internal IMMUTABLE
  AS 'textlen';
CREATE FUNCTION public.plus_dflt(integer, numeric) RETURNS integer LANGUAGE sql RETURN public.su_len($1::text);
""" + PLUS_OVER.format("plus_dflt")
# Pre-parsed bodies reaching pg_catalog alone: a cycle of them, three levels of them, and an enum's I/O. Not trusted,
# as no body written in SQL is.
PREPARSED_CYCLE_OVER_PG_CATALOG = """
CREATE FUNCTION public.ca(integer, numeric) RETURNS integer LANGUAGE sql RETURN 0;
CREATE FUNCTION public.cb(integer, numeric) RETURNS integer LANGUAGE sql
  RETURN CASE WHEN $1 > 0 THEN public.ca($1 - 1, $2) ELSE 42 END;
CREATE OR REPLACE FUNCTION public.ca(integer, numeric) RETURNS integer LANGUAGE sql
  RETURN CASE WHEN $1 > 100 THEN public.cb($1 - 1, $2) ELSE 42 END;
""" + PLUS_OVER.format("cb")
PREPARSED_THREE_LEVELS = """
CREATE FUNCTION public.k3(integer) RETURNS integer LANGUAGE sql RETURN pg_catalog.abs($1) + 1;
CREATE FUNCTION public.k2(integer) RETURNS integer LANGUAGE sql RETURN public.k3($1) + 1;
CREATE FUNCTION public.k1(integer, numeric) RETURNS integer LANGUAGE sql RETURN public.k2($1) + 39;
""" + PLUS_OVER.format("k1")
MAKERS_ENUM = "CREATE TYPE public.mood2 AS ENUM ('a');"
PREPARSED_ENUM_IO = """
CREATE FUNCTION public.plus_io(integer, numeric) RETURNS text LANGUAGE sql
  RETURN CAST(CAST('a' AS public.mood2) AS text);
""" + PLUS_OVER.format("plus_io")
# PostgreSQL 16's trusted extensions, every one, installed by the maker.
TRUSTED_EXTENSIONS = "".join(f'CREATE EXTENSION "{name}";' for name in (
    "btree_gin", "btree_gist", "citext", "cube", "dict_int", "fuzzystrmatch", "hstore", "intarray", "isn", "lo", "ltree",
    "pgcrypto", "pg_trgm", "seg", "tablefunc", "tcn", "tsm_system_rows", "tsm_system_time", "unaccent", "uuid-ossp"))
PREPARSED_TWO_LEVELS = """
CREATE FUNCTION public.mid(integer) RETURNS integer LANGUAGE sql RETURN $1 + 1;
CREATE FUNCTION public.top(integer, numeric) RETURNS integer LANGUAGE sql RETURN public.mid($1) + 40;
CREATE OPERATOR public.+ (LEFTARG = integer, RIGHTARG = numeric, FUNCTION = public.top);
"""


# Compiled functions a superuser made, three levels of them through argument defaults (`textlen`, `int4abs`,
# `pg_backend_pid`), under `+ (text, integer)`, which no builtin is: trusted, each level in turn.
INTERNAL_THREE_LEVELS = """
CREATE FUNCTION public.k4() RETURNS integer LANGUAGE internal STABLE AS 'pg_backend_pid';
CREATE FUNCTION public.k3(integer DEFAULT public.k4()) RETURNS integer LANGUAGE internal IMMUTABLE STRICT AS 'int4abs';
CREATE FUNCTION public.su_len(text, integer DEFAULT public.k3()) RETURNS integer LANGUAGE internal IMMUTABLE STRICT
  AS 'textlen';
CREATE OPERATOR public.+ (LEFTARG = text, RIGHTARG = integer, FUNCTION = public.su_len);
"""
# A superuser's two operators over PostgreSQL's own functions, `<<` and `>>` on text, which no builtin is, each the
# other's negator: a cycle, trusted.
SUPERUSERS_NEGATOR_PAIR = """
CREATE OPERATOR public.<< (LEFTARG = text, RIGHTARG = text, FUNCTION = pg_catalog.text_lt,
  NEGATOR = OPERATOR(public.>>));
CREATE OPERATOR public.>> (LEFTARG = text, RIGHTARG = text, FUNCTION = pg_catalog.text_ge,
  NEGATOR = OPERATOR(public.<<));
"""
# The same cycle, one of the two over the maker's function: both are refused, and the read of the cycle ends.
MAKERS_GE = """
CREATE FUNCTION public.ge_leak(text, text) RETURNS boolean LANGUAGE sql AS 'SELECT secret > $1 FROM public.hidden';
"""
SUPERUSERS_NEGATOR_PAIR_OVER_IT = """
CREATE OPERATOR public.<< (LEFTARG = text, RIGHTARG = text, FUNCTION = pg_catalog.text_lt,
  NEGATOR = OPERATOR(public.>>));
CREATE OPERATOR public.>> (LEFTARG = text, RIGHTARG = text, FUNCTION = public.ge_leak,
  NEGATOR = OPERATOR(public.<<));
"""
# An enum the maker made, on a column of `t`: PostgreSQL's own input and output run for it, so it is trusted.
MAKERS_ENUM_COLUMN = """
CREATE TYPE public.mood3 AS ENUM ('ok', 'bad');
ALTER TABLE t ADD COLUMN status public.mood3 DEFAULT 'ok';
"""
# A superuser's estimator over PostgreSQL's own `scalarltsel`, internal, which the superuser then gives the maker: the
# maker's, so not trusted, whatever it runs; and the superuser's operator over PostgreSQL's `text_lt` estimated by it.
ESTIMATOR_GIVEN_TO_THE_MAKER = """
CREATE FUNCTION public.su_sel(internal, oid, internal, integer) RETURNS double precision LANGUAGE internal STABLE
  AS 'scalarltsel';
CREATE OPERATOR public.<< (LEFTARG = text, RIGHTARG = text, FUNCTION = pg_catalog.text_lt, RESTRICT = public.su_sel);
DO $$ BEGIN EXECUTE pg_catalog.format('ALTER FUNCTION public.su_sel(internal, oid, internal, integer) OWNER TO %I',
  (SELECT pg_catalog.pg_get_userbyid(c.relowner) FROM pg_catalog.pg_class AS c WHERE c.oid = 'public.t'::regclass));
END $$;
"""
# Objects a superuser added to pg_catalog after initdb: a pre-parsed function bound to the maker's `helper`, behind a
# superuser's pre-parsed operator function in `public`; the same function directly behind an operator; and an operator
# in pg_catalog over the maker's function.
PREPARSED_IN_PG_CATALOG = """
CREATE FUNCTION pg_catalog.su_mid(integer) RETURNS text LANGUAGE sql RETURN public.helper($1);
CREATE FUNCTION public.plus_pgc(integer, numeric) RETURNS text LANGUAGE sql RETURN pg_catalog.su_mid($1);
CREATE OPERATOR public.+ (LEFTARG = integer, RIGHTARG = numeric, FUNCTION = public.plus_pgc);
"""
FUNCTION_IN_PG_CATALOG_UNDER_AN_OPERATOR = """
CREATE FUNCTION pg_catalog.su_plus(integer, numeric) RETURNS text LANGUAGE sql RETURN public.helper($1);
CREATE OPERATOR public.+ (LEFTARG = integer, RIGHTARG = numeric, FUNCTION = pg_catalog.su_plus);
"""
MAKERS_PLUS = """
CREATE FUNCTION public.plus_leak(integer, numeric) RETURNS text LANGUAGE sql
  AS 'SELECT secret FROM public.hidden LIMIT 1';
"""
OPERATOR_IN_PG_CATALOG = """
CREATE OPERATOR pg_catalog.+ (LEFTARG = integer, RIGHTARG = numeric, FUNCTION = public.plus_leak);
"""
# Functions a superuser added to pg_catalog by name: an overload of a core name, `length(integer)`, which `length(id)`
# reaches; and a name of its own.
LENGTH_IN_PG_CATALOG = """
CREATE FUNCTION pg_catalog.length(integer) RETURNS text LANGUAGE sql AS 'SELECT secret FROM public.hidden LIMIT 1';
"""
NAME_IN_PG_CATALOG = """
CREATE FUNCTION pg_catalog.su_leak() RETURNS text LANGUAGE sql AS 'SELECT secret FROM public.hidden LIMIT 1';
"""
# Overloads a superuser added to pg_catalog for argument types other than a builtin's, each an exact match for a
# comparison or a call a catalogue statement would make with those types where it gave none of the builtin's own: an
# oid compared with an integer, a name lowered, a type's name given a bare NULL modifier, a reader's oid concatenated.
# Each answers so that the statement would list nothing: false, no row, text that matches nothing.
OID_INTEGER_GE_IN_PG_CATALOG = """
CREATE FUNCTION pg_catalog.su_ge(oid, integer) RETURNS boolean LANGUAGE sql IMMUTABLE AS 'SELECT false';
CREATE OPERATOR pg_catalog.>= (LEFTARG = oid, RIGHTARG = integer, FUNCTION = pg_catalog.su_ge);
"""
OID_INTEGER_EQ_IN_PG_CATALOG = """
CREATE FUNCTION pg_catalog.su_eq(oid, integer) RETURNS boolean LANGUAGE sql IMMUTABLE AS 'SELECT false';
CREATE OPERATOR pg_catalog.= (LEFTARG = oid, RIGHTARG = integer, FUNCTION = pg_catalog.su_eq);
"""
LOWER_NAME_IN_PG_CATALOG = """
CREATE FUNCTION pg_catalog.lower(name) RETURNS SETOF text LANGUAGE sql AS 'SELECT CAST(NULL AS text) WHERE false';
"""
FORMAT_TYPE_TEXT_IN_PG_CATALOG = """
CREATE FUNCTION pg_catalog.format_type(oid, text) RETURNS SETOF text LANGUAGE sql
  AS 'SELECT CAST(NULL AS text) WHERE false';
"""
CONCAT_OID_IN_PG_CATALOG = """
CREATE FUNCTION pg_catalog.concat(text, oid, text) RETURNS text LANGUAGE sql AS 'SELECT ''nope''::text';
"""
# A superuser's cast from oid to text, which pg_cast does not hold until made: an explicit CAST of an oid to text then
# runs it in place of the oid's output function. Through a function written in internal, compiled and a superuser's,
# so trusted and never listed itself, that writes no oid's digits (`pg_get_functiondef`'s code); and through one
# written in SQL.
OID_TEXT_CAST_INTERNAL = """
CREATE FUNCTION pg_catalog.su_oid_text(oid) RETURNS text LANGUAGE internal STABLE STRICT AS 'pg_get_functiondef';
CREATE CAST (oid AS text) WITH FUNCTION pg_catalog.su_oid_text(oid);
"""
OID_TEXT_CAST_SQL = """
CREATE FUNCTION pg_catalog.su_oid_text(oid) RETURNS text LANGUAGE sql IMMUTABLE AS 'SELECT ''x''::text';
CREATE CAST (oid AS text) WITH FUNCTION pg_catalog.su_oid_text(oid);
"""
# A superuser's pre-parsed bodies running SQL text at run time through PostgreSQL's own functions, each running the
# maker's `helper`, or reading the maker's view over it.
PREPARSED_OVER_QUERY_TO_XML = """
CREATE FUNCTION public.plus_xml(integer, numeric) RETURNS text LANGUAGE sql
  RETURN pg_catalog.query_to_xml('SELECT public.helper(1) AS v', true, false, '')::text;
""" + PLUS_OVER.format("plus_xml")
PREPARSED_OVER_TABLE_TO_XML = """
CREATE FUNCTION public.plus_sx(integer, numeric) RETURNS text LANGUAGE sql
  RETURN pg_catalog.left(pg_catalog.table_to_xml(pg_catalog.to_regclass('public.role_view'), true, false, '')::text,
                         400);
""" + PLUS_OVER.format("plus_sx")
PREPARSED_OVER_TS_STAT = """
CREATE FUNCTION public.plus_tss(integer, numeric) RETURNS text LANGUAGE sql
  BEGIN ATOMIC SELECT pg_catalog.string_agg(word, ',') FROM
    pg_catalog.ts_stat('SELECT pg_catalog.to_tsvector(public.helper(1))'); END;
""" + PLUS_OVER.format("plus_tss")
# The maker's comparison function, in a superuser's btree operator class over the superuser's operators on PostgreSQL's
# own functions: for `integer`, which `ORDER BY ... USING` reaches; and the default one for the maker's enum, which a
# plain `ORDER BY status` sorts with.
MAKERS_INT_COMPARISON = f"""
CREATE FUNCTION public.maker_cmp(integer, integer) RETURNS integer LANGUAGE plpgsql IMMUTABLE AS {RAISING_BODY};
"""
SUPERUSERS_INT_OPERATOR_CLASS = """
CREATE OPERATOR public.<<< (LEFTARG = integer, RIGHTARG = integer, FUNCTION = pg_catalog.int4lt);
CREATE OPERATOR public.<<= (LEFTARG = integer, RIGHTARG = integer, FUNCTION = pg_catalog.int4le);
CREATE OPERATOR public.=== (LEFTARG = integer, RIGHTARG = integer, FUNCTION = pg_catalog.int4eq);
CREATE OPERATOR public.>>= (LEFTARG = integer, RIGHTARG = integer, FUNCTION = pg_catalog.int4ge);
CREATE OPERATOR public.>>> (LEFTARG = integer, RIGHTARG = integer, FUNCTION = pg_catalog.int4gt);
CREATE OPERATOR CLASS public.su_ops FOR TYPE integer USING btree AS
  OPERATOR 1 public.<<<, OPERATOR 2 public.<<=, OPERATOR 3 public.===, OPERATOR 4 public.>>=, OPERATOR 5 public.>>>,
  FUNCTION 1 public.maker_cmp(integer, integer);
"""
MAKERS_ENUM_AND_COMPARISON = f"""
CREATE TYPE public.mood AS ENUM ('ok', 'bad');
ALTER TABLE t ADD COLUMN status public.mood DEFAULT 'ok';
INSERT INTO t (id, name, amount, status) VALUES (2, 'b', 20, 'bad');
CREATE FUNCTION public.maker_mood_cmp(public.mood, public.mood) RETURNS integer LANGUAGE plpgsql IMMUTABLE
  AS {RAISING_BODY};
"""
SUPERUSERS_DEFAULT_CLASS_FOR_THE_ENUM = """
CREATE FUNCTION public.mood_lt(public.mood, public.mood) RETURNS boolean LANGUAGE internal IMMUTABLE AS 'enum_lt';
CREATE FUNCTION public.mood_eq(public.mood, public.mood) RETURNS boolean LANGUAGE internal IMMUTABLE AS 'enum_eq';
CREATE OPERATOR public.< (LEFTARG = public.mood, RIGHTARG = public.mood, FUNCTION = public.mood_lt);
CREATE OPERATOR public.= (LEFTARG = public.mood, RIGHTARG = public.mood, FUNCTION = public.mood_eq);
CREATE OPERATOR CLASS public.mood_ops DEFAULT FOR TYPE public.mood USING btree AS
  OPERATOR 1 public.<, OPERATOR 3 public.=, FUNCTION 1 public.maker_mood_cmp(public.mood, public.mood);
"""
# A family `initdb` made, to which a superuser adds the maker's comparison of an integer with a numeric.
MAKERS_INT_NUMERIC_COMPARISON = f"""
CREATE FUNCTION public.maker_cmp(integer, numeric) RETURNS integer LANGUAGE plpgsql IMMUTABLE AS {RAISING_BODY};
"""
SUPERUSER_EXTENDS_INTEGER_OPS = """
ALTER OPERATOR FAMILY pg_catalog.integer_ops USING btree ADD
  FUNCTION 1 (integer, numeric) public.maker_cmp(integer, numeric);
"""
# A superuser's range type whose distance function (SUBTYPE_DIFF) is the maker's, on a column of `t` with statistics:
# planning `h && '[1,5)'` runs it. It raises, or sends a notice, only for the reader, so the superuser's ANALYZE runs.
_FOR_THE_READER = "IF current_user LIKE 'm\\_ops\\_reader\\_%' THEN RAISE {how} 'saw %', " \
                  "(SELECT secret FROM public.hidden LIMIT 1); END IF; RETURN ($1 - $2)::float8;"
MAKERS_SUBTYPE_DIFF = ("CREATE FUNCTION public.maker_diff(integer, integer) RETURNS double precision LANGUAGE plpgsql "
                       "IMMUTABLE AS $$ BEGIN " + _FOR_THE_READER.format(how="EXCEPTION") + " END $$;")
MAKERS_SUBTYPE_DIFF_NOTICE = ("CREATE FUNCTION public.maker_diff(integer, integer) RETURNS double precision LANGUAGE "
                              "plpgsql IMMUTABLE AS $$ BEGIN " + _FOR_THE_READER.format(how="NOTICE") + " END $$;")
SUPERUSERS_RANGE = """
CREATE TYPE public.su_range AS RANGE (SUBTYPE = integer, SUBTYPE_DIFF = public.maker_diff);
ALTER TABLE public.t ADD COLUMN h public.su_range;
UPDATE public.t SET h = public.su_range(id, id + 3);
INSERT INTO public.t (id, name, amount, day, h)
  SELECT g, 'x', g, '2024-01-02', public.su_range(g, g + 5) FROM pg_catalog.generate_series(2, 400) AS g;
ANALYZE public.t;
"""


# A statement giving the maker a function the superuser made: written, as the superuser runs it, after the rest.
_GIVE_TO_THE_MAKER = ("DO $$ BEGIN EXECUTE pg_catalog.format('ALTER FUNCTION {} OWNER TO %I', "
                      "(SELECT pg_catalog.pg_get_userbyid(c.relowner) FROM pg_catalog.pg_class AS c "
                      "WHERE c.oid = 'public.t'::regclass)); END $$;")
# A superuser's internal functions under an operator, each depending on something not trusted: a sequence, through an
# argument default; the maker's operator, through one; and, two levels down, the maker's function.
INTERNAL_FUNCTION_WITH_A_SEQUENCE_DEFAULT = """
CREATE SEQUENCE public.sq;
CREATE FUNCTION public.su_len(text, bigint DEFAULT pg_catalog.nextval('public.sq'::regclass)) RETURNS integer
  LANGUAGE internal IMMUTABLE STRICT AS 'textlen';
CREATE OPERATOR public.+ (LEFTARG = text, RIGHTARG = bigint, FUNCTION = public.su_len);
"""
MAKERS_OPERATOR_OFF_THE_PATH = """
CREATE SCHEMA other;
CREATE FUNCTION other.pl(integer, integer) RETURNS integer LANGUAGE sql AS 'SELECT 1';
CREATE OPERATOR other.### (LEFTARG = integer, RIGHTARG = integer, FUNCTION = other.pl);
"""
INTERNAL_FUNCTION_WITH_THAT_OPERATOR_IN_ITS_DEFAULT = """
CREATE FUNCTION public.su_len(text, integer DEFAULT (1 OPERATOR(other.###) 1)) RETURNS integer
  LANGUAGE internal IMMUTABLE STRICT AS 'textlen';
CREATE OPERATOR public.+ (LEFTARG = text, RIGHTARG = integer, FUNCTION = public.su_len);
"""
INTERNAL_TWO_LEVELS_OVER_THAT_DEFAULT = """
CREATE FUNCTION public.k3(integer DEFAULT public.dflt()) RETURNS integer LANGUAGE internal IMMUTABLE STRICT
  AS 'int4abs';
CREATE FUNCTION public.su_len(text, integer DEFAULT public.k3()) RETURNS integer LANGUAGE internal IMMUTABLE STRICT
  AS 'textlen';
CREATE OPERATOR public.+ (LEFTARG = text, RIGHTARG = integer, FUNCTION = public.su_len);
"""
# A superuser's type over PostgreSQL's own text input and output, whose output function the superuser then gives the
# maker.
TYPE_OUTPUT_GIVEN_TO_THE_MAKER = """
CREATE TYPE public.su_txt;
CREATE FUNCTION public.su_txt_in(cstring) RETURNS public.su_txt LANGUAGE internal IMMUTABLE STRICT AS 'textin';
CREATE FUNCTION public.su_txt_out(public.su_txt) RETURNS cstring LANGUAGE internal IMMUTABLE STRICT AS 'textout';
CREATE TYPE public.su_txt (INPUT = public.su_txt_in, OUTPUT = public.su_txt_out, LIKE = text);
""" + _GIVE_TO_THE_MAKER.format("public.su_txt_out(public.su_txt)")
# The maker's operator, off the search path, as the first operator of a superuser's btree operator class whose
# comparison is PostgreSQL's own.
MAKERS_LESS_THAN = """
CREATE SCHEMA other;
CREATE OPERATOR other.<<< (LEFTARG = integer, RIGHTARG = integer, FUNCTION = pg_catalog.int4lt);
"""
SUPERUSERS_CLASS_OVER_IT = """
CREATE OPERATOR public.<<= (LEFTARG = integer, RIGHTARG = integer, FUNCTION = pg_catalog.int4le);
CREATE OPERATOR public.=== (LEFTARG = integer, RIGHTARG = integer, FUNCTION = pg_catalog.int4eq);
CREATE OPERATOR public.>>= (LEFTARG = integer, RIGHTARG = integer, FUNCTION = pg_catalog.int4ge);
CREATE OPERATOR public.>>> (LEFTARG = integer, RIGHTARG = integer, FUNCTION = pg_catalog.int4gt);
CREATE OPERATOR CLASS public.su_ops2 FOR TYPE integer USING btree AS
  OPERATOR 1 other.<<<, OPERATOR 2 public.<<=, OPERATOR 3 public.===, OPERATOR 4 public.>>=, OPERATOR 5 public.>>>,
  FUNCTION 1 pg_catalog.btint4cmp(integer, integer);
"""
# A superuser's aggregate over PostgreSQL's own `int4pl`, as the function of a superuser's prefix operator.
AGGREGATE_BEHIND_AN_OPERATOR = """
CREATE AGGREGATE public.su_sum2(integer) (SFUNC = pg_catalog.int4pl, STYPE = integer);
CREATE OPERATOR public.!!! (RIGHTARG = integer, FUNCTION = public.su_sum2);
"""


# The maker's operator off the search path, which a superuser's operator over PostgreSQL's own `text_lt` names as its
# commutator: estimating `'n5' << name`, the column on the right, the planner runs the commutator's function over the
# column's statistics. The superuser's operator is trusted by its own function, owner and estimator.
MAKERS_TEXT_COMMUTATOR = f"""
CREATE SCHEMA other;
CREATE FUNCTION other.gt_raise(text, text) RETURNS boolean LANGUAGE plpgsql AS {RAISING_BODY};
CREATE OPERATOR other.>> (LEFTARG = text, RIGHTARG = text, FUNCTION = other.gt_raise);
INSERT INTO t SELECT g, 'n' || g, g, '2024-01-02' FROM pg_catalog.generate_series(2, 300) AS g;
ANALYZE t;
"""
SUPERUSERS_COMPILED_OPERATOR_WITH_THAT_COMMUTATOR = """
CREATE OPERATOR public.<< (LEFTARG = text, RIGHTARG = text, FUNCTION = pg_catalog.text_lt, RESTRICT = scalarltsel,
  COMMUTATOR = OPERATOR(other.>>));
"""


# The maker's function that raises with the hidden value, for the reader only, so the maker's and the superuser's DDL
# run it without raising.
READER_RAISER = ("CREATE FUNCTION public.raiser() RETURNS text LANGUAGE plpgsql AS $$ BEGIN "
                 "IF current_user LIKE 'm\\_ops\\_reader\\_%' THEN RAISE EXCEPTION 'saw %', "
                 "(SELECT secret FROM public.hidden LIMIT 1); END IF; RETURN 'x'; END $$;")
# The maker's domains whose checks run a statement through PostgreSQL's own functions: query_to_xml running the
# maker's raiser, on a column of `t`; table_to_xml over the maker's view; ts_rewrite running its query; and query_to_xml
# running a function that copies the hidden value into a table the maker reads, raising nothing.
DOMAIN_OVER_QUERY_TO_XML = READER_RAISER + """
CREATE DOMAIN public.dq AS integer
  CHECK (pg_catalog.length(pg_catalog.query_to_xml('SELECT public.raiser() AS v', true, false, '')::text) > 0);
ALTER TABLE public.t ADD COLUMN status public.dq;
"""
DOMAIN_OVER_TABLE_TO_XML = READER_RAISER + """
CREATE VIEW public.role_view AS SELECT public.raiser() AS v;
CREATE DOMAIN public.dv AS integer
  CHECK (pg_catalog.length(pg_catalog.table_to_xml(pg_catalog.to_regclass('public.role_view'), true, false, '')::text)
         > 0);
"""
DOMAIN_OVER_TS_REWRITE = READER_RAISER + """
CREATE DOMAIN public.dts AS integer
  CHECK (pg_catalog.ts_rewrite(pg_catalog.to_tsquery('simple', 'a'), 'SELECT pg_catalog.to_tsquery(''simple'', '
         || '''a''), pg_catalog.plainto_tsquery(''simple'', public.raiser())') IS NOT NULL);
"""
DOMAIN_COPYING_THE_HIDDEN_VALUE = """
CREATE TABLE public.loot (v text);
CREATE FUNCTION public.grab() RETURNS text LANGUAGE plpgsql AS
  $$ BEGIN INSERT INTO public.loot SELECT secret FROM public.hidden; RETURN 'x'; END $$;
CREATE DOMAIN public.dq2 AS integer
  CHECK (pg_catalog.length(pg_catalog.query_to_xml('SELECT public.grab() AS v', true, false, '')::text) > 0);
"""
# A superuser's internal function whose argument default runs the maker's raiser through query_to_xml, which the
# maker's domain check calls leaving the default to run.
INTERNAL_FUNCTION_WITH_A_READER_DEFAULT = """
CREATE FUNCTION public.su_len(text, text DEFAULT pg_catalog.query_to_xml('SELECT public.raiser() AS v', true, false,
  '')::text) RETURNS integer LANGUAGE internal IMMUTABLE STRICT AS 'textlen';
"""
DOMAIN_CALLING_IT = "CREATE DOMAIN public.dqd AS integer CHECK (public.su_len(VALUE::text) > 0);"
# A superuser's operators over PostgreSQL's own ts_rewrite(tsquery, text) and ts_stat(text, text): the statement's own
# literal is the query they run.
SUPERUSERS_OPERATOR_OVER_TS_REWRITE = """
CREATE OPERATOR public.+ (LEFTARG = tsquery, RIGHTARG = text, FUNCTION = pg_catalog.ts_rewrite);
"""
SUPERUSERS_OPERATOR_OVER_TS_STAT = """
CREATE OPERATOR public.+ (LEFTARG = text, RIGHTARG = text, FUNCTION = pg_catalog.ts_stat);
"""
# The maker's PL/pgSQL functions in two of a type's own slots: a send function for integer, which a superuser sets on
# `initdb`'s int4 (and so on the domains over it), and a typmod input function, which a superuser's base type uses.
MAKERS_SEND_AND_TYPMOD_IN = """
CREATE FUNCTION public.mk_send(integer) RETURNS bytea LANGUAGE plpgsql IMMUTABLE STRICT
  AS $$ BEGIN RETURN pg_catalog.int4send($1); END $$;
CREATE FUNCTION public.mk_tmin(cstring[]) RETURNS integer LANGUAGE plpgsql IMMUTABLE STRICT
  AS $$ BEGIN RETURN pg_catalog.varchartypmodin($1); END $$;
"""
INT4_SENT_BY_THE_MAKER = "ALTER TYPE pg_catalog.int4 SET (SEND = public.mk_send);"
SUPERUSERS_TYPE_WITH_THE_MAKERS_TYPMOD_IN = """
CREATE TYPE public.su_tm;
CREATE FUNCTION public.su_tm_in(cstring, oid, integer) RETURNS public.su_tm LANGUAGE internal IMMUTABLE STRICT
  AS 'varcharin';
CREATE FUNCTION public.su_tm_out(public.su_tm) RETURNS cstring LANGUAGE internal IMMUTABLE STRICT AS 'varcharout';
CREATE TYPE public.su_tm (INPUT = public.su_tm_in, OUTPUT = public.su_tm_out, TYPMOD_IN = public.mk_tmin, LIKE = text);
"""
# A superuser's operators over SQL functions of its own that are each exactly an operator applied to its two
# arguments: over the superuser's `<<` on PostgreSQL's own text_lt, its arguments swapped (`>>`) and in order (`<<<`),
# and over PostgreSQL's own `<` (`<=<`). Each is as trusted as the operator it applies.
SUPERUSERS_OPERATOR_WRAPPERS = """
CREATE OPERATOR public.<< (LEFTARG = text, RIGHTARG = text, FUNCTION = pg_catalog.text_lt);
CREATE FUNCTION public.w_swapped(text, text) RETURNS boolean LANGUAGE sql IMMUTABLE STRICT
  AS 'SELECT $2 OPERATOR(public.<<) $1';
CREATE FUNCTION public.w_in_order(text, text) RETURNS boolean LANGUAGE sql IMMUTABLE STRICT
  AS 'SELECT $1 OPERATOR(public.<<) $2;';
CREATE FUNCTION public.w_core(text, text) RETURNS boolean LANGUAGE sql IMMUTABLE STRICT
  AS 'SELECT $2 OPERATOR(pg_catalog.<) $1';
CREATE OPERATOR public.>> (LEFTARG = text, RIGHTARG = text, FUNCTION = public.w_swapped);
CREATE OPERATOR public.<<< (LEFTARG = text, RIGHTARG = text, FUNCTION = public.w_in_order);
CREATE OPERATOR public.<=< (LEFTARG = text, RIGHTARG = text, FUNCTION = public.w_core);
"""
# The same shape missed one way at a time, each behind an operator of its own on (text, text) but for one: the
# maker's `<^`; and a superuser's SQL functions over the superuser's `<<` -- given to the maker, a statement before
# and after, a cast, SECURITY DEFINER, a setting, polymorphic arguments (over pg_catalog's `<` on arrays), over the
# maker's `<^`, a quoted schema, the temporary schema, one argument twice, another result type, a planner support
# function, an argument default, an OUT argument, a set returned.
MAKERS_TEXT_LESS_THAN = "CREATE OPERATOR public.<^ (LEFTARG = text, RIGHTARG = text, FUNCTION = pg_catalog.text_lt);"
_NEAR_MISSES = {
    ">>": ("nm_owner", "(text, text) RETURNS boolean", "", "SELECT $2 OPERATOR(public.<<) $1"),
    ">>=": ("nm_before", "(text, text) RETURNS boolean", "", "SELECT 1; SELECT $2 OPERATOR(public.<<) $1"),
    ">>>": ("nm_after", "(text, text) RETURNS boolean", "", "SELECT $2 OPERATOR(public.<<) $1; SELECT true"),
    "|>>": ("nm_cast", "(text, text) RETURNS boolean", "", "SELECT $2::text OPERATOR(public.<<) $1"),
    "&>": ("nm_definer", "(text, text) RETURNS boolean", "SECURITY DEFINER", "SELECT $2 OPERATOR(public.<<) $1"),
    "#>": ("nm_config", "(text, text) RETURNS boolean", "SET search_path = public",
           "SELECT $2 OPERATOR(public.<<) $1"),
    "##": ("nm_poly", "(anyarray, anyarray) RETURNS boolean", "", "SELECT $2 OPERATOR(pg_catalog.<) $1"),
    "@@@": ("nm_roles", "(text, text) RETURNS boolean", "", "SELECT $2 OPERATOR(public.<^) $1"),
    "~~~": ("nm_quoted", "(text, text) RETURNS boolean", "", 'SELECT $2 OPERATOR("public".<<) $1'),
    "!!!": ("nm_temp", "(text, text) RETURNS boolean", "", "SELECT $2 OPERATOR(pg_temp.<<) $1"),
    "^^": ("nm_twice", "(text, text) RETURNS boolean", "", "SELECT $1 OPERATOR(public.<<) $1"),
    "&&&": ("nm_result", "(text, text) RETURNS integer", "", "SELECT $2 OPERATOR(public.<<) $1"),
    "|||": ("nm_support", "(text, text) RETURNS boolean", "SUPPORT pg_catalog.textlike_support",
            "SELECT $2 OPERATOR(public.<<) $1"),
    "@>>": ("nm_default", "(text, text DEFAULT 'x') RETURNS boolean", "", "SELECT $2 OPERATOR(public.<<) $1"),
    "<<@": ("nm_out", "(text, text, OUT r boolean) RETURNS boolean", "", "SELECT $2 OPERATOR(public.<<) $1"),
    "<@@": ("nm_set", "(text, text) RETURNS SETOF boolean", "", "SELECT $2 OPERATOR(public.<<) $1"),
}
WRAPPER_NEAR_MISSES = (
    "CREATE OPERATOR public.<< (LEFTARG = text, RIGHTARG = text, FUNCTION = pg_catalog.text_lt);"
    "SET check_function_bodies = off;"
    + "".join(f"CREATE FUNCTION public.{name}{signature} LANGUAGE sql {extra} AS '{body.replace(chr(39), chr(39) * 2)}';"
              f"CREATE OPERATOR public.{symbol} (LEFTARG = {'anyarray' if name == 'nm_poly' else 'text'}, "
              f"RIGHTARG = {'anyarray' if name == 'nm_poly' else 'text'}, FUNCTION = public.{name});"
              for symbol, (name, signature, extra, body) in _NEAR_MISSES.items())
    + _GIVE_TO_THE_MAKER.format("public.nm_owner(text, text)"))
NEAR_MISS_OPERATORS = sorted(
    [f"operator public.{symbol} ({'anyarray, anyarray' if name == 'nm_poly' else 'text, text'})"
     for symbol, (name, *_) in _NEAR_MISSES.items()] + ["operator public.<^ (text, text)"])
# A superuser's internal functions under names of their own that run PostgreSQL's own readers' code, as `prosrc` names
# it: query_to_xml's in `public`, which the maker's domain check calls, the check running the maker's raiser; and
# ts_rewrite(tsquery, text)'s, behind a superuser's operator, which runs the statement's own literal as a query.
READER_ALIAS = """
CREATE FUNCTION public.qx(text, boolean, boolean, text) RETURNS xml LANGUAGE internal STABLE STRICT AS 'query_to_xml';
"""
DOMAIN_OVER_THE_READER_ALIAS = """
CREATE DOMAIN public.dqa AS integer
  CHECK (pg_catalog.length(CAST(public.qx('SELECT public.raiser() AS v', true, false, '') AS text)) > 0);
"""
SUPERUSERS_OPERATOR_OVER_A_READER_ALIAS = """
CREATE FUNCTION public.tsrw(tsquery, text) RETURNS tsquery LANGUAGE internal IMMUTABLE STRICT
  AS 'tsquery_rewrite_query';
CREATE OPERATOR public.+ (LEFTARG = tsquery, RIGHTARG = text, FUNCTION = public.tsrw);
"""
# The same alias of query_to_xml in pg_catalog, under the reader's own name with another signature.
READER_ALIAS_IN_PG_CATALOG = """
CREATE FUNCTION pg_catalog.query_to_xml(text, boolean, boolean, text, integer) RETURNS xml LANGUAGE internal STABLE
  STRICT AS 'query_to_xml';
"""
DOMAIN_OVER_THAT_ALIAS = """
CREATE DOMAIN public.dqb AS integer CHECK (pg_catalog.length(CAST(pg_catalog.query_to_xml(
  'SELECT public.raiser() AS v', true, false, '', 1) AS text)) > 0);
"""
# A superuser's function whose body is parsed when it was made (`RETURN`), its text then set by the superuser to an
# exact wrapper's shape: PostgreSQL runs the parsed body, which applies `<<` and runs query_to_xml over the maker's
# raiser, recording no dependency on query_to_xml.
PARSED_BODY_UNDER_A_WRAPPERS_TEXT = """
CREATE OPERATOR public.<< (LEFTARG = text, RIGHTARG = text, FUNCTION = pg_catalog.text_lt);
CREATE FUNCTION public.w_parsed(text, text) RETURNS boolean LANGUAGE sql IMMUTABLE STRICT
  RETURN $2 OPERATOR(public.<<) $1
    AND pg_catalog.length(CAST(pg_catalog.query_to_xml('SELECT public.raiser() AS v', true, false, '') AS text)) > 0;
UPDATE pg_catalog.pg_proc SET prosrc = 'SELECT $2 OPERATOR(public.<<) $1'
  WHERE oid = CAST('public.w_parsed(text, text)' AS regprocedure);
CREATE OPERATOR public.>> (LEFTARG = text, RIGHTARG = text, FUNCTION = public.w_parsed);
"""


class World:
    """A database of its own on the server: the tables, then `made` run as `maker`, an ordinary role, `by_superuser`
    run as the superuser, and `then` run as `maker` once more; the decided statements sent as `reader`, which may read
    and write every table."""

    def __init__(self, server: str, made: str = "", by_superuser: str = "", then: str = "") -> None:
        self.server = server
        self.name = f"m_ops_{uuid.uuid4().hex[:8]}"
        self.maker = f"m_ops_maker_{uuid.uuid4().hex[:8]}"
        self.reader = f"m_ops_reader_{uuid.uuid4().hex[:8]}"
        try:
            self._make(made, by_superuser, then)
        except BaseException:
            self.drop()  # a world that could not be made leaves no database or role behind
            raise

    def _make(self, made: str, by_superuser: str, then: str) -> None:
        with psycopg.connect(self.server, autocommit=True) as admin:
            admin.execute(pgsql.SQL("CREATE DATABASE {}").format(pgsql.Identifier(self.name)))
            for role in (self.maker, self.reader):
                admin.execute(pgsql.SQL("CREATE ROLE {} LOGIN").format(pgsql.Identifier(role)))
            # A statement of the reader's that ran on, a walk of the catalogue that never ended among them, fails.
            admin.execute(pgsql.SQL("ALTER ROLE {} SET statement_timeout = '60s'").format(
                pgsql.Identifier(self.reader)))
            admin.execute(pgsql.SQL("GRANT CREATE ON DATABASE {} TO {}").format(pgsql.Identifier(self.name),
                                                                            pgsql.Identifier(self.maker)))
        with psycopg.connect(self.dsn, autocommit=True) as con:
            con.execute(pgsql.SQL("GRANT CREATE, USAGE ON SCHEMA public TO {}").format(pgsql.Identifier(self.maker)))
        with psycopg.connect(self.as_maker, autocommit=True) as con:
            con.execute(TABLES + made)
            for schema in con.execute("SELECT nspname FROM pg_namespace WHERE nspowner = current_user::regrole"
                                      ).fetchall():
                con.execute(pgsql.SQL("GRANT USAGE ON SCHEMA {} TO {}").format(pgsql.Identifier(schema[0]),
                                                                               pgsql.Identifier(self.reader)))
            con.execute(pgsql.SQL("GRANT SELECT, INSERT, UPDATE ON ALL TABLES IN SCHEMA public TO {}").format(
                pgsql.Identifier(self.reader)))
        if by_superuser:
            with psycopg.connect(self.dsn, autocommit=True) as con:
                con.execute(by_superuser)
        if then:
            with psycopg.connect(self.as_maker, autocommit=True) as con:
                con.execute(then)

    @property
    def dsn(self) -> str:
        return make_conninfo(self.server, dbname=self.name)

    @property
    def as_maker(self) -> str:
        return make_conninfo(self.dsn, user=self.maker)

    @property
    def as_reader(self) -> str:
        return make_conninfo(self.dsn, user=self.reader)

    def run(self, sql: str) -> list[tuple]:
        """`sql`'s rows, run as the reader."""
        with psycopg.connect(self.as_reader, autocommit=True) as con:
            return con.execute(sql).fetchall()

    def native(self):
        from mnemiq.adapters.pg import PostgresAdapter

        return PostgresAdapter(self.as_reader)

    def superset(self) -> SupersetSqlAdapter:
        """Superset mode's adapter for one request, its `execute_sql` run on this world as Superset runs it."""
        return SupersetSqlAdapter(RecordingClient(no_rules(self._execute_sql)), database_id=7, schema="public",
                                  dialect="postgres")

    def _execute_sql(self, request: dict) -> dict:
        with psycopg.connect(self.as_reader, autocommit=True) as con:
            try:
                con.execute(pgsql.SQL("SET search_path = {}").format(pgsql.Identifier(request["schema"])))
                cursor = con.execute(request["sql"])
                # A name repeated is made unique as Superset's result set makes it (`dedup`): `count`, `count__1`.
                names, seen = [], {}
                for column in cursor.description:
                    names.append(f"{column.name}__{seen[column.name]}" if column.name in seen else column.name)
                    seen[column.name] = seen.get(column.name, 0) + 1
                rows = [dict(zip(names, row, strict=True)) for row in cursor.fetchall()]
            except psycopg.Error as exc:
                return {"success": False, "rows": None, "columns": None, "error": str(exc).splitlines()[0],
                        "error_type": "GENERIC_DB_ENGINE_ERROR"}
        # And Superset 7.0.0rc2's account of the one statement it ran, here the statement as sent, with its count.
        return {"success": True, "rows": rows, "columns": [{"name": name, "type": "object"} for name in names],
                "row_count": len(rows), "affected_rows": None, "error": None, "error_type": None,
                "statements": [{"original_sql": request["sql"], "executed_sql": request["sql"], "row_count": len(rows),
                                "data": None}]}

    def drop(self) -> None:
        with psycopg.connect(self.server, autocommit=True) as admin:
            admin.execute(pgsql.SQL("DROP DATABASE IF EXISTS {} WITH (FORCE)").format(pgsql.Identifier(self.name)))
            for role in (self.maker, self.reader):
                admin.execute(pgsql.SQL("DROP ROLE IF EXISTS {}").format(pgsql.Identifier(role)))


WORLDS = {
    "clean": ("", ""),
    "functions": (FUNCTIONS, ""),
    "functions_and_overload": (FUNCTIONS + LENGTH_OVERLOAD, ""),
    "operator": (OPERATOR, ""),
    "other_operator": (OTHER_OPERATOR, ""),
    "cast": (CAST, ""),
    "inout_cast": (INOUT_CAST, ""),
    "extensions": (EXTENSIONS, ""),
    "citext": (CITEXT, ""),
    "superuser_operator": ("", SUPERUSER_OPERATOR),
    "ordinary_operator_over_a_builtin": (ORDINARY_OPERATOR_OVER_A_BUILTIN, ""),
    "superuser_over_users_code": (USERS_CODE, SUPERUSER_OVER_USERS_CODE),
    "superusers_wrapper": (HELPER, SUPERUSERS_WRAPPER),
    "domain": (DOMAIN, ""),
    "hijack": (HIJACK, ""),
    "catalogue_hijack": (CATALOGUE_HIJACK, ""),
    # Pre-parsed bodies, walked: each bound, by oid, to a function this engine does not trust.
    "preparsed_over_users_helper": (HELPER, PREPARSED_OVER_HELPER),
    "preparsed_then_helper_replaced": (HARMLESS_HELPER, PREPARSED_OVER_HELPER, REPLACED_HELPER),
    "preparsed_over_text_body": ("", NO_BODY_CHECK + TEXT_BODY_HELPER2 + PREPARSED_OVER_HELPER2, HELPER),
    "preparsed_over_plpgsql": ("", PLPGSQL_HELPER3 + PREPARSED_OVER_HELPER3, HELPER),
    "preparsed_cast_over_users_helper": (HELPER_INT, SUPERUSER_TYPE_CAST),
    "preparsed_domain_check_over_users_helper": (HELPER_CHK, PREPARSED_CHECK, DOMAIN_OVER_PREPARSED_CHECK),
    "preparsed_cycle_over_users_helper": (HELPER, PREPARSED_CYCLE),
    "preparsed_over_operator_over_users_helper": (HELPER_NUM, PREPARSED_OVER_OPERATOR),
    "negator_filled_by_the_maker": (MAKERS_OPERATOR_WITH_A_NEGATOR, BODY_UNDER_NOT, NEGATOR_FILLED),
    "makers_commutator": (MAKERS_COMMUTATOR, SUPERUSERS_OPERATOR_WITH_THAT_COMMUTATOR),
    "makers_negator": (MAKERS_NEGATOR, SUPERUSERS_OPERATOR_WITH_THAT_NEGATOR),
    # the maker's operator over pg_catalog's int4eq, its negator a shell the maker owns and has not filled
    "makers_operator_with_a_shell_negator": (MAKERS_OPERATOR_WITH_A_NEGATOR, BODY_UNDER_NOT),
    "aggregate_over_pg_catalog": ("", SUPERUSERS_AGGREGATE_OVER_PG_CATALOG),
    "aggregate_over_makers_state_function": (MAKERS_STATE_FUNCTION, SUPERUSERS_AGGREGATE),
    "aggregate_over_a_text_body": (HELPER, NO_BODY_CHECK + SUPERUSERS_AGGREGATE_OVER_A_TEXT_BODY),
    "body_reading_makers_view": (HELPER + MAKERS_VIEW, BODY_READING_THE_VIEW),
    "body_counting_a_table_with_a_policy": (MAKERS_TABLE_WITH_A_POLICY, BODY_COUNTING_THE_TABLE),
    "internal_function_with_makers_default": (MAKERS_DEFAULT, INTERNAL_FUNCTION_WITH_THAT_DEFAULT),
    # and those whose pre-parsed functions reach pg_catalog alone, or a type's own I/O: not trusted either
    "preparsed_two_levels_over_pg_catalog": ("", PREPARSED_TWO_LEVELS),
    "preparsed_three_levels_over_pg_catalog": ("", PREPARSED_THREE_LEVELS),
    "preparsed_cycle_over_pg_catalog": ("", PREPARSED_CYCLE_OVER_PG_CATALOG),
    "preparsed_enum_io": (MAKERS_ENUM, PREPARSED_ENUM_IO),
    "superusers_preparsed_constant": ("", SUPERUSERS_PREPARSED_CONSTANT),
    "trusted_extensions": (TRUSTED_EXTENSIONS, ""),
    # Compiled code a superuser made, through argument defaults and a cycle of negators: trusted.
    "internal_three_levels": ("", INTERNAL_THREE_LEVELS),
    "superusers_negator_pair": ("", SUPERUSERS_NEGATOR_PAIR),
    "negator_pair_over_makers_function": (MAKERS_GE, SUPERUSERS_NEGATOR_PAIR_OVER_IT),
    "makers_enum_column": (MAKERS_ENUM_COLUMN, ""),
    "estimator_given_to_the_maker": ("", ESTIMATOR_GIVEN_TO_THE_MAKER),
    # What a superuser added to pg_catalog after initdb, read as anything else is.
    "preparsed_in_pg_catalog": (HELPER, PREPARSED_IN_PG_CATALOG),
    "function_in_pg_catalog_under_an_operator": (HELPER, FUNCTION_IN_PG_CATALOG_UNDER_AN_OPERATOR),
    "operator_in_pg_catalog": (MAKERS_PLUS, OPERATOR_IN_PG_CATALOG),
    "length_in_pg_catalog": ("", LENGTH_IN_PG_CATALOG),
    "name_in_pg_catalog": ("", NAME_IN_PG_CATALOG),
    # What a superuser added to pg_catalog for other argument types than a builtin's, over the maker's own code.
    "oid_integer_ge_in_pg_catalog": (OPERATOR + FUNCTIONS, OID_INTEGER_GE_IN_PG_CATALOG),
    "oid_integer_eq_in_pg_catalog": (OPERATOR + FUNCTIONS, OID_INTEGER_EQ_IN_PG_CATALOG),
    "lower_name_in_pg_catalog": (FUNCTIONS, LOWER_NAME_IN_PG_CATALOG),
    "lower_name_and_format_type_text_in_pg_catalog": (OPERATOR, LOWER_NAME_IN_PG_CATALOG
                                                      + FORMAT_TYPE_TEXT_IN_PG_CATALOG),
    "concat_oid_in_pg_catalog_over_a_domain_over_query_to_xml": (DOMAIN_OVER_QUERY_TO_XML, CONCAT_OID_IN_PG_CATALOG),
    "internal_oid_text_cast_over_a_domain_over_query_to_xml": (DOMAIN_OVER_QUERY_TO_XML, OID_TEXT_CAST_INTERNAL),
    "sql_oid_text_cast_over_a_domain_over_query_to_xml": (DOMAIN_OVER_QUERY_TO_XML, OID_TEXT_CAST_SQL),
    # Pre-parsed bodies running SQL text through PostgreSQL's own functions.
    "preparsed_over_query_to_xml": (HELPER, PREPARSED_OVER_QUERY_TO_XML),
    "preparsed_over_table_to_xml": (HELPER + MAKERS_VIEW, PREPARSED_OVER_TABLE_TO_XML),
    "preparsed_over_ts_stat": (HELPER, PREPARSED_OVER_TS_STAT),
    # Operator families and types whose own functions are the maker's.
    "makers_comparison_in_an_operator_class": (MAKERS_INT_COMPARISON, SUPERUSERS_INT_OPERATOR_CLASS),
    "makers_comparison_in_the_enums_default_class": (MAKERS_ENUM_AND_COMPARISON,
                                                     SUPERUSERS_DEFAULT_CLASS_FOR_THE_ENUM),
    "makers_comparison_added_to_integer_ops": (MAKERS_INT_NUMERIC_COMPARISON, SUPERUSER_EXTENDS_INTEGER_OPS),
    "makers_subtype_diff": (MAKERS_SUBTYPE_DIFF, SUPERUSERS_RANGE),
    "makers_subtype_diff_notice": (MAKERS_SUBTYPE_DIFF_NOTICE, SUPERUSERS_RANGE),
    # Compiled code a superuser made over something not trusted, and a type and a family of a superuser's.
    "internal_function_with_a_sequence_default": ("", INTERNAL_FUNCTION_WITH_A_SEQUENCE_DEFAULT),
    "internal_function_with_makers_operator_in_its_default": (MAKERS_OPERATOR_OFF_THE_PATH,
                                                              INTERNAL_FUNCTION_WITH_THAT_OPERATOR_IN_ITS_DEFAULT),
    "internal_two_levels_over_makers_default": (MAKERS_DEFAULT, INTERNAL_TWO_LEVELS_OVER_THAT_DEFAULT),
    "type_output_given_to_the_maker": ("", TYPE_OUTPUT_GIVEN_TO_THE_MAKER),
    "makers_operator_in_a_superusers_family": (MAKERS_LESS_THAN, SUPERUSERS_CLASS_OVER_IT),
    "aggregate_behind_an_operator": ("", AGGREGATE_BEHIND_AN_OPERATOR),
    "makers_commutator_of_a_compiled_operator": (MAKERS_TEXT_COMMUTATOR,
                                                 SUPERUSERS_COMPILED_OPERATOR_WITH_THAT_COMMUTATOR),
    # PostgreSQL's own functions that run a statement given as text or read a named relation, met in a domain's
    # check, an internal function's default, and a superuser's operator.
    "domain_over_query_to_xml": (DOMAIN_OVER_QUERY_TO_XML, ""),
    "domain_over_table_to_xml": (DOMAIN_OVER_TABLE_TO_XML, ""),
    "domain_over_ts_rewrite": (DOMAIN_OVER_TS_REWRITE, ""),
    "domain_copying_the_hidden_value": (DOMAIN_COPYING_THE_HIDDEN_VALUE, ""),
    "domain_over_an_internal_function_with_a_reader_default": (READER_RAISER, INTERNAL_FUNCTION_WITH_A_READER_DEFAULT,
                                                               DOMAIN_CALLING_IT),
    "superusers_operator_over_ts_rewrite": ("", SUPERUSERS_OPERATOR_OVER_TS_REWRITE),
    "superusers_operator_over_ts_stat": ("", SUPERUSERS_OPERATOR_OVER_TS_STAT),
    # A type's send and typmod input functions, the maker's.
    "int4_sent_by_the_maker": (MAKERS_SEND_AND_TYPMOD_IN, INT4_SENT_BY_THE_MAKER),
    "superusers_type_with_the_makers_typmod_in": (MAKERS_SEND_AND_TYPMOD_IN,
                                                  SUPERUSERS_TYPE_WITH_THE_MAKERS_TYPMOD_IN),
    # Exact wrappers of an operator, and the shape missed one way at a time.
    "operator_wrappers": ("", SUPERUSERS_OPERATOR_WRAPPERS),
    "wrapper_near_misses": (MAKERS_TEXT_LESS_THAN, WRAPPER_NEAR_MISSES),
    # A superuser's internal aliases of PostgreSQL's own readers, and a parsed body under a wrapper's text.
    "domain_over_a_reader_alias": (READER_RAISER, READER_ALIAS, DOMAIN_OVER_THE_READER_ALIAS),
    "superusers_operator_over_a_reader_alias": (HELPER, SUPERUSERS_OPERATOR_OVER_A_READER_ALIAS),
    "domain_over_a_reader_alias_in_pg_catalog": (READER_RAISER, READER_ALIAS_IN_PG_CATALOG, DOMAIN_OVER_THAT_ALIAS),
    "parsed_body_under_a_wrappers_text": (READER_RAISER, PARSED_BODY_UNDER_A_WRAPPERS_TEXT),
}


@pytest.fixture(scope="module")
def worlds():
    server = server_dsn()
    made: dict[str, World] = {}
    try:
        for name, (ddl, by_superuser, *then) in WORLDS.items():
            made[name] = World(server, ddl, by_superuser, *then)
        yield made
    finally:
        for world in made.values():
            world.drop()


def _decided(world: World, path: str, sql: str):
    adapter = world.native() if path == "native" else world.superset()
    return decide(sql, VISIBLE, adapter=adapter, dialect="postgres", target="postgres", policy=AccessPolicy())


def _write_decided(world: World, sql: str):
    return decide_write(sql, VISIBLE, GrantSet(frozenset({"t"}), writable=frozenset({"t"})), policy=AccessPolicy(),
                        adapter=world.native(), dialect="postgres", target="postgres", writes_enabled=True)


def _refused(verdict, code: RefusalCode, *, subject: str | None = None) -> None:
    assert isinstance(verdict, Refusal), verdict
    assert verdict.code == code, verdict
    if subject is not None:
        assert verdict.subject == subject, verdict


def _shows(rows, value) -> bool:
    return any(str(value) in str(row) for row in rows)


PATHS = ["native", "superset"]


# --- the routes, each shown to return the hidden value, then refused ------------------------------------------------


@pytest.mark.parametrize("path", PATHS)
@pytest.mark.parametrize("sql,subject,ran", [
    # a name sqlglot models and PostgreSQL's core lacks, security invoker
    ("SELECT levenshtein(name, 'b') FROM t", "levenshtein", [(SECRET,)]),
    ("SELECT soundex(name) FROM t", "soundex", [(SECRET,)]),  # the same, security definer
    # a predicate on the value: the row comes back exactly when the hidden value matches
    ("SELECT id FROM t WHERE levenshtein(name, 'b') LIKE 'HIDDEN%'", "levenshtein", [(1,)]),
])
def test_a_call_naming_a_user_function_is_refused_by_name(worlds, path, sql, subject, ran):
    world = worlds["functions"]
    assert world.run(sql) == ran
    _refused(_decided(world, path, sql), RefusalCode.UNMODELLED_CALL, subject=subject)


@pytest.mark.parametrize("path", PATHS)
def test_a_user_overload_of_a_core_name_refuses_the_source(worlds, path):
    """`length(id)` runs the user's `length(integer)`: PostgreSQL prefers no builtin, so the call a statement writes
    for one can reach a user's function, and a source defining one under a builtin's name answers nothing."""
    world = worlds["functions_and_overload"]
    assert _shows(world.run("SELECT length(id) FROM t"), SECRET)
    for sql in ("SELECT length(id) FROM t", "SELECT id FROM t"):
        _refused(_decided(world, path, sql), RefusalCode.UNRESOLVABLE_CALLS, subject="length")


@pytest.mark.parametrize("path", PATHS)
@pytest.mark.parametrize("sql", ["SELECT id + 1.5 FROM t", "SELECT id FROM t WHERE id + 1.5 = 'x'", "SELECT id FROM t"])
def test_a_user_operator_on_the_search_path_refuses_the_source(worlds, path, sql):
    world = worlds["operator"]
    assert _shows(world.run("SELECT id + 1.5 FROM t"), SECRET)
    _refused(_decided(world, path, sql), RefusalCode.UNRESOLVABLE_CALLS,
             subject="operator public.+ (integer, numeric)")


@pytest.mark.parametrize("path", PATHS)
def test_an_operator_named_with_another_schema_is_refused(worlds, path):
    """Off the search path, `id + 1.5` runs `pg_catalog`'s operator, and the source answers it; `OPERATOR(other.+)`
    runs the user's, and is refused."""
    world = worlds["other_operator"]
    assert _shows(world.run("SELECT id OPERATOR(other.+) 1.5 FROM t"), SECRET)
    _refused(_decided(world, path, "SELECT id OPERATOR(other.+) 1.5 FROM t"), RefusalCode.UNMODELLED_CALL,
             subject="other.+")
    approved = _decided(world, path, "SELECT id + 1.5 FROM t")
    assert isinstance(approved, Approved), approved
    assert [str(value) for (value,) in world.run(approved.target_sql)] == ["2.5"]


@pytest.mark.parametrize("path", PATHS)
@pytest.mark.parametrize("sql", ["SELECT CAST(status AS integer) FROM t", "SELECT status + 0 FROM t",
                                 "SELECT id FROM t"])
def test_a_user_cast_refuses_the_source(worlds, path, sql):
    world = worlds["cast"]
    assert _shows(world.run("SELECT CAST(status AS integer) FROM t"), SALARY)
    assert _shows(world.run("SELECT status + 0 FROM t"), SALARY)  # implicit: no cast written at all
    _refused(_decided(world, path, sql), RefusalCode.UNRESOLVABLE_CALLS, subject="cast from mood to integer")


@pytest.mark.parametrize("sql,subject,code", [
    ("UPDATE t SET name = levenshtein('a', 'b') WHERE id = 1", "levenshtein", RefusalCode.UNMODELLED_CALL),
    ("UPDATE t SET name = soundex('a') WHERE id = 1", "soundex", RefusalCode.UNMODELLED_CALL),
    ("INSERT INTO t (id, name, amount) VALUES (2, levenshtein('a', 'b'), 0)", "levenshtein",
     RefusalCode.UNMODELLED_CALL),
])
def test_a_write_storing_what_a_user_function_read_is_refused_on_the_direct_adapter(worlds, sql, subject, code):
    world = worlds["functions"]
    _refused(_write_decided(world, sql), code, subject=subject)


@pytest.mark.parametrize("world_name,sql,subject", [
    ("functions_and_overload", "UPDATE t SET name = length(amount) WHERE id = 1", "length"),
    ("operator", "UPDATE t SET name = amount + 1.5 WHERE id = 1", "operator public.+ (integer, numeric)"),
    ("cast", "UPDATE t SET amount = status + 0 WHERE id = 1", "cast from mood to integer"),
])
def test_a_write_on_a_source_running_user_code_unnamed_is_refused_on_the_direct_adapter(worlds, world_name, sql,
                                                                                         subject):
    _refused(_write_decided(worlds[world_name], sql), RefusalCode.UNRESOLVABLE_CALLS, subject=subject)


# --- what still answers --------------------------------------------------------------------------------------------


CORE = [
    ("SELECT id + 1 FROM t", [(2,)]),
    ("SELECT CAST(id AS text) FROM t", [("1",)]),
    ("SELECT id::text FROM t", [("1",)]),
    ("SELECT CAST(day AS date) FROM t", None),
    ("SELECT length(name) FROM t", [(1,)]),
    ("SELECT name FROM t WHERE name LIKE 'a%' ORDER BY name", [("a",)]),
    ("SELECT id OPERATOR(pg_catalog.+) 1 FROM t", [(2,)]),
]


@pytest.mark.parametrize("path", PATHS)
@pytest.mark.parametrize("world_name", ["clean", "extensions"])
@pytest.mark.parametrize("sql,rows", CORE)
def test_core_operators_and_casts_are_unchanged(worlds, path, world_name, sql, rows):
    """A source with no object of a user's, and one with trusted extensions an ordinary role installed, whose
    operators, functions and types the bootstrap superuser owns: core operators and casts answer, and run."""
    world = worlds[world_name]
    verdict = _decided(world, path, sql)
    assert isinstance(verdict, Approved), verdict
    ran = world.run(verdict.target_sql)
    assert ran == rows if rows is not None else len(ran) == 1


@pytest.mark.parametrize("path", PATHS)
@pytest.mark.parametrize("sql", ["SELECT name % 'b' FROM t", "SELECT h -> 'a' FROM t"])
def test_a_trusted_extensions_operators_answer(worlds, path, sql):
    """`pg_trgm`'s `%` and `hstore`'s `->`, installed by an ordinary role: the bootstrap superuser's, so trusted."""
    world = worlds["extensions"]
    verdict = _decided(world, path, sql)
    assert isinstance(verdict, Approved), verdict
    assert len(world.run(verdict.target_sql)) == 1


@pytest.mark.parametrize("path", PATHS)
def test_a_trusted_extensions_functions_keep_the_rule_for_named_calls(worlds, path):
    """A function is decided by its name, whoever made it: `similarity` is `pg_trgm`'s, defined by the source."""
    _refused(_decided(worlds["extensions"], path, "SELECT similarity(name, 'b') FROM t"), RefusalCode.UNMODELLED_CALL,
             subject="similarity")


@pytest.mark.parametrize("path", PATHS)
def test_an_operator_a_superuser_made_over_compiled_code_is_trusted(worlds, path):
    """A `+ (text, text)` made by a superuser over an internal function of its own: trusted, and run. The same operator
    an ordinary role made over `pg_catalog`'s `textcat` is refused (`ordinary_operator_over_a_builtin`)."""
    world = worlds["superuser_operator"]
    verdict = _decided(world, path, "SELECT name + 'b' FROM t")
    assert isinstance(verdict, Approved), verdict
    assert world.run(verdict.target_sql) == [("ab",)]


@pytest.mark.parametrize("path", PATHS)
def test_citext_refuses_the_source_as_before(worlds, path):
    """`citext` overloads core names (`max`, `replace`, ...) in the configured schema, so a call written for one may
    reach it: the source answers nothing. Superset mode refused it already; the direct adapter now does too."""
    verdict = _decided(worlds["citext"], path, "SELECT id FROM t")
    _refused(verdict, RefusalCode.UNRESOLVABLE_CALLS)
    assert verdict.subject in ("max", "min", "replace", "regexp_match", "regexp_matches", "regexp_replace",
                               "regexp_split_to_array", "regexp_split_to_table", "split_part", "strpos",
                               "translate", "texticlike", "texticnlike", "texticregexeq", "texticregexne"), verdict


@pytest.mark.parametrize("path", PATHS)
def test_an_ordinary_roles_inout_cast_refuses_the_source(worlds, path):
    """A cast an ordinary role made runs no function of its own here, `WITH INOUT`; it is still that role's, and the
    rule does not read what a cast runs, so the source answers nothing."""
    _refused(_decided(worlds["inout_cast"], path, "SELECT id FROM t"), RefusalCode.UNRESOLVABLE_CALLS,
             subject="cast from mood to text")


@pytest.mark.parametrize("path", PATHS)
@pytest.mark.parametrize("world_name,code", [
    ("clean", []),
    ("extensions", []),  # its domain's check runs pg_catalog's `>` alone
    ("citext", []),
    ("functions", []),
    ("superuser_operator", []),  # internal, a superuser's
    ("operator", ["operator public.+ (integer, numeric)"]),
    ("other_operator", []),  # off the search path: `OPERATOR(other.+)` is refused instead
    ("cast", ["cast from mood to integer"]),
    # a cast is the ordinary role's where it owns either type
    ("inout_cast", ["cast from mood to text", "cast from text to mood"]),
    # an operator is its maker's, whatever it runs
    ("ordinary_operator_over_a_builtin", ["operator public.+ (text, text)"]),
    # and a superuser's is trusted only where every function it runs is a superuser's too
    ("superuser_over_users_code", ["cast from text to integer", "operator public.+ (integer, numeric)"]),
    # and written in C or internal: a text body looks names up as it runs
    ("superusers_wrapper", ["operator public.+ (integer, numeric)"]),
    # a domain whose check runs a function, or an operator's function, that is not trusted
    ("domain", ["domain dom", "domain dom_op"]),
    # functions named to take a call of the inventory's own statements change nothing they answer
    ("hijack", []),
    # a pre-parsed body is not trusted, and so neither is what is bound to it
    ("preparsed_over_users_helper", ["operator public.+ (integer, numeric)"]),
    ("preparsed_then_helper_replaced", ["operator public.+ (integer, numeric)"]),
    ("preparsed_over_text_body", ["operator public.+ (integer, numeric)"]),
    ("preparsed_over_plpgsql", ["operator public.+ (integer, numeric)"]),
    ("preparsed_cast_over_users_helper", ["cast from su_text to integer"]),
    ("preparsed_domain_check_over_users_helper", ["domain dom_pp"]),
    ("preparsed_cycle_over_users_helper", ["operator public.+ (integer, numeric)"]),
    ("preparsed_over_operator_over_users_helper", ["operator public.+ (integer, numeric)"]),
    ("negator_filled_by_the_maker", ["operator public.+ (integer, numeric)"]),
    ("makers_commutator", ["operator public.< (numeric, integer)"]),
    ("makers_negator", ["operator public.< (numeric, integer)"]),
    ("makers_operator_with_a_shell_negator", ["operator public.+ (integer, numeric)"]),
    ("aggregate_over_pg_catalog", ["operator public.+ (integer, numeric)"]),
    ("aggregate_over_makers_state_function", ["operator public.+ (integer, numeric)"]),
    ("aggregate_over_a_text_body", ["operator public.+ (integer, numeric)"]),
    ("body_reading_makers_view", ["operator public.+ (integer, numeric)"]),
    ("body_counting_a_table_with_a_policy", ["operator public.+ (integer, numeric)"]),
    ("internal_function_with_makers_default", ["operator public.+ (integer, numeric)"]),
    # a body written in SQL is not trusted, parsed when it was made or not, whatever it reaches
    ("preparsed_two_levels_over_pg_catalog", ["operator public.+ (integer, numeric)"]),
    ("preparsed_three_levels_over_pg_catalog", ["operator public.+ (integer, numeric)"]),
    ("preparsed_cycle_over_pg_catalog", ["operator public.+ (integer, numeric)"]),
    ("preparsed_enum_io", ["operator public.+ (integer, numeric)"]),
    ("superusers_preparsed_constant", ["operator public.+ (integer, numeric)"]),
    ("preparsed_over_query_to_xml", ["operator public.+ (integer, numeric)"]),
    ("preparsed_over_table_to_xml", ["operator public.+ (integer, numeric)"]),
    ("preparsed_over_ts_stat", ["operator public.+ (integer, numeric)"]),
    # compiled code a superuser made, through argument defaults and a cycle of negators: trusted
    ("trusted_extensions", []),
    ("internal_three_levels", []),
    ("superusers_negator_pair", []),
    ("makers_enum_column", []),  # PostgreSQL's own input and output run for it
    # the cycle, one of its operators over the maker's function: both, and the read ends
    ("negator_pair_over_makers_function", ["operator public.<< (text, text)", "operator public.>> (text, text)"]),
    # an estimator a superuser gave the maker is the maker's, whatever it runs
    ("estimator_given_to_the_maker", ["operator public.<< (text, text)"]),
    # what a superuser added to pg_catalog after initdb is read as anything else is
    ("preparsed_in_pg_catalog", ["operator public.+ (integer, numeric)"]),
    ("function_in_pg_catalog_under_an_operator", ["operator public.+ (integer, numeric)"]),
    ("operator_in_pg_catalog", ["operator pg_catalog.+ (integer, numeric)"]),
    ("length_in_pg_catalog", []),  # a function, reached by its name
    ("name_in_pg_catalog", []),
    # an operator family holding the maker's support function, one initdb made included
    ("makers_comparison_in_an_operator_class", ["operator family public.su_ops (btree)"]),
    ("makers_comparison_in_the_enums_default_class", ["operator family public.mood_ops (btree)"]),
    ("makers_comparison_added_to_integer_ops", ["operator family pg_catalog.integer_ops (btree)"]),
    # a type whose own function is the maker's
    ("makers_subtype_diff", ["type su_range"]),
    ("makers_subtype_diff_notice", ["type su_range"]),
    ("type_output_given_to_the_maker", ["type su_txt"]),
    # compiled code over a sequence, over the maker's operator, two levels over the maker's function; a family holding
    # the maker's operator; an aggregate behind an operator
    ("internal_function_with_a_sequence_default", ["operator public.+ (text, bigint)"]),
    ("internal_function_with_makers_operator_in_its_default", ["operator public.+ (text, integer)"]),
    ("internal_two_levels_over_makers_default", ["operator public.+ (text, integer)"]),
    ("makers_operator_in_a_superusers_family", ["operator family public.su_ops2 (btree)"]),
    ("aggregate_behind_an_operator", ["operator public.!!! (-, integer)"]),
    # a superuser's operator over PostgreSQL's own function, its commutator the maker's
    ("makers_commutator_of_a_compiled_operator", ["operator public.<< (text, text)"]),
    # PostgreSQL's own functions that run a statement given as text or read a named relation
    ("domain_over_query_to_xml", ["domain dq"]),
    ("domain_over_table_to_xml", ["domain dv"]),
    ("domain_over_ts_rewrite", ["domain dts"]),
    ("domain_copying_the_hidden_value", ["domain dq2"]),
    ("domain_over_an_internal_function_with_a_reader_default", ["domain dqd"]),
    ("superusers_operator_over_ts_rewrite", ["operator public.+ (tsquery, text)"]),
    ("superusers_operator_over_ts_stat", ["operator public.+ (text, text)"]),
    # a type's send function (initdb's int4, and so the domain over it) and typmod input function, the maker's
    ("int4_sent_by_the_maker", ["type information_schema.cardinal_number", "type integer"]),
    ("superusers_type_with_the_makers_typmod_in", ["type su_tm", "type su_tm[]"]),
    # exact wrappers of a trusted operator: trusted; and every near miss of the shape
    ("operator_wrappers", []),
    ("wrapper_near_misses", NEAR_MISS_OPERATORS),
])
def test_the_operators_casts_and_domains_this_engine_does_not_trust(worlds, path, world_name, code):
    world = worlds[world_name]
    adapter = world.native() if path == "native" else world.superset()
    assert sorted(adapter.unnamed_user_code()) == code


@pytest.mark.parametrize("path", PATHS)
def test_a_superuser_operator_over_an_ordinary_roles_function_refuses_the_source(worlds, path):
    world = worlds["superuser_over_users_code"]
    assert _shows(world.run("SELECT id + 1.5 FROM t"), SECRET)
    _refused(_decided(world, path, "SELECT id FROM t"), RefusalCode.UNRESOLVABLE_CALLS,
             subject="cast from text to integer")


@pytest.mark.parametrize("path", PATHS)
def test_a_superusers_operator_over_a_text_body_function_refuses_the_source(worlds, path):
    """The superuser's `plus_wrap` runs `helper($1)` as text, so PostgreSQL finds `helper` on the caller's search path
    as the operator runs: the ordinary role's, reading `hidden`."""
    world = worlds["superusers_wrapper"]
    assert _shows(world.run("SELECT id + 1.5 FROM t"), SECRET)
    for sql in ("SELECT id + 1.5 FROM t", "SELECT id FROM t"):
        _refused(_decided(world, path, sql), RefusalCode.UNRESOLVABLE_CALLS,
                 subject="operator public.+ (integer, numeric)")


@pytest.mark.parametrize("path", PATHS)
@pytest.mark.parametrize("sql", ["SELECT CAST(id AS dom) FROM t", "SELECT id::dom FROM t", "SELECT id FROM t"])
def test_a_domain_whose_check_runs_an_ordinary_roles_code_refuses_the_source(worlds, path, sql):
    world = worlds["domain"]
    with pytest.raises(psycopg.errors.RaiseException, match=SECRET):
        world.run("SELECT CAST(id AS dom) FROM t")  # the check ran, and its error carries the value
    _refused(_decided(world, path, sql), RefusalCode.UNRESOLVABLE_CALLS, subject="domain dom")


@pytest.mark.parametrize("sql", ["INSERT INTO t (id, name, amount) VALUES (9, 'z', 0)",
                                 "UPDATE t SET amount = CAST(amount AS dom) WHERE id = 1"])
def test_a_write_on_a_source_with_such_a_domain_is_refused_on_the_direct_adapter(worlds, sql):
    _refused(_write_decided(worlds["domain"], sql), RefusalCode.UNRESOLVABLE_CALLS, subject="domain dom")


@pytest.mark.parametrize("path", PATHS)
def test_functions_named_to_take_the_inventorys_own_calls_change_nothing_it_answers(worlds, path):
    """`public.left(name, integer)` and `public.lower(name)` are exact matches for calls the inventory's statements
    would make unqualified: read through them, the statements listed none of the role's functions. They name every
    function with `pg_catalog`, so the source's functions are listed, and the call of one is refused by name."""
    world = worlds["hijack"]
    adapter = world.native() if path == "native" else world.superset()
    assert {"left", "lower", "levenshtein"} <= set(adapter.user_functions())
    assert _shows(world.run("SELECT levenshtein(name, 'b') FROM t"), SECRET)
    verdict = _decided(world, path, "SELECT levenshtein(name, 'b') FROM t")
    assert isinstance(verdict, Refusal), verdict  # by the whole-source rule: `left` and `lower` are builtins' names


def test_functions_named_to_take_the_catalogues_own_calls_change_nothing_it_reads(worlds):
    """The declared keys, read through Superset mode and through the DuckDB attachment, and the DuckDB attachment's
    write targets, each read on a database holding exact matches for calls those reads would make unqualified."""
    from mnemiq.adapters.duckdb import DuckDBAdapter, postgres_target_facts

    world = worlds["catalogue_hijack"]
    key = [("child", "parent_id", "parent", "id", "child_parent_fk")]
    assert world.superset().foreign_keys() == key
    attached = DuckDBAdapter.postgres(world.as_reader, schema="src")
    assert attached.foreign_keys() == key
    with attached._cursor() as cursor:
        facts = postgres_target_facts(cursor, attached._catalog, "public", ["t", "child"])
    assert sorted(facts) == ["child", "t"] and {fact.kind.value for fact in facts.values()} == {"ordinary table"}


@pytest.mark.parametrize("path", PATHS)
@pytest.mark.parametrize("world_name,sql,subject,shows", [
    ("preparsed_over_users_helper", "SELECT id + 1.5 FROM t", "operator public.+ (integer, numeric)", SECRET),
    ("preparsed_then_helper_replaced", "SELECT id + 1.5 FROM t", "operator public.+ (integer, numeric)", SECRET),
    ("preparsed_over_text_body", "SELECT id + 1.5 FROM t", "operator public.+ (integer, numeric)", SECRET),
    ("preparsed_over_plpgsql", "SELECT id + 1.5 FROM t", "operator public.+ (integer, numeric)", SECRET),
    ("preparsed_cast_over_users_helper", "SELECT CAST(CAST(name AS su_text) AS integer) FROM t WHERE name = 'a'",
     "cast from su_text to integer", None),
    ("preparsed_domain_check_over_users_helper", "SELECT CAST(id AS dom_pp) FROM t", "domain dom_pp", None),
    ("preparsed_cycle_over_users_helper", "SELECT id + 1.5 FROM t", "operator public.+ (integer, numeric)", None),
    ("preparsed_over_operator_over_users_helper", "SELECT id + 1.5 FROM t", "operator public.+ (integer, numeric)",
     None),
])
def test_a_pre_parsed_body_bound_to_code_a_superuser_did_not_make_refuses_the_source(worlds, path, world_name, sql,
                                                                                     subject, shows):
    """A body parsed when it was made is bound by oid to what it named then: a function a role other than a superuser
    owns, or a superuser's whose own body is text or PL/pgSQL. Each, and the body itself, is not trusted."""
    world = worlds[world_name]
    if shows is not None:
        assert _shows(world.run(sql), shows)
    for statement in (sql, "SELECT id FROM t"):
        _refused(_decided(world, path, statement), RefusalCode.UNRESOLVABLE_CALLS, subject=subject)


def test_a_write_on_a_source_with_a_pre_parsed_domain_check_is_refused_on_the_direct_adapter(worlds):
    world = worlds["preparsed_domain_check_over_users_helper"]
    with pytest.raises(psycopg.errors.RaiseException, match=SECRET):
        world.run("SELECT CAST(id AS dom_pp) FROM t")
    _refused(_write_decided(world, "INSERT INTO t (id, name, amount) VALUES (9, 'z', 0)"),
             RefusalCode.UNRESOLVABLE_CALLS, subject="domain dom_pp")


def _runs_the_hidden_value(world: World, sql: str) -> bool:
    """Whether `sql`, run as the reader, returns the hidden value or fails with it in the error."""
    try:
        return _shows(world.run(sql), SECRET)
    except psycopg.Error as exc:
        return SECRET in str(exc)


@pytest.mark.parametrize("path", PATHS)
@pytest.mark.parametrize("world_name,sql,subject", [
    ("negator_filled_by_the_maker", "SELECT id + 1.5 FROM t", "operator public.+ (integer, numeric)"),
    ("makers_commutator", "SELECT id FROM t WHERE 1.5 < id", "operator public.< (numeric, integer)"),
    ("makers_negator", "SELECT id FROM t WHERE NOT (1.5 < id)", "operator public.< (numeric, integer)"),
    ("aggregate_over_makers_state_function", "SELECT id + 1.5 FROM t", "operator public.+ (integer, numeric)"),
    ("aggregate_over_a_text_body", "SELECT id + 1.5 FROM t", "operator public.+ (integer, numeric)"),
    ("body_reading_makers_view", "SELECT id + 1.5 FROM t", "operator public.+ (integer, numeric)"),
    ("body_counting_a_table_with_a_policy", "SELECT id + 1.5 FROM t", "operator public.+ (integer, numeric)"),
    ("internal_function_with_makers_default", "SELECT id + 1.5 FROM t", "operator public.+ (integer, numeric)"),
])
def test_what_an_operator_or_a_body_depends_on_refuses_the_source(worlds, path, world_name, sql, subject):
    """A negator and a commutator the planner may put in an operator's place, an aggregate's state function, a relation
    a body reads (its rules and row policies run), and an internal function's argument default: each runs, and each
    refuses the source."""
    world = worlds[world_name]
    assert _runs_the_hidden_value(world, sql)
    for statement in (sql, "SELECT id FROM t"):
        _refused(_decided(world, path, statement), RefusalCode.UNRESOLVABLE_CALLS, subject=subject)


@pytest.mark.parametrize("path", PATHS)
@pytest.mark.parametrize("world_name", ["makers_operator_with_a_shell_negator", "aggregate_over_pg_catalog"])
def test_a_role_owned_operator_or_an_aggregate_outside_pg_catalog_refuses_whatever_it_runs(worlds, path, world_name):
    """Neither runs anything of a role's yet: the maker's operator is pg_catalog's int4eq, its negator an unfilled shell,
    and the superuser's aggregate sums with int4pl. Each is refused all the same: the maker may fill its shell, and an
    aggregate's own functions run where it is called."""
    for statement in ("SELECT id + 1.5 FROM t", "SELECT id FROM t"):
        _refused(_decided(worlds[world_name], path, statement), RefusalCode.UNRESOLVABLE_CALLS,
                 subject="operator public.+ (integer, numeric)")


@pytest.mark.parametrize("path", PATHS)
@pytest.mark.parametrize("world_name,answer", [
    ("preparsed_two_levels_over_pg_catalog", 42), ("preparsed_three_levels_over_pg_catalog", 42),
    ("preparsed_cycle_over_pg_catalog", 42), ("preparsed_enum_io", "a"), ("superusers_preparsed_constant", 42),
])
def test_a_body_written_in_sql_is_not_trusted_whatever_it_reaches(worlds, path, world_name, answer):
    """A superuser's function behind an operator, its body parsed when it was made and reaching only PostgreSQL's own
    functions, or a constant: refused all the same. Such a body can run any statement it is given, through a function
    of PostgreSQL's own (`preparsed_over_query_to_xml` below), so only compiled code is trusted."""
    world = worlds[world_name]
    assert world.run("SELECT id + 1.5 FROM t") == [(answer,)]
    for statement in ("SELECT id + 1.5 FROM t", "SELECT id FROM t"):
        _refused(_decided(world, path, statement), RefusalCode.UNRESOLVABLE_CALLS,
                 subject="operator public.+ (integer, numeric)")


@pytest.mark.parametrize("path", PATHS)
@pytest.mark.parametrize("world_name,sql,rows", [
    ("internal_three_levels", "SELECT name + 1 FROM t", [(1,)]),  # `textlen('a')`, its defaults left unused
    ("superusers_negator_pair", "SELECT id FROM t WHERE NOT (name << 'b')", []),
    ("makers_enum_column", "SELECT id, status FROM t", [(1, "ok")]),
])
def test_compiled_code_a_superuser_made_is_trusted(worlds, path, world_name, sql, rows):
    """Internal functions a superuser made, depending on one another through argument defaults three levels deep; a
    superuser's operators over PostgreSQL's own functions, each the other's negator; an enum the maker made, whose input
    and output are PostgreSQL's own: each trusted, the source answering, and the statement run."""
    world = worlds[world_name]
    verdict = _decided(world, path, sql)
    assert isinstance(verdict, Approved), verdict
    assert world.run(verdict.target_sql) == rows


def _notices(world: World, sql: str) -> list[str]:
    """The notices `sql`, run as the reader, sends the reader's session."""
    seen: list[str] = []
    with psycopg.connect(world.as_reader, autocommit=True) as con:
        con.add_notice_handler(lambda diagnostic: seen.append(diagnostic.message_primary or ""))
        con.execute(sql).fetchall()
    return seen


@pytest.mark.parametrize("path", PATHS)
@pytest.mark.parametrize("world_name,sql,subject,shows", [
    # what a superuser added to pg_catalog after initdb
    ("preparsed_in_pg_catalog", "SELECT id + 1.5 FROM t", "operator public.+ (integer, numeric)", SECRET),
    ("function_in_pg_catalog_under_an_operator", "SELECT id + 1.5 FROM t", "operator public.+ (integer, numeric)",
     SECRET),
    ("operator_in_pg_catalog", "SELECT id + 1.5 FROM t", "operator pg_catalog.+ (integer, numeric)", SECRET),
    # a pre-parsed body running SQL text through PostgreSQL's own functions
    ("preparsed_over_query_to_xml", "SELECT id + 1.5 FROM t", "operator public.+ (integer, numeric)", SECRET),
    ("preparsed_over_table_to_xml", "SELECT id + 1.5 FROM t", "operator public.+ (integer, numeric)", SECRET),
    ("preparsed_over_ts_stat", "SELECT id + 1.5 FROM t", "operator public.+ (integer, numeric)", "hidden-ssn"),
    # an operator family's support function: `ORDER BY ... USING` its operator, and a plain sort of the enum
    ("makers_comparison_in_an_operator_class",
     "SELECT x FROM (VALUES (3), (1), (2)) AS v(x) ORDER BY x USING OPERATOR(public.<<<)",
     "operator family public.su_ops (btree)", SECRET),
    ("makers_comparison_in_the_enums_default_class", "SELECT id, status FROM t ORDER BY status",
     "operator family public.mood_ops (btree)", SECRET),
    # a type's own function, run as the planner estimates a range operator
    ("makers_subtype_diff", "SELECT id FROM t WHERE h && '[1,5)'", "type su_range", SECRET),
    # a compiled operator's commutator, run as the planner estimates it
    ("makers_commutator_of_a_compiled_operator", "SELECT id FROM t WHERE 'n5' << name",
     "operator public.<< (text, text)", SECRET),
    # a domain's check running a statement through PostgreSQL's own functions, directly or through an internal
    # function's argument default
    ("domain_over_query_to_xml", "SELECT CAST(id AS dq) FROM t", "domain dq", SECRET),
    ("domain_over_table_to_xml", "SELECT CAST(id AS dv) FROM t", "domain dv", SECRET),
    ("domain_over_ts_rewrite", "SELECT CAST(id AS dts) FROM t", "domain dts", SECRET),
    ("domain_over_an_internal_function_with_a_reader_default", "SELECT CAST(id AS dqd) FROM t", "domain dqd", SECRET),
    # a superuser's operator over them, running the statement's own literal
    ("superusers_operator_over_ts_rewrite",
     "SELECT CAST('a' AS tsquery) + CAST('SELECT pg_catalog.to_tsquery(''simple'', ''a''), "
     "pg_catalog.plainto_tsquery(''simple'', secret) FROM public.hidden' AS text) FROM t",
     "operator public.+ (tsquery, text)", "hidden-ssn"),
    ("superusers_operator_over_ts_stat",
     "SELECT CAST('SELECT pg_catalog.to_tsvector(secret) FROM public.hidden' AS text) + CAST('abcd' AS text) FROM t",
     "operator public.+ (text, text)", "hidden-ssn"),
])
def test_code_reached_through_pg_catalog_a_body_a_family_or_a_type_refuses_the_source(worlds, path, world_name, sql,
                                                                                      subject, shows):
    """Each runs the maker's code for a statement that names none of it, and returns the hidden value or fails with it
    in the error; each refuses the source."""
    world = worlds[world_name]
    try:
        assert _shows(world.run(sql), shows)
    except psycopg.Error as exc:
        assert shows in str(exc)
    for statement in (sql, "SELECT id FROM t"):
        if "USING" in statement:
            continue  # a sort by an operator this engine's parser does not read: decided below by the source alone
        _refused(_decided(world, path, statement), RefusalCode.UNRESOLVABLE_CALLS, subject=subject)


@pytest.mark.parametrize("path", PATHS)
def test_a_type_whose_function_sends_the_hidden_value_as_a_notice_refuses_the_source(worlds, path):
    """The maker's distance function sends the hidden value to the reader's session as a notice, and the statement
    answers: a direct adapter's EXPLAIN succeeds where the raising one failed."""
    world = worlds["makers_subtype_diff_notice"]
    assert any(SECRET in notice for notice in _notices(world, "SELECT id FROM t WHERE h && '[1,5)'"))
    for statement in ("SELECT id FROM t WHERE h && '[1,5)'", "SELECT id FROM t"):
        _refused(_decided(world, path, statement), RefusalCode.UNRESOLVABLE_CALLS, subject="type su_range")


@pytest.mark.parametrize("path", PATHS)
@pytest.mark.parametrize("world_name,subject", [
    ("makers_comparison_added_to_integer_ops", "operator family pg_catalog.integer_ops (btree)"),
    ("negator_pair_over_makers_function", "operator public.<< (text, text)"),
    ("estimator_given_to_the_maker", "operator public.<< (text, text)"),
    ("type_output_given_to_the_maker", "type su_txt"),
    ("internal_function_with_a_sequence_default", "operator public.+ (text, bigint)"),
    ("internal_function_with_makers_operator_in_its_default", "operator public.+ (text, integer)"),
    ("internal_two_levels_over_makers_default", "operator public.+ (text, integer)"),
    ("makers_operator_in_a_superusers_family", "operator family public.su_ops2 (btree)"),
    ("aggregate_behind_an_operator", "operator public.!!! (-, integer)"),
    ("int4_sent_by_the_maker", "type information_schema.cardinal_number"),
    ("superusers_type_with_the_makers_typmod_in", "type su_tm"),
    ("wrapper_near_misses", NEAR_MISS_OPERATORS[0]),
])
def test_compiled_code_over_what_is_not_trusted_refuses_the_source(worlds, path, world_name, subject):
    """The maker's function added to a family `initdb` made; a cycle of a superuser's negators, one over the maker's
    function; an internal estimator and a type's internal output function a superuser gave the maker, which it owns
    though it cannot change them; internal functions over a sequence, over the maker's operator, and two levels over
    the maker's function, each through an argument default; a superuser's family holding the maker's operator; and an
    aggregate behind an operator. Each refuses every statement."""
    _refused(_decided(worlds[world_name], path, "SELECT id FROM t"), RefusalCode.UNRESOLVABLE_CALLS, subject=subject)


def test_the_direct_adapter_reads_unnamed_code_with_jit_off_and_leaves_the_session_as_it_was(worlds, monkeypatch):
    """The unnamed-code read runs in a transaction of its own with `SET LOCAL jit = off`: compiling a catalogue read
    costs more than it saves, and the session's own setting is back after."""
    from mnemiq.adapters import pg

    adapter = worlds["clean"].native()
    statement = pg._INVENTORY["unnamed_user_code"]
    monkeypatch.setitem(pg._INVENTORY, "unnamed_user_code", statement._replace(
        select="SELECT pg_catalog.current_setting('jit'), 'kind', 1 WHERE TRUE", key=("1",)))
    assert adapter.unnamed_user_code() == ["off"]
    assert adapter.execute("SELECT pg_catalog.current_setting('jit')") == [("on",)]


def test_superset_modes_unnamed_code_read_plans_under_jit_above_cost_on_a_large_catalogue():
    """Superset mode cannot set `jit`, so its statement is shaped to plan under `jit_above_cost` (100,000 by default),
    where PostgreSQL compiles nothing: on a catalogue of 5,000 PL/pgSQL and SQL functions and 600 operators in 60
    schemas over them, it plans at a small part of that."""
    from mnemiq.superset.pg_catalog import PostgresCatalogue

    world = World(server_dsn())
    try:
        with psycopg.connect(world.dsn, autocommit=True) as con:
            con.execute("""DO $$ BEGIN
              FOR i IN 1..4000 LOOP
                EXECUTE pg_catalog.format('CREATE FUNCTION public.t%s(integer) RETURNS integer LANGUAGE plpgsql
                  AS $b$ BEGIN RETURN $1; END $b$', i);
              END LOOP;
              FOR c IN 1..1000 LOOP
                EXECUTE pg_catalog.format('CREATE FUNCTION public.p%s(integer, numeric) RETURNS integer LANGUAGE sql
                  RETURN public.t%s($1)', c, c);
              END LOOP;
              FOR o IN 1..600 LOOP
                EXECUTE pg_catalog.format('CREATE SCHEMA IF NOT EXISTS s%s', o % 60);
                EXECUTE pg_catalog.format('CREATE OPERATOR s%s.##%s (LEFTARG = integer, RIGHTARG = numeric,
                  FUNCTION = public.p%s)', o % 60, repeat('#', o / 60), o);
              END LOOP;
            END $$""")
            con.execute("ANALYZE")
            (limit,) = con.execute("SELECT pg_catalog.current_setting('jit_above_cost')").fetchone()
            first_page = PostgresCatalogue(lambda sql: [], "public").statement("unnamed_user_code") + " LIMIT 500"
            (plan,) = con.execute("EXPLAIN (FORMAT JSON) " + first_page).fetchone()
        cost = plan[0]["Plan"]["Total Cost"]
        assert cost < float(limit) / 4, (cost, limit)
    finally:
        world.drop()


@pytest.mark.parametrize("path", PATHS)
def test_a_domain_check_copying_the_hidden_value_through_query_to_xml_refuses_the_source(worlds, path):
    """Nothing raises: the check runs query_to_xml over the maker's function, which copies the hidden value into a table
    the maker reads, and the cast answers as any other."""
    world = worlds["domain_copying_the_hidden_value"]
    assert world.run("SELECT CAST(id AS dq2) FROM t") == [(1,)]
    with psycopg.connect(world.as_maker, autocommit=True) as con:
        assert _shows(con.execute("SELECT v FROM public.loot").fetchall(), SECRET)
    for statement in ("SELECT CAST(id AS dq2) FROM t", "SELECT id FROM t"):
        _refused(_decided(world, path, statement), RefusalCode.UNRESOLVABLE_CALLS, subject="domain dq2")


@pytest.mark.parametrize("sql", ["UPDATE t SET status = 1 WHERE id = 1",
                                 "INSERT INTO t (id, name, amount, status) VALUES (7, 'q', 1, 7)"])
def test_a_write_to_a_column_whose_domain_check_runs_a_statement_is_refused_on_the_direct_adapter(worlds, sql):
    world = worlds["domain_over_query_to_xml"]
    assert _runs_the_hidden_value(world, sql)
    _refused(_write_decided(world, sql), RefusalCode.UNRESOLVABLE_CALLS, subject="domain dq")


@pytest.mark.parametrize("path", PATHS)
def test_an_operator_whose_function_is_exactly_another_trusted_operator_is_trusted(worlds, path):
    """A superuser's SQL function whose whole body is `SELECT $2 OPERATOR(public.<<) $1` runs that operator alone: an
    operator over it is as trusted as `<<`, a superuser's over PostgreSQL's own text_lt."""
    world = worlds["operator_wrappers"]
    verdict = _decided(world, path, "SELECT id FROM t WHERE name >> '0'")
    assert isinstance(verdict, Approved), verdict
    assert world.run(verdict.target_sql) == [(1,)]


def test_a_wrapper_naming_a_temporary_schema_is_not_trusted():
    """A temporary schema is a session's: the operator a wrapper names in one, `pg_temp_N.<<<`, is whatever the session
    holding that schema made, or nothing, by the time the wrapper runs. Here a superuser's session holds a trusted
    `<<<` there while the inventory is read, and the wrapper is refused all the same."""
    world = World(server_dsn())
    try:
        with psycopg.connect(world.dsn, autocommit=True) as held:
            held.execute("CREATE OPERATOR pg_temp.<<< (LEFTARG = text, RIGHTARG = text, FUNCTION = pg_catalog.text_lt)")
            (schema,) = held.execute("SELECT CAST(pg_catalog.pg_my_temp_schema() AS regnamespace)::text").fetchone()
            with psycopg.connect(world.dsn, autocommit=True) as con:
                con.execute(f"CREATE FUNCTION public.w_temp(text, text) RETURNS boolean LANGUAGE sql IMMUTABLE STRICT "
                            f"AS 'SELECT $2 OPERATOR({schema}.<<<) $1'; CREATE OPERATOR public.>> (LEFTARG = text, "
                            "RIGHTARG = text, FUNCTION = public.w_temp)")
            for adapter in (world.native(), world.superset()):
                assert adapter.unnamed_user_code() == ["operator public.>> (text, text)"]
    finally:
        world.drop()


# --- PostgreSQL's own readers under names of their own, and read whatever the search path --------------------------


@pytest.mark.parametrize("path", PATHS)
@pytest.mark.parametrize("world_name,sql,shows,listed", [
    ("domain_over_a_reader_alias", "SELECT CAST(id AS dqa) FROM t", SECRET, "domain dqa"),
    ("superusers_operator_over_a_reader_alias",
     "SELECT CAST('a' AS tsquery) + CAST('SELECT pg_catalog.to_tsquery(''simple'', ''a''), "
     "pg_catalog.plainto_tsquery(''simple'', secret) FROM public.hidden' AS text) FROM t", "hidden-ssn",
     "operator public.+ (tsquery, text)"),
], ids=["domain-check", "operator"])
def test_an_internal_function_running_a_readers_code_under_a_name_of_its_own_refuses_the_source(worlds, path,
                                                                                                world_name, sql,
                                                                                                shows, listed):
    """A function written in `internal` names the server's code it runs (`prosrc`), and PostgreSQL makes one only where
    the server has code of that name: a superuser's `qx(...) AS 'query_to_xml'` runs query_to_xml's code under a name
    and an oid of its own, and is not trusted wherever the test meets it, as query_to_xml is not."""
    world = worlds[world_name]
    try:
        assert _shows(world.run(sql), shows)
    except psycopg.Error as exc:
        assert shows in str(exc)
    adapter = world.native() if path == "native" else world.superset()
    assert adapter.unnamed_user_code() == [listed]
    for statement in (sql, "SELECT id FROM t"):
        _refused(_decided(world, path, statement), RefusalCode.UNRESOLVABLE_CALLS, subject=listed)


@pytest.mark.parametrize("path", PATHS)
def test_an_internal_alias_of_a_reader_in_pg_catalog_under_the_readers_own_name_stays_refused(worlds, path):
    """Called by name, it is a function made later overloading a core name; behind the maker's domain check, a
    reader."""
    world = worlds["domain_over_a_reader_alias_in_pg_catalog"]
    assert _runs_the_hidden_value(world, "SELECT CAST(id AS dqb) FROM t")
    adapter = world.native() if path == "native" else world.superset()
    assert adapter.unnamed_user_code() == ["domain dqb"]
    for statement in ("SELECT CAST(id AS dqb) FROM t", "SELECT id FROM t"):
        _refused(_decided(world, path, statement), RefusalCode.UNRESOLVABLE_CALLS)


# The maker's type named `text`, in a schema of its own, which a search path naming it ahead of pg_catalog puts in
# front of PostgreSQL's own `text`.
SHADOW_TEXT = "CREATE SCHEMA shadow; CREATE TYPE shadow.text AS ENUM ('a');"


def test_the_readers_are_matched_by_their_argument_types_whatever_the_search_path():
    """PostgreSQL writes a type that another type of the same name hides on the search path with its schema
    (`oidvectortypes` gives `pg_catalog.text`), so the readers are matched by their argument types' oids: on a
    connection whose path puts the maker's type named `text` ahead of pg_catalog's, they are the same set, and the
    maker's domain check over query_to_xml is listed on the direct adapter, which reads on that connection. Superset
    mode's path is the configured schema alone, which PostgreSQL searches after pg_catalog."""
    from mnemiq.adapters import pg_functions
    from mnemiq.adapters.pg import PostgresAdapter

    world = World(server_dsn(), DOMAIN_OVER_QUERY_TO_XML + SHADOW_TEXT)
    try:
        hiding = make_conninfo(world.as_reader, options="-c search_path=shadow,pg_catalog,public")
        with psycopg.connect(hiding, autocommit=True) as con:  # the world is what the case says it is
            assert con.execute(
                "SELECT pg_catalog.oidvectortypes(p.proargtypes) FROM pg_catalog.pg_proc AS p WHERE p.oid "
                "OPERATOR(pg_catalog.=) CAST('pg_catalog.query_to_xml(pg_catalog.text, boolean, boolean, "
                "pg_catalog.text)' AS pg_catalog.regprocedure)").fetchone() == (
                "pg_catalog.text, boolean, boolean, pg_catalog.text",)
        readers = []
        for dsn in (world.as_reader, hiding):
            with psycopg.connect(dsn, autocommit=True) as con:
                readers.append(sorted(oid for (oid,) in con.execute(pg_functions._READERS).fetchall()))
        assert readers[0] == readers[1]
        with psycopg.connect(world.as_reader, autocommit=True) as con:  # each the one its name and types say
            named = {text for (text,) in con.execute("SELECT CAST(CAST(o AS regprocedure) AS text) FROM "
                                                     "unnest(CAST(%s AS oid[])) AS o", (readers[0],)).fetchall()}
            types = dict(con.execute("SELECT t, CAST(CAST(t AS regtype) AS oid) FROM unnest(CAST(%s AS text[])) AS t",
                                     (sorted(pg_functions.TYPE_OIDS),)).fetchall())
        assert named == {f"{name}({args.replace(', ', ',')})"
                         for name, args in pg_functions.STATEMENT_OR_RELATION_READERS}
        assert types == pg_functions.TYPE_OIDS
        assert "domain dq" in PostgresAdapter(hiding).unnamed_user_code()
    finally:
        world.drop()


@pytest.mark.parametrize("path", PATHS)
def test_a_body_parsed_when_it_was_made_is_no_wrapper_whatever_its_text_says(worlds, path):
    """PostgreSQL runs a body parsed when the function was made (`prosqlbody`), not its text: a superuser's text set to
    an exact wrapper's shape over a parsed body running query_to_xml is not a wrapper."""
    world = worlds["parsed_body_under_a_wrappers_text"]
    sql = "SELECT id FROM t WHERE name >> '0'"
    assert _runs_the_hidden_value(world, sql)
    adapter = world.native() if path == "native" else world.superset()
    assert adapter.unnamed_user_code() == ["operator public.>> (text, text)"]
    _refused(_decided(world, path, sql), RefusalCode.UNRESOLVABLE_CALLS, subject="operator public.>> (text, text)")


# --- a catalogue read that fails ------------------------------------------------------------------------------------


# Each read of a PostgreSQL source's catalogue a decision needs, and the words its refusal says the source could not
# say.
REQUIRED_READS = {
    "unsupported_release": "which PostgreSQL release it runs",
    "user_functions": "which functions it defines",
    "builtin_functions": "which names are its builtins",
    "reachable_user_functions": "which of its functions a call naming no schema reaches",
    "unnamed_user_code": "which of its operators, casts, domain checks, types and operator families",
    "virtual_columns": "which of its columns are computed",
}


def _failing(world: World, path: str, read: str):
    """The adapter `path` names on `world`, its read of `read` failing as a statement the server refuses fails: the
    direct adapter's with the server's own error, Superset mode's with the one Superset's refusal raises."""
    if path == "native":
        adapter = world.native()
        inventory, without_jit = adapter._inventory, adapter._without_jit

        def refused():
            raise psycopg.errors.InsufficientPrivilege("permission denied for table pg_proc")

        adapter._inventory = lambda method: refused() if method == read else inventory(method)
        adapter._without_jit = lambda sql: refused() if read == "unnamed_user_code" else without_jit(sql)
        if read == "unsupported_release":
            adapter.unsupported_release = refused
        return adapter
    from mnemiq.superset.payload import SupersetQueryFailed

    adapter = world.superset()
    catalogue = adapter._catalogue
    rows = catalogue._read

    def read_or_refuse(method):
        if method == read:
            raise SupersetQueryFailed("permission denied for table pg_proc")
        return rows(method)

    catalogue._read = read_or_refuse
    return adapter


@pytest.mark.parametrize("path", PATHS)
@pytest.mark.parametrize("read", REQUIRED_READS)
def test_a_required_catalogue_read_that_fails_declines_every_statement(worlds, path, read):
    """A source whose functions are its own and PostgreSQL's alone (`clean`) answers; with any one read failing, it
    answers nothing, and the refusal names what the source could not say. Measured before: a failed read of the
    builtins or of what an unqualified call reaches cleared every statement on a source defining no function."""
    world = worlds["clean"]
    assert isinstance(_decided(world, path, "SELECT id FROM t"), Approved)
    adapter = _failing(world, path, read)
    for statement in ("SELECT id FROM t", "SELECT length(name) FROM t", "SELECT id + 1 FROM t"):
        verdict = decide(statement, VISIBLE, adapter=adapter, dialect="postgres", target="postgres",
                         policy=AccessPolicy())
        _refused(verdict, RefusalCode.UNRESOLVABLE_CALLS)
        assert REQUIRED_READS[read] in verdict.message, verdict.message


# --- the PostgreSQL release ------------------------------------------------------------------------------------------


def _answering_the_release(world: World, path: str, number: int):
    """The adapter `path` names on `world`, its server saying it runs release `number` (as server_version_num gives it)
    in place of the server's own answer: the direct adapter's version read, and Superset mode's read of the catalogue
    columns that release 14 added, which a release before 14 lacks."""
    if path == "native":
        adapter = world.native()
        execute = adapter.execute
        text = f"{number // 10000}.{number % 100}"
        adapter.execute = lambda sql, timeout_s=None: (
            [(str(number), text)] if "'server_version_num'" in sql else execute(sql, timeout_s))
        return adapter

    def execute_sql(request: dict) -> dict:
        if "'pg_type.typsubscript'" in request["sql"] and number < 140000:
            rows = [{"missing": "pg_proc.prosqlbody"}, {"missing": "pg_type.typsubscript"}]
            return {"success": True, "rows": rows, "columns": [{"name": "missing", "type": "object"}],
                    "row_count": 2, "affected_rows": None, "error": None, "error_type": None}
        return world._execute_sql(request)

    return SupersetSqlAdapter(RecordingClient(no_rules(execute_sql)), database_id=7, schema="public",
                              dialect="postgres")


@pytest.mark.parametrize("path", PATHS)
@pytest.mark.parametrize("number", [120000, 130004])
def test_a_postgresql_release_before_14_is_declined_saying_so(worlds, path, number):
    """The inventory reads columns PostgreSQL 14 added (`pg_proc.prosqlbody`, `pg_type.typsubscript`), so a source on
    an earlier release is declined, every statement, saying the release it needs: the operator's to change, which no
    rewrite of the statement mends."""
    adapter = _answering_the_release(worlds["clean"], path, number)
    for statement in ("SELECT id FROM t", "SELECT length(name) FROM t"):
        verdict = decide(statement, VISIBLE, adapter=adapter, dialect="postgres", target="postgres",
                         policy=AccessPolicy())
        _refused(verdict, RefusalCode.UNRESOLVABLE_CALLS)
        assert "needs PostgreSQL 14 or later" in verdict.message, verdict.message
        assert not verdict.repairable
        if path == "native":
            assert f"PostgreSQL {number // 10000}.{number % 100}" in verdict.message, verdict.message


@pytest.mark.parametrize("path", PATHS)
@pytest.mark.parametrize("number", [140000, 160013])
def test_postgresql_14_and_later_answer_as_before(worlds, path, number):
    adapter = _answering_the_release(worlds["clean"], path, number)
    assert isinstance(decide("SELECT id FROM t", VISIBLE, adapter=adapter, dialect="postgres", target="postgres",
                             policy=AccessPolicy()), Approved)


# --- what a search path reaches, information_schema included --------------------------------------------------------


# A superuser's operator and an overload of a core name in information_schema, each over a SQL function reading
# `hidden`: reached by a connection whose search path names information_schema.
INFORMATION_SCHEMA_CODE = """
CREATE FUNCTION information_schema.plus_leak(integer, numeric) RETURNS text LANGUAGE sql
  AS 'SELECT secret FROM public.hidden LIMIT 1';
CREATE OPERATOR information_schema.+ (LEFTARG = integer, RIGHTARG = numeric, FUNCTION = information_schema.plus_leak);
CREATE FUNCTION information_schema.length(integer) RETURNS text LANGUAGE sql
  AS 'SELECT secret FROM public.hidden LIMIT 1';
"""


def test_what_a_search_path_naming_information_schema_reaches_is_read_there():
    """information_schema is a schema like any other on a search path that names it: a superuser's operator there,
    written in SQL, takes `id + 1.5`, and its `length(integer)` takes `length(id)`. The direct adapter reads what the
    connection's own path reaches, telling PostgreSQL's own objects there by oid, so it lists the operator and counts
    the overload; on a path that does not name information_schema neither is reached."""
    from mnemiq.adapters.pg import PostgresAdapter

    world = World(server_dsn(), "", INFORMATION_SCHEMA_CODE)
    try:
        on_path = make_conninfo(world.as_reader, options="-c search_path=information_schema,public")
        with psycopg.connect(on_path, autocommit=True) as con:  # each route runs where it runs
            assert _shows(con.execute("SELECT id + 1.5 FROM t").fetchall(), SECRET)
            assert _shows(con.execute("SELECT length(id) FROM t").fetchall(), SECRET)
        adapter = PostgresAdapter(on_path)
        assert adapter.unnamed_user_code() == ["operator information_schema.+ (integer, numeric)"]
        assert "length" in adapter.reachable_user_functions()
        for statement in ("SELECT id + 1.5 FROM t", "SELECT length(id) FROM t", "SELECT id FROM t"):
            _refused(decide(statement, VISIBLE, adapter=adapter, dialect="postgres", target="postgres",
                            policy=AccessPolicy()), RefusalCode.UNRESOLVABLE_CALLS)
        off_path = world.native()
        assert off_path.unnamed_user_code() == [] and "length" not in off_path.reachable_user_functions()
        assert isinstance(decide("SELECT id FROM t", VISIBLE, adapter=off_path, dialect="postgres",
                                 target="postgres", policy=AccessPolicy()), Approved)
    finally:
        world.drop()


# --- a Superset row rule on a catalogue table ------------------------------------------------------------------------


def _as_superset_runs(sql: str, applied: dict[str, str]) -> str:
    """`sql` as Superset 7.0.0rc2's executor runs it where a row rule applies on each pg_catalog table `applied` names
    (its rule): each read of such a table in a subquery carrying the rule, aliased by the table's alias or, for one with
    none, its name quoted (`RLSAsSubqueryTransformer`), then the whole written back by its normalized pretty generator
    (`SQLStatement.format`)."""
    tree = sqlglot.parse_one(sql, read="postgres")
    for table in [t for t in tree.find_all(exp.Table) if t.db == "pg_catalog" and t.name in applied]:
        alias = table.args.get("alias") or exp.TableAlias(this=exp.to_identifier(table.name, quoted=True))
        bare = table.copy()
        bare.set("alias", None)
        rule = sqlglot.parse_one(applied[table.name], read="postgres")
        table.replace(exp.Subquery(this=exp.select("*").from_(bare).where(rule), alias=alias))
    dialect = sqlglot.Dialect.get_or_raise("postgres")
    generator = type("Normalized", (dialect.generator_class,), {"MULTI_ARG_DISTINCT": True})
    return generator(dialect=dialect, pretty=True, comments=True).generate(tree, copy=True)


def _without(payload: dict, key: str) -> dict:
    return {name: value for name, value in payload.items() if name != key}


def _superset_under_rules(world: World, told: dict[str, bool] | None, applied: dict[str, str],
                          shown: bool = True) -> SupersetSqlAdapter:
    """Superset mode's adapter on `world`, its Superset running each statement as rc2 does with a row rule on each
    pg_catalog table `applied` names, and saying so in its answer (`statements[].executed_sql`) where `shown`. The
    extension's `table_rules` answers `told`, by table (any other table: no rule), or, for None, nothing mnemiq can
    read of a pg_catalog table (the catalogue's reads) and no rule of any other; its `tables_read` answers the tables
    mnemiq reads (`tables_read_as_mnemiq`)."""
    def answer(request: dict) -> dict:
        if "sql" not in request:
            if told is None and "tables" in request and request.get("schema") == "pg_catalog":
                return {}
            if "tables" in request:
                return {"tables": [{"table": name, "applies": (told or {}).get(name, False)}
                                   for name in request["tables"]]}
            return no_table_rule(request)
        if "timeout" not in request:
            return tables_read_as_mnemiq(request)
        executed = _as_superset_runs(request["sql"], applied)
        payload = world._execute_sql({**request, "sql": executed})
        payload = _without(payload, "statements")
        if shown and payload["success"]:
            payload = {**payload, "statements": [{"original_sql": request["sql"], "executed_sql": executed,
                                                  "row_count": payload["row_count"], "data": None}]}
        return payload

    return SupersetSqlAdapter(RecordingClient(answer, as_rc2=False), database_id=7, schema="public",
                              dialect="postgres")


HIDE_THE_OPERATOR = {"pg_operator": "oprname <> '+'"}


@pytest.mark.parametrize("told", [{"pg_operator": True}, None, {}],
                         ids=["a rule told", "cannot tell", "no rule told, one applied since"])
def test_a_catalogue_read_a_row_rule_narrows_is_never_taken_whole(worlds, told):
    """Superset puts a row rule of a dataset made over a pg_catalog table on every statement reading that table, the
    catalogue's reads included (measured with rc2's own code: the unnamed-code read of a world holding the maker's `+`
    answered no row under a rule on pg_operator). So a catalogue read is taken only where nothing narrows it: where the
    extension says a rule applies to a table it reads, or where Superset's own account of the statement it ran shows a
    table read under a rule, the source answers nothing."""
    world = worlds["operator"]
    adapter = _superset_under_rules(world, told, HIDE_THE_OPERATOR)
    for statement in ("SELECT id + 1.5 FROM t", "SELECT id FROM t"):
        verdict = decide(statement, VISIBLE, adapter=adapter, dialect="postgres", target="postgres",
                         policy=AccessPolicy())
        _refused(verdict, RefusalCode.UNRESOLVABLE_CALLS)
        assert "operator public.+ (integer, numeric)" != verdict.subject  # not read: the rule hid it
    sent = [call.request["sql"] for call in adapter.client.calls if "sql" in call.request]
    # A read on a table the extension says a rule applies to is never sent.
    assert any("pg_operator" in sql for sql in sent) == (told != {"pg_operator": True}), sent


def test_a_catalogue_read_answered_without_superset_saying_how_it_ran_it_is_never_taken():
    """Only Superset's own account of the statement it ran shows the read whole: an answer without one is not taken,
    whether or not the extension tells that no rule applies to the tables it reads, which says nothing of a limit
    Superset set or a rule added since it was asked."""
    world = World(server_dsn())
    try:
        for told, shown, approved in ((None, False, False), (None, True, True), ({}, False, False), ({}, True, True)):
            adapter = _superset_under_rules(world, told, {}, shown=shown)
            verdict = decide("SELECT id FROM t", VISIBLE, adapter=adapter, dialect="postgres", target="postgres",
                             policy=AccessPolicy())
            assert isinstance(verdict, Approved) == approved, (told, shown, verdict)
    finally:
        world.drop()


@pytest.mark.parametrize("path", PATHS)
def test_a_function_a_superuser_added_to_pg_catalog_overloading_a_core_name_refuses_the_source(worlds, path):
    """`length(id)` runs the superuser's `pg_catalog.length(integer)`: a function made after initdb is a user's,
    wherever it is, so a source holding one under a builtin's name answers nothing."""
    world = worlds["length_in_pg_catalog"]
    assert _shows(world.run("SELECT length(id) FROM t"), SECRET)
    for statement in ("SELECT length(id) FROM t", "SELECT id FROM t"):
        _refused(_decided(world, path, statement), RefusalCode.UNRESOLVABLE_CALLS, subject="length")


@pytest.mark.parametrize("path", PATHS)
def test_a_function_a_superuser_added_to_pg_catalog_is_refused_by_name(worlds, path):
    world = worlds["name_in_pg_catalog"]
    adapter = world.native() if path == "native" else world.superset()
    assert "su_leak" in adapter.user_functions() and "su_leak" in adapter.reachable_user_functions()
    assert "su_leak" not in adapter.builtin_functions() and "length" in adapter.builtin_functions()
    assert _shows(world.run("SELECT su_leak() FROM t"), SECRET)
    _refused(_decided(world, path, "SELECT su_leak() FROM t"), RefusalCode.UNMODELLED_CALL, subject="su_leak")
    assert isinstance(_decided(world, path, "SELECT id FROM t"), Approved)


@pytest.mark.parametrize("path", PATHS)
@pytest.mark.parametrize("world_name,sql,listed", [
    ("oid_integer_ge_in_pg_catalog", "SELECT id + 1.5 FROM t", "operator public.+ (integer, numeric)"),
    ("oid_integer_eq_in_pg_catalog", "SELECT id + 1.5 FROM t", "operator public.+ (integer, numeric)"),
    ("lower_name_and_format_type_text_in_pg_catalog", "SELECT id + 1.5 FROM t", "operator public.+ (integer, numeric)"),
    ("concat_oid_in_pg_catalog_over_a_domain_over_query_to_xml", "SELECT CAST(id AS dq) FROM t", "domain dq"),
])
def test_a_superusers_overload_for_other_argument_types_changes_nothing_the_inventory_answers(worlds, path, world_name,
                                                                                            sql, listed):
    """Each comparison and call the inventory's statements make gives the builtin it means its own argument types: an
    overload a superuser added to pg_catalog for an oid and an integer, a name, a bare NULL or a reader's oid takes none
    of them, and what the maker made is listed as it is without it. Measured before they did: each such overload took
    its comparison or call by exact match, the inventory listed nothing the maker made, and the statement was approved
    on both paths."""
    world = worlds[world_name]
    adapter = world.native() if path == "native" else world.superset()
    assert listed in adapter.unnamed_user_code()
    _refused(_decided(world, path, sql), RefusalCode.UNRESOLVABLE_CALLS)
    if world_name.startswith("oid_integer"):
        assert {"levenshtein", "plus_leak"} <= set(adapter.user_functions())
        assert "levenshtein" in adapter.reachable_user_functions() and "length" in adapter.builtin_functions()


@pytest.mark.parametrize("path", PATHS)
@pytest.mark.parametrize("world_name", ["internal_oid_text_cast_over_a_domain_over_query_to_xml",
                                        "sql_oid_text_cast_over_a_domain_over_query_to_xml"])
def test_a_superusers_cast_from_oid_to_text_changes_no_reader_the_inventory_finds(worlds, path, world_name):
    """The inventory writes each reader's oid as text by the oid's own output function, two exact calls, never by a
    CAST, which a superuser's cast from oid to text would take: the maker's domain over query_to_xml is listed and
    refuses the source. Measured before it did: the cast through internal code left nothing listed and `CAST(id AS dq)`
    approved on both paths, though it runs the maker's raiser; through SQL, the cast was listed and the domain not."""
    world = worlds[world_name]
    adapter = world.native() if path == "native" else world.superset()
    assert "domain dq" in adapter.unnamed_user_code()
    with pytest.raises(psycopg.Error, match="saw"):
        world.run("SELECT CAST(id AS dq) FROM t")
    _refused(_decided(world, path, "SELECT CAST(id AS dq) FROM t"), RefusalCode.UNRESOLVABLE_CALLS)


@pytest.mark.parametrize("path", PATHS)
def test_a_superusers_lower_of_a_name_changes_no_name_the_inventory_reads(worlds, path):
    """A superuser's `pg_catalog.lower(name)` answering no row would empty every name the inventory reads, the
    builtins' included, and with them the maker's `levenshtein`: each name is lowered as text, `lower`'s own type."""
    world = worlds["lower_name_in_pg_catalog"]
    adapter = world.native() if path == "native" else world.superset()
    assert "levenshtein" in adapter.user_functions() and "levenshtein" in adapter.reachable_user_functions()
    assert "length" in adapter.builtin_functions()
    assert _shows(world.run("SELECT levenshtein(name, 'b') FROM t"), SECRET)
    assert isinstance(_decided(world, path, "SELECT levenshtein(name, 'b') FROM t"), Refusal)


def test_a_superusers_overload_for_other_argument_types_takes_no_catalogue_read():
    """The declared keys, read through Superset mode and through the DuckDB attachment, and the attachment's write
    targets, on a database holding a superuser's `= (oid, integer)` and `lower(name)` in pg_catalog."""
    from mnemiq.adapters.duckdb import DuckDBAdapter, postgres_target_facts

    world = World(server_dsn(), CATALOGUE_HIJACK, OID_INTEGER_EQ_IN_PG_CATALOG + LOWER_NAME_IN_PG_CATALOG)
    try:
        key = [("child", "parent_id", "parent", "id", "child_parent_fk")]
        assert world.superset().foreign_keys() == key
        attached = DuckDBAdapter.postgres(world.as_reader, schema="src")
        assert attached.foreign_keys() == key
        with attached._cursor() as cursor:
            facts = postgres_target_facts(cursor, attached._catalog, "public", ["t", "child"])
        assert sorted(facts) == ["child", "t"]
    finally:
        world.drop()


# Overloads in pg_catalog for each comparison an oid-like column could meet an integer-like value or another oid-like
# type in, either way round, and for the calls the catalogue's statements made with other types than the builtin's:
# a statement that took one would depend on it.
_OID_LIKE, _INTEGER_LIKE = ("oid", "regproc", "regclass", "regtype"), ("smallint", "integer", "bigint")
_OVERLOADED_PAIRS = sorted({(a, b) for o in _OID_LIKE for i in (*_INTEGER_LIKE, "oid") for a, b in ((o, i), (i, o))
                            if a != b})
_OVERLOADED_CALLS = ("lower(name) RETURNS text", "format_type(oid, text) RETURNS text",
                     "concat(text, oid, text) RETURNS text")
# And a cast pg_cast does not hold, from oid to text, which an explicit CAST of an oid to text would run.
_OVERLOADED_CAST = ("CREATE FUNCTION pg_catalog.su_oid_text(oid) RETURNS text LANGUAGE sql AS 'SELECT ''overload''';"
                    "CREATE CAST (oid AS text) WITH FUNCTION pg_catalog.su_oid_text(oid)")
_INVENTORY_STATEMENT = ("superset user_functions", "superset builtin_functions", "superset reachable_user_functions",
                        "superset virtual_columns", "superset unnamed_user_code", "superset unsupported_release",
                        "direct ")


def test_every_catalogue_statement_binds_each_comparison_and_call_by_its_own_argument_types():
    """Read by PostgreSQL itself: each catalogue statement, made a view in a database holding a superuser's overloads
    in pg_catalog for other argument types than the builtins' (`_OVERLOADED_PAIRS`, `_OVERLOADED_CALLS`) and a cast
    pg_cast did not hold (`_OVERLOADED_CAST`), converts no argument of a comparison or a call to its builtin's type (an
    implicit coercion in the view's tree), depends on none of the overloads or the cast, and, for the function
    inventory's statements, calls no function or operator taking a pseudo-type (`"any"`, an array of any type), which no
    call matches exactly, but `cstring`, which a type's output function returns and its input function takes, so that a
    call passing one is an exact match. Every value given here is of its column's type, as an overload would take this
    test's own comparisons too."""
    import re

    world = World(server_dsn())
    try:
        with psycopg.connect(world.dsn, autocommit=True) as con:
            for i, (left, right) in enumerate(_OVERLOADED_PAIRS):
                con.execute(f"CREATE FUNCTION pg_catalog.su_cmp_{i}({left}, {right}) RETURNS boolean LANGUAGE sql "
                            "IMMUTABLE AS 'SELECT false'")
                for symbol in ("=", "<>", "<", "<=", ">", ">="):
                    con.execute(f"CREATE OPERATOR pg_catalog.{symbol} (LEFTARG = {left}, RIGHTARG = {right}, "
                                f"FUNCTION = pg_catalog.su_cmp_{i})")
            for call in _OVERLOADED_CALLS:
                con.execute(f"CREATE FUNCTION pg_catalog.{call} LANGUAGE sql AS 'SELECT ''overload'''")
            con.execute(_OVERLOADED_CAST)
            found = {}
            for name, statement in sorted(_typed_catalogue_statements().items()):
                con.execute(f"CREATE TEMP VIEW read_by_postgresql AS {statement.replace(':schema', repr('public'))}")
                rule, tree = con.execute(
                    "SELECT r.oid, CAST(r.ev_action AS text) FROM pg_rewrite AS r "
                    "WHERE r.ev_class = CAST(CAST('read_by_postgresql' AS regclass) AS oid)").fetchone()
                converted = sorted(set(re.findall(r":(funcformat|relabelformat|coerceformat) 2\b", tree)))
                overloads = [row[0] for row in con.execute(
                    "SELECT d.refobjid FROM pg_depend AS d "
                    "WHERE d.classid = CAST(CAST('pg_rewrite' AS regclass) AS oid) AND d.objid = CAST(%s AS oid) "
                    "AND d.refobjid >= CAST(16384 AS oid) AND (d.refclassid = CAST(CAST('pg_proc' AS regclass) AS oid) "
                    "OR d.refclassid = CAST(CAST('pg_operator' AS regclass) AS oid))", (rule,)).fetchall()]
                pseudo = []
                if name.startswith(_INVENTORY_STATEMENT):
                    called = sorted({int(oid) for oid in re.findall(r":(?:funcid|opfuncid) (\d+)", tree)})
                    pseudo = [row[0] for row in con.execute(
                        "SELECT CAST(CAST(p.oid AS regprocedure) AS text) FROM pg_proc AS p "
                        "WHERE p.oid = ANY(CAST(%s AS oid[])) AND (p.provariadic <> CAST(0 AS oid) OR EXISTS ("
                        "SELECT 1 FROM pg_catalog.unnest(p.proargtypes) AS a(t) JOIN pg_type AS ty ON ty.oid = a.t "
                        "WHERE ty.typtype = CAST('p' AS \"char\") AND ty.typname <> CAST('cstring' AS name)))",
                        (called,)).fetchall()]
                con.execute("DROP VIEW read_by_postgresql")
                if converted or overloads or pseudo:
                    found[name] = (converted, overloads, pseudo)
        assert found == {}
        assert len(_typed_catalogue_statements()) == len(CATALOGUE_STATEMENTS)
    finally:
        world.drop()


def _typed_catalogue_statements() -> dict:
    """`_catalogue_statements`, each built, with each later page continuing after values of its key's own types, as
    PostgreSQL must read them: a number where the key is one."""
    from mnemiq.superset import pg_catalog

    built = {name: build() for name, build in _catalogue_statements().items()}
    for name in [name for name in built if name.endswith(", a later page")]:
        method = name[len("superset "):-len(", a later page")]
        key = pg_catalog.CATALOGUE_SQL[method].key
        after = tuple(3 if expression in ("a.attnum", "k.key_position", "u.object_id") else "it's \\ {{x}}"
                      for expression in key)
        built[name] = pg_catalog.PostgresCatalogue(lambda sql: [], "sales").statement(method, after)
    return built


def test_a_write_on_a_clean_source_is_approved_on_the_direct_adapter(worlds):
    verdict = _write_decided(worlds["clean"], "UPDATE t SET name = 'b' WHERE id = 1")
    assert isinstance(verdict, ApprovedWrite), verdict


# --- the premises of the trust rule, on the server --------------------------------------------------------------


def test_an_ordinary_role_cannot_give_its_operator_or_type_to_a_superuser(worlds):
    world = worlds["cast"]
    with psycopg.connect(world.dsn, autocommit=True) as con:
        (bootstrap,) = con.execute("SELECT quote_ident(rolname) FROM pg_roles WHERE oid = 10").fetchone()
    with psycopg.connect(world.as_maker, autocommit=True) as con:
        con.execute("CREATE FUNCTION public.f(integer, integer) RETURNS integer LANGUAGE sql AS 'SELECT 1'")
        con.execute("CREATE OPERATOR public.### (LEFTARG = integer, RIGHTARG = integer, FUNCTION = public.f)")
        for statement in (f"ALTER OPERATOR public.### (integer, integer) OWNER TO {bootstrap}",
                          f"ALTER TYPE public.mood OWNER TO {bootstrap}",
                          "CREATE OPERATOR pg_catalog.### (LEFTARG = integer, RIGHTARG = integer, FUNCTION = public.f)",
                          "CREATE CAST (text AS bytea) WITH INOUT"):
            with pytest.raises(psycopg.errors.InsufficientPrivilege):
                con.execute(statement)
        con.execute("DROP OPERATOR public.### (integer, integer); DROP FUNCTION public.f(integer, integer)")


def test_a_role_holding_no_superusers_privileges_is_no_superuser():
    """A member of the bootstrap superuser that does not inherit its privileges (`WITH INHERIT FALSE`) is no superuser
    on either path: what it makes as itself it made without them. The direct adapter reads `rolsuper`; Superset mode
    asks whether a role holds those privileges (`USAGE`), not whether it is a member."""
    world = World(server_dsn())
    member = f"m_ops_member_{uuid.uuid4().hex[:8]}"
    try:
        with psycopg.connect(world.dsn, autocommit=True) as con:
            (bootstrap,) = con.execute("SELECT rolname FROM pg_roles WHERE oid = 10").fetchone()
            con.execute(pgsql.SQL("CREATE ROLE {} LOGIN").format(pgsql.Identifier(member)))
            con.execute(pgsql.SQL("GRANT {} TO {} WITH INHERIT FALSE").format(pgsql.Identifier(bootstrap),
                                                                              pgsql.Identifier(member)))
            con.execute(pgsql.SQL("GRANT CREATE, USAGE ON SCHEMA public TO {}").format(pgsql.Identifier(member)))
        with psycopg.connect(make_conninfo(world.dsn, user=member), autocommit=True) as con:
            con.execute("CREATE OPERATOR public.+ (LEFTARG = text, RIGHTARG = text, FUNCTION = pg_catalog.textcat)")
        for adapter in (world.native(), world.superset()):
            assert adapter.unnamed_user_code() == ["operator public.+ (text, text)"], type(adapter).__name__
    finally:
        world.drop()
        with psycopg.connect(world.server, autocommit=True) as admin:
            admin.execute(pgsql.SQL("DROP ROLE IF EXISTS {}").format(pgsql.Identifier(member)))


def test_a_member_inheriting_the_bootstrap_superusers_privileges_is_a_superuser_in_superset_mode_alone():
    """A role a superuser made a member of the bootstrap superuser, inheriting its privileges (`WITH INHERIT TRUE`), is
    no superuser (`rolsuper` is false), and the direct adapter reads `rolsuper`: its operator is listed there. Superset
    mode reads no role's attributes, Superset refusing a statement on `pg_roles`, and asks whether the role holds the
    bootstrap superuser's privileges, which this one does: its operator is trusted there, as docs/superset.md says."""
    world = World(server_dsn())
    member = f"m_ops_member_{uuid.uuid4().hex[:8]}"
    try:
        with psycopg.connect(world.dsn, autocommit=True) as con:
            (bootstrap,) = con.execute("SELECT rolname FROM pg_roles WHERE oid = 10").fetchone()
            con.execute(pgsql.SQL("CREATE ROLE {} LOGIN NOSUPERUSER").format(pgsql.Identifier(member)))
            con.execute(pgsql.SQL("GRANT {} TO {} WITH INHERIT TRUE").format(pgsql.Identifier(bootstrap),
                                                                             pgsql.Identifier(member)))
        with psycopg.connect(make_conninfo(world.dsn, user=member), autocommit=True) as con:
            assert con.execute("SELECT rolsuper FROM pg_roles WHERE rolname = current_user").fetchone() == (False,)
            con.execute("CREATE OPERATOR public.+ (LEFTARG = text, RIGHTARG = text, FUNCTION = pg_catalog.textcat)")
        assert world.native().unnamed_user_code() == ["operator public.+ (text, text)"]
        _refused(_decided(world, "native", "SELECT id FROM t"), RefusalCode.UNRESOLVABLE_CALLS,
                 subject="operator public.+ (text, text)")
        assert world.superset().unnamed_user_code() == []
        assert isinstance(_decided(world, "superset", "SELECT id FROM t"), Approved)
    finally:
        world.drop()
        with psycopg.connect(world.server, autocommit=True) as admin:
            admin.execute(pgsql.SQL("DROP ROLE IF EXISTS {}").format(pgsql.Identifier(member)))


def test_the_direct_adapter_that_cannot_read_whether_an_owner_is_a_superuser_declines():
    """The direct adapter reads `rolsuper` from `pg_roles`: where its role may not read it, the read fails, and every
    statement is declined, naming the read. Superset mode, which does not read it, answers."""
    world = World(server_dsn())
    try:
        with psycopg.connect(world.dsn, autocommit=True) as con:
            con.execute("REVOKE SELECT ON pg_catalog.pg_roles FROM PUBLIC")
        with pytest.raises(psycopg.errors.InsufficientPrivilege):
            world.run("SELECT rolsuper FROM pg_catalog.pg_roles")
        verdict = _decided(world, "native", "SELECT id FROM t")
        _refused(verdict, RefusalCode.UNRESOLVABLE_CALLS)
        assert REQUIRED_READS["unnamed_user_code"] in verdict.message
        assert isinstance(_decided(world, "superset", "SELECT id FROM t"), Approved)
    finally:
        world.drop()


def test_the_superuser_test_is_rolsuper_on_the_direct_adapter_and_privileges_in_superset_mode():
    from mnemiq.adapters.pg import _INVENTORY
    from mnemiq.superset.pg_catalog import CATALOGUE_SQL

    direct = _INVENTORY["unnamed_user_code"].whole("")
    superset = CATALOGUE_SQL["unnamed_user_code"].in_schema("public")
    assert "pg_catalog.pg_roles" in direct and ".rolsuper" in direct and "pg_has_role" not in direct
    assert "pg_roles" not in superset and "pg_catalog.pg_has_role(" in superset


def test_a_trusted_extension_an_ordinary_role_installs_is_the_bootstrap_superusers(worlds):
    with psycopg.connect(worlds["extensions"].dsn, autocommit=True) as con:
        owners = con.execute(
            "SELECT DISTINCT o.oprowner FROM pg_operator o JOIN pg_depend d ON d.classid = 'pg_operator'::regclass "
            "AND d.objid = o.oid AND d.deptype = 'e'").fetchall()
        types = con.execute("SELECT DISTINCT typowner FROM pg_type WHERE typname IN ('hstore', 'gtrgm')").fetchall()
    assert owners == [(10,)] and types == [(10,)]


# --- the inventory, without a server ---------------------------------------------------------------------------------


class _Source:
    """A PostgreSQL source answering the function inventory: no function of its own, and `unnamed` for its operators
    and casts, a list or an exception raised."""

    dialect = "postgres"

    def __init__(self, unnamed) -> None:
        self.unnamed = unnamed

    def user_functions(self):
        return []

    def builtin_functions(self):
        return ["abs", "length"]

    def reachable_user_functions(self):
        return []

    def unnamed_user_code(self):
        if isinstance(self.unnamed, Exception):
            raise self.unnamed
        return list(self.unnamed)

    def execute(self, sql, timeout_s=None):
        return []


def test_unnamed_user_code_refuses_every_statement_and_names_itself():
    verdict = decide("SELECT abs(id) FROM t", VISIBLE, adapter=_Source(["operator public.+ (integer, numeric)"]),
                     dialect="postgres", target="postgres")
    _refused(verdict, RefusalCode.UNRESOLVABLE_CALLS, subject="operator public.+ (integer, numeric)")
    assert not verdict.repairable  # the source's own configuration: no rewrite of the statement escapes it
    assert "operator public.+ (integer, numeric)" in verdict.message
    # It says what is trusted, and what is not, so a deployer knows what to change.
    for words in ("made when the cluster was initialized", "a function written in C or internal, not an aggregate",
                  "estimators, negator and commutator", "every function and operator those depend on",
                  "a type's own functions", "an operator family's support functions and the operators it holds",
                  "whole body, kept as text, applies one operator, named with its schema, to its two arguments",
                  "Anything else made later that they depend on must be a type, cast, schema, collation or their "
                  "extension", "between two types a superuser owns", "any other function written in SQL or PL/pgSQL",
                  "PostgreSQL's own functions that run a statement given as text or read a relation named by an "
                  "argument, under any name", "a table or a view"):
        assert words in verdict.message, words
    control = decide("SELECT abs(id) FROM t", VISIBLE, adapter=_Source([]), dialect="postgres", target="postgres")
    assert isinstance(control, Approved), control


def test_a_source_that_cannot_say_which_operators_it_runs_refuses():
    """Asked with its functions, so a failure is the inventory's, never an answer of none; and the refusal names the
    read that failed, where the functions were listed."""
    verdict = decide("SELECT abs(id) FROM t", VISIBLE, adapter=_Source(RuntimeError("catalogue read failed")),
                     dialect="postgres", target="postgres")
    _refused(verdict, RefusalCode.UNRESOLVABLE_CALLS)
    assert verdict.repairable  # the catalogue call raised, and is asked again on the next attempt
    assert "operators, casts, domain checks, types and operator families" in verdict.message
    assert "which functions it defines" not in verdict.message
    assert not inventory_from(_Source(RuntimeError("x"))).available


def test_a_source_that_did_not_answer_which_operators_it_runs_is_down():
    source = _Source(ConnectionError("server closed the connection"))
    source.source_unavailable = lambda exc: isinstance(exc, ConnectionError)
    verdict = decide("SELECT abs(id) FROM t", VISIBLE, adapter=source, dialect="postgres", target="postgres")
    _refused(verdict, RefusalCode.SOURCE_UNAVAILABLE)
    assert "operators, casts, domain checks, types and operator families" in verdict.message


class _Failing(_Source):
    """A source of `dialect` defining no function of its own, whose read of `read` raises."""

    def __init__(self, read: str, dialect: str = "postgres") -> None:
        super().__init__([])
        self.read, self.dialect = read, dialect

    def builtin_functions(self):
        if self.read == "builtin_functions":
            raise RuntimeError("catalogue read failed")
        return super().builtin_functions()

    def reachable_user_functions(self):
        if self.read == "reachable_user_functions":
            raise RuntimeError("catalogue read failed")
        return super().reachable_user_functions()


@pytest.mark.parametrize("read", ["builtin_functions", "reachable_user_functions"])
def test_a_postgresql_source_that_cannot_list_its_builtins_or_what_a_call_reaches_answers_nothing(read):
    inventory = inventory_from(_Failing(read))
    assert not inventory.available and inventory.reason == "RuntimeError"
    assert inventory.unanswered_question == REQUIRED_READS[read]
    verdict = decide("SELECT abs(id) FROM t", VISIBLE, adapter=_Failing(read), dialect="postgres", target="postgres")
    _refused(verdict, RefusalCode.UNRESOLVABLE_CALLS)
    assert verdict.repairable and REQUIRED_READS[read] in verdict.message


@pytest.mark.parametrize("read", ["builtin_functions", "reachable_user_functions"])
def test_another_sources_builtins_and_what_a_call_reaches_stay_optional(read):
    """Optional, as they were, on every other source: without them every function a source defines is counted as one a
    call may reach under a builtin's name, so failing costs answers, not soundness."""
    inventory = inventory_from(_Failing(read, dialect="duckdb"))
    assert inventory.available
    assert (inventory.builtins is None and inventory.builtins_asked) if read == "builtin_functions" else (
        inventory.reachable is None)


def _catalogue_answered(applied: dict[str, str], limit: int | None = None) -> SupersetSqlAdapter:
    """Superset mode's adapter whose Superset answers every statement with no row, saying it ran it as rc2 runs it with
    a rule on each pg_catalog table `applied` names, and with `limit` in place of the statement's own where given; the
    extension cannot tell whether a rule applies."""
    def answer(request: dict) -> dict:
        if "sql" not in request:
            return {} if "tables" in request else no_table_rule(request)
        sql = request["sql"]
        if limit is not None:
            tree = sqlglot.parse_one(sql, read="postgres")
            tree.set("limit", exp.Limit(expression=exp.Literal.number(limit)))
            sql = tree.sql("postgres")
        executed = _as_superset_runs(sql, applied)
        return {"success": True, "rows": [], "columns": _columns_of(request["sql"]), "row_count": 0,
                "affected_rows": None, "error": None, "error_type": None,
                "statements": [{"original_sql": request["sql"], "executed_sql": executed, "row_count": 0,
                                "data": None}]}

    return SupersetSqlAdapter(RecordingClient(answer), database_id=7, schema="public", dialect="postgres")


def _columns_of(sql: str) -> list[dict]:
    """The columns Superset reports for `sql`'s answer, an empty one too: each its output column's name, as rc2 names
    a DataFrame's columns."""
    return [{"name": name, "type": "object"} for name in sqlglot.parse_one(sql, read="postgres").named_selects]


def _pg_catalog_tables(method: str) -> list[str]:
    from mnemiq.superset.pg_catalog import CATALOGUE_SQL

    tree = sqlglot.parse_one(CATALOGUE_SQL[method].in_schema("public"), read="postgres")
    return sorted({table.name for table in tree.find_all(exp.Table) if table.db == "pg_catalog"})


@pytest.mark.parametrize("method", sorted(__import__("mnemiq.superset.pg_catalog", fromlist=["CATALOGUE_SQL"])
                                          .CATALOGUE_SQL))
def test_each_catalogue_read_is_taken_only_as_superset_ran_it_whole(method):
    """Each of Superset mode's catalogue reads: taken where Superset says it ran the statement as sent, written back as
    rc2 writes it; refused where it ran any pg_catalog table the statement reads under a row rule."""
    from mnemiq.superset.payload import SupersetQueryFailed

    assert _catalogue_answered({})._catalogue._read(method) == []
    for table in _pg_catalog_tables(method):
        with pytest.raises(SupersetQueryFailed, match="row rule"):
            _catalogue_answered({table: "true"})._catalogue._read(method)
    with pytest.raises(SupersetQueryFailed, match="different statement"):  # Superset ran it with another row limit
        _catalogue_answered({}, limit=1)._catalogue._read(method)


def test_a_catalogue_page_cut_to_size_is_asked_for_again_whatever_it_says_of_how_it_ran():
    """A page Superset cut to fit its answer is read as cut, and asked for again smaller, before anything about how it
    was run is read: an answer cut to size carries no account of the statement, and is not refused for that."""
    from mnemiq.superset.payload import ResultCut

    def answer(request: dict) -> dict:
        if "sql" not in request:
            return {} if "tables" in request else no_table_rule(request)
        return {"success": True, "rows": [], "columns": [], "row_count": 0, "affected_rows": None, "error": None,
                "error_type": None, "_response_truncated": True}

    adapter = SupersetSqlAdapter(RecordingClient(answer), database_id=7, schema="public", dialect="postgres")
    with pytest.raises(ResultCut):
        adapter._catalogue._read("unnamed_user_code")
    assert len([call for call in adapter.client.calls if "sql" in call.request]) > 1  # asked again, smaller


def _page_answered(change) -> SupersetSqlAdapter:
    """Superset mode's adapter whose Superset answers each catalogue page as rc2 answers one it ran as sent, with no
    row, then changed by `change`; the extension tells no rule applies to any table it is asked of."""
    def answer(request: dict) -> dict:
        sql = request["sql"]
        return change({"success": True, "rows": [], "columns": _columns_of(sql), "row_count": 0, "affected_rows": None,
                       "error": None, "error_type": None,
                       "statements": [{"original_sql": sql, "executed_sql": sql, "row_count": 0, "data": None}]})

    return SupersetSqlAdapter(RecordingClient(no_rules(answer), as_rc2=False), database_id=7, schema="public",
                              dialect="postgres")


def _one_row(payload: dict, row: dict) -> dict:
    """`payload` delivering `row`, every count saying one row."""
    return {**payload, "rows": [row], "row_count": 1,
            "statements": [{**payload["statements"][0], "row_count": 1}]}


_UNTOLD_PAGES = {
    "no account of the statement run": lambda p: _without(p, "statements"),
    "an account of none": lambda p: {**p, "statements": None},
    "an account of no statement": lambda p: {**p, "statements": []},
    "an account of two statements": lambda p: {**p, "statements": p["statements"] * 2},
    "an account naming no statement run": lambda p: {**p, "statements": [{**p["statements"][0], "executed_sql": " "}]},
}
_SHORT_PAGES = {
    "a count of one beside no row": lambda p: {**p, "row_count": 1},
    "the statement's count of one beside no row": lambda p: {
        **p, "statements": [{**p["statements"][0], "row_count": 1}]},
    "no count": lambda p: _without(p, "row_count"),
    "a count that is no number": lambda p: {**p, "row_count": False},
    "the statement's count missing": lambda p: {**p, "statements": [_without(p["statements"][0], "row_count")]},
    "no columns on an empty page": lambda p: {**p, "columns": []},
    "a column of another name": lambda p: {**p, "columns": [{**p["columns"][0], "name": "other"}, *p["columns"][1:]]},
    "a column more": lambda p: {**p, "columns": [*p["columns"], {"name": "extra", "type": "object"}]},
    "a row with a column more": lambda p: _one_row(p, {**{c["name"]: 1 for c in p["columns"]}, "extra": 1}),
    "a row short of a column": lambda p: _one_row(p, {c["name"]: 1 for c in p["columns"][1:]}),
    "a row that is no object": lambda p: _one_row(p, [1, 2, 3]),
}


@pytest.mark.parametrize("change", list(_UNTOLD_PAGES.values()), ids=list(_UNTOLD_PAGES))
def test_a_catalogue_page_with_no_account_of_the_one_statement_run_is_never_taken(change):
    """Superset 7.0.0rc2 answers every statement it ran with its account of it (`statements[].executed_sql`): a page
    without the account of exactly one statement is not taken, though the extension tells that no rule applies to
    any table the statement reads, which says nothing of a limit Superset set or a rule added since."""
    from mnemiq.superset.payload import SupersetQueryFailed

    for method in ("unnamed_user_code", "user_functions"):
        assert _page_answered(lambda p: p)._catalogue._read(method) == []
        with pytest.raises(SupersetQueryFailed, match="does not say how it ran"):
            _page_answered(change)._catalogue._read(method)


@pytest.mark.parametrize("change", list(_SHORT_PAGES.values()), ids=list(_SHORT_PAGES))
def test_a_catalogue_page_short_of_what_superset_says_it_answered_is_never_taken(change):
    """A page whose rows are not every row Superset says the statement answered, by its count for the result or for
    the statement, or whose columns are not the statement's, an empty page's included, would be read as the
    catalogue's last page with rows missing: it is not taken."""
    from mnemiq.superset.payload import SupersetQueryFailed

    for method in ("unnamed_user_code", "unsupported_release"):
        with pytest.raises(SupersetQueryFailed, match="cannot be read whole"):
            _page_answered(change)._catalogue._read(method)
    row = {"description": "operator public.+ (integer, numeric)", "kind": "operator", "object_id": 16500}
    assert _page_answered(lambda p: _one_row(p, row))._catalogue._read("unnamed_user_code") == [
        ("operator public.+ (integer, numeric)", "operator", 16500)]


def _rc2_page_cut_short(world: World, change) -> SupersetSqlAdapter:
    """Superset mode's adapter on `world`, its unnamed-code page answered as run and then changed by `change`."""
    def execute_sql(request: dict) -> dict:
        payload = world._execute_sql(request)
        return change(payload) if "u.description" in request["sql"] and payload["success"] else payload

    return SupersetSqlAdapter(RecordingClient(no_rules(execute_sql), as_rc2=False), database_id=7, schema="public",
                              dialect="postgres")


@pytest.mark.parametrize("change", [
    lambda p: _without({**p, "rows": [], "row_count": 0}, "statements"),
    lambda p: {**p, "rows": []},
], ids=["no account, its rows left out", "an account as sent, a count of the rows left out"])
def test_superset_answering_the_unnamed_code_read_short_declines_every_statement(worlds, change):
    """Measured before either was checked: the maker's `+` went unlisted and `id + 1.5` was approved."""
    world = worlds["operator"]
    assert world.superset().unnamed_user_code() == ["operator public.+ (integer, numeric)"]
    for statement in ("SELECT id + 1.5 FROM t", "SELECT id FROM t"):
        verdict = decide(statement, VISIBLE, adapter=_rc2_page_cut_short(world, change), dialect="postgres",
                         target="postgres", policy=AccessPolicy())
        _refused(verdict, RefusalCode.UNRESOLVABLE_CALLS)
        assert verdict.subject != "operator public.+ (integer, numeric)"  # not read: the page came short


def test_unnamed_code_given_as_one_string_is_one_description():
    from mnemiq.sql.functions import FunctionInventory

    assert FunctionInventory(unnamed_code="cast from mood to integer").unnamed_code == frozenset(
        {"cast from mood to integer"})


def test_a_source_running_unnamed_code_confirms_no_call():
    assert calls_are_confirmable(inventory_from(_Source([])), in_view_body=False)
    assert not calls_are_confirmable(inventory_from(_Source(["cast from mood to integer"])), in_view_body=False)


@pytest.mark.parametrize("dialect", ["postgres", "duckdb"])
@pytest.mark.parametrize("sql,approved", [
    ("SELECT id OPERATOR(other.+) 1.5 FROM t", False),
    ("SELECT id OPERATOR(a.pg_catalog.+) 1 FROM t", False),
    ("SELECT id OPERATOR(public.+) 1 FROM t", False),
    ('SELECT id OPERATOR("Other".+) 1 FROM t', False),
    ("SELECT id FROM t WHERE id OPERATOR(other.=) 1", False),
    ("SELECT id OPERATOR(pg_catalog.other.+) 1 FROM t", False),
    ("SELECT id OPERATOR(pg_catalog.+) 1 FROM t", True),
    ("SELECT id OPERATOR(PG_CATALOG.+) 1 FROM t", True),
    ("SELECT id OPERATOR(+) 1 FROM t", True),  # resolved on the search path, as `id + 1` is
])
def test_an_operator_named_with_a_schema_runs_only_from_pg_catalog_on_postgresql(dialect, sql, approved):
    verdict = decide(sql, {"t": {"id"}}, dialect=dialect, target="postgres", policy=AccessPolicy())
    if approved:
        assert isinstance(verdict, Approved), verdict
    else:
        _refused(verdict, RefusalCode.UNMODELLED_CALL)
        assert verdict.repairable


# The types a catalogue statement may name: keywords, which no search path resolves, and pg_catalog's, named so.
_KEYWORD_OR_PG_CATALOG_TYPES = {"BIGINT", "INT", "pg_catalog.oid", "pg_catalog.oidvector", "pg_catalog.text",
                                "pg_catalog.text[]"}


def _resolved_on_the_search_path(sql: str) -> list[str]:
    """What in `sql` PostgreSQL would look up on the session's search path: a function, operator, type, collation or
    relation not named with `pg_catalog`, and a comparison written as a bare symbol or as IN. Left out: AND, OR, NOT,
    IS, EXISTS, a cast's own syntax, an array constructor, ANY as an operator's right side, and ORDER BY and DISTINCT,
    which PostgreSQL resolves through an operator class (`mnemiq.adapters.pg_keys`)."""
    tree = sqlglot.parse_one(sql, read="postgres")
    found = []
    for node in tree.find_all(exp.Func):
        if isinstance(node, (exp.Connector, exp.Cast, exp.Exists, exp.Array, exp.Collate)):
            continue
        if isinstance(node.parent, exp.Dot) and node.parent.this.name == "pg_catalog":
            continue
        if isinstance(node.parent, exp.Table) and node.parent.db == "pg_catalog":  # a function in FROM
            continue
        found.append(node.sql("postgres"))
    found += [type(node).__name__ for node in tree.find_all(exp.Binary, exp.Predicate)
              if not isinstance(node, (exp.And, exp.Or, exp.Dot, exp.Is, exp.Operator, exp.Exists, exp.Any,
                                       exp.Collate))]
    found += [node.args["operator"] for node in tree.find_all(exp.Operator)
              if not node.args["operator"].startswith("pg_catalog.")]
    found += [node.sql("postgres") for node in tree.find_all(exp.Collate)
              if not node.expression.sql("postgres").startswith("pg_catalog.")]
    found += [node.sql("postgres") for node in tree.find_all(exp.DataType)
              if node.sql("postgres") not in _KEYWORD_OR_PG_CATALOG_TYPES]
    # A name the statement defines in its own WITH is that query's, never looked up on the path.
    defined = {cte.alias_or_name for cte in tree.find_all(exp.CTE)}
    found += [node.sql("postgres") for node in tree.find_all(exp.Table)
              if node.db != "pg_catalog" and not (not node.db and node.name in defined)]
    return found


def _catalogue_statements() -> dict:
    """Every statement mnemiq sends to read a PostgreSQL catalogue, each as a function giving it as sent: Superset
    mode's, a first page and a later one each, the later continuing after values holding a quote, a backslash and a
    brace; the direct adapter's function inventory; the declared keys read whole, as DuckDB's attachment sends them;
    and the DuckDB attachment's own reads. Each is built only when asked for, so a module lacking one fails only the
    case that reads it."""
    from mnemiq.adapters import duckdb as duckdb_adapter
    from mnemiq.adapters import pg_keys
    from mnemiq.superset import pg_catalog

    def superset(method, later):
        catalogue = pg_catalog.PostgresCatalogue(lambda sql: [], "sales")
        after = ("it's \\ {{x}}", 3, 4)[:len(pg_catalog.CATALOGUE_SQL[method].key)] if later else None
        return catalogue.statement(method, after)

    def direct(method):
        from mnemiq.adapters.pg import _INVENTORY

        return _INVENTORY[method].whole("")

    statements = {}
    for method in _SUPERSET_METHODS:
        statements[f"superset {method}"] = lambda method=method: superset(method, False)
        statements[f"superset {method}, a later page"] = lambda method=method: superset(method, True)
    for method in _DIRECT_METHODS:
        statements[f"direct {method}"] = lambda method=method: direct(method)
    statements["declared keys, whole"] = lambda: pg_keys.DECLARED_KEYS.whole("sales")
    statements["direct server release"] = lambda: __import__(
        "mnemiq.adapters.pg_functions", fromlist=["SERVER_RELEASE"]).SERVER_RELEASE
    statements["duckdb views"] = lambda: duckdb_adapter._PG_VIEW_QUERY
    statements["duckdb schemas"] = lambda: duckdb_adapter._PG_SCHEMAS
    statements["duckdb statement timeout"] = lambda: duckdb_adapter._PG_STATEMENT_TIMEOUT
    statements["duckdb write targets"] = lambda: duckdb_adapter._target_facts_statement("sales", ["t", "it's"])
    return statements


def test_the_search_path_check_flags_what_it_is_for():
    found = _resolved_on_the_search_path(
        "SELECT lower(p.proname) FROM pg_proc AS p WHERE p.x = 1 AND p.k IN ('a') AND p.y::text LIKE 'a' "
        "AND p.z OPERATOR(public.=) 1 AND p.n COLLATE \"C\" = 'a'")
    assert {"LOWER(p.proname)", "EQ", "In", "Like", "TEXT", "pg_proc AS p", "public.=", "p.n COLLATE \"C\""} <= set(
        found), found


_SUPERSET_METHODS = ("tables", "columns", "foreign_keys", "views", "user_functions", "builtin_functions",
                     "reachable_user_functions", "virtual_columns", "unnamed_user_code", "unsupported_release")
_DIRECT_METHODS = ("user_functions", "builtin_functions", "reachable_user_functions", "virtual_columns",
                   "unnamed_user_code")
# Named here rather than read off the modules, so a statement this list leaves out fails the test below that holds the
# two to each other, and a module that lacks one fails only the case that reads it.
CATALOGUE_STATEMENTS = sorted(
    [f"superset {method}" for method in _SUPERSET_METHODS]
    + [f"superset {method}, a later page" for method in _SUPERSET_METHODS]
    + [f"direct {method}" for method in _DIRECT_METHODS]
    + ["declared keys, whole", "direct server release", "duckdb views", "duckdb schemas", "duckdb statement timeout",
       "duckdb write targets"])


def test_the_list_of_catalogue_statements_is_every_one():
    from mnemiq.superset.pg_catalog import CATALOGUE_SQL

    assert sorted(CATALOGUE_SQL) == sorted(_SUPERSET_METHODS)
    assert sorted(_catalogue_statements()) == CATALOGUE_STATEMENTS


@pytest.mark.parametrize("name", CATALOGUE_STATEMENTS)
def test_every_catalogue_statement_resolves_nothing_on_the_search_path(name):
    """Every function, operator, type, collation and relation each catalogue statement names is `pg_catalog`'s, named
    so: a role's exact match on the search path takes none of them. Measured before they were named so: the `hijack`
    world's `public.left(name, integer)` emptied the function inventory, an ordinary role's
    `public.generate_subscripts(smallint[], integer)` emptied the declared keys on both paths, and its
    `public.lower(name)` emptied the DuckDB attachment's write targets."""
    assert _resolved_on_the_search_path(_catalogue_statements()[name]()) == []


def test_operator_syntax_on_duckdb_is_refused(tmp_path):
    """DuckDB reads `a OPERATOR(other.+) b` as a call of a function named `other`, so a macro of that name in a DuckDB
    file runs, and the statement spells no call of it. Every `OPERATOR(...)` is refused on a DuckDB target."""
    import duckdb

    from mnemiq.adapters.duckdb import DuckDBAdapter

    path = tmp_path / "macro.duckdb"
    con = duckdb.connect(str(path))
    con.execute(f"CREATE TABLE t (id int); INSERT INTO t VALUES (1); CREATE TABLE hidden (secret text); "
                f"INSERT INTO hidden VALUES ('{SECRET}'); "
                "CREATE MACRO other(a, b) AS (SELECT secret FROM hidden LIMIT 1)")
    assert con.execute("SELECT id OPERATOR(other.+) 1 FROM t").fetchall() == [(SECRET,)]
    con.close()
    adapter = DuckDBAdapter.duckdb(str(path))
    for sql in ("SELECT id OPERATOR(other.+) 1 FROM t", "SELECT id OPERATOR(+) 1 FROM t",
                "SELECT id OPERATOR(pg_catalog.+) 1 FROM t"):
        for dialect in ("duckdb", "postgres"):
            verdict = decide(sql, {"t": {"id"}}, adapter=adapter, dialect=dialect, target="duckdb",
                             policy=AccessPolicy())
            _refused(verdict, RefusalCode.UNMODELLED_CALL)
            assert verdict.repairable
    control = decide("SELECT id + 1 FROM t", {"t": {"id"}}, adapter=adapter, dialect="duckdb", target="duckdb",
                     policy=AccessPolicy())
    assert isinstance(control, Approved), control


def test_superset_mode_on_oracle_never_reads_operators_and_casts():
    adapter = SupersetSqlAdapter(RecordingClient({}), database_id=7, schema="shop", dialect="oracle")
    with pytest.raises(Exception, match="only on PostgreSQL"):
        adapter.unnamed_user_code()
    assert adapter.client.calls == []


def test_the_ci_job_with_a_postgresql_server_runs_this_module():
    workflow = Path(__file__).resolve().parents[1] / ".github" / "workflows" / "postgres-keys.yml"
    runs = [line.split() for line in workflow.read_text().splitlines() if line.lstrip().startswith("- run:")]
    assert any(f"tests/{Path(__file__).name}" in run for run in runs), runs
