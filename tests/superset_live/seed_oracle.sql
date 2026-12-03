-- The live suite's second source database: `seed.sql`'s synthetic rows in Oracle's form, for Oracle 23ai and later, run
-- as the schema's owner by `setup_superset.py oracle`. Each statement ends with a line holding `/` alone, as SQL*Plus
-- reads a script, so a PL/SQL body's own semicolons stay inside it.
--
-- policy           300 policies, 100 in each of three regions; in each region 60 active, 20 expired, 20 cancelled.
--                  Its `doc` is JSON held as text, checked `IS JSON`.
-- party            two parties per policy, its `role` holding two values.
-- policy_by_region a view over policy.
-- "Policy Lines"   a table whose name needs quoting.
-- coverage         a range-partitioned table that a foreign key references and that declares one of its own.
--
-- `seed.sql`'s function in a schema off the search path is made by `setup_superset.py oracle` itself, as the database's
-- administrator, in a schema of its own (`median` there): the owner holds no privilege to make objects outside its own
-- schema.

CREATE TABLE policy (
    id NUMBER(10) PRIMARY KEY,
    region VARCHAR2(20) NOT NULL,
    status VARCHAR2(20) NOT NULL,
    premium NUMBER(10, 2) NOT NULL,
    issued DATE NOT NULL,
    doc VARCHAR2(4000) CHECK (doc IS JSON)
)
/

INSERT INTO policy (id, region, status, premium, issued, doc)
SELECT g,
       CASE MOD(g - 1, 3) WHEN 0 THEN 'west' WHEN 1 THEN 'east' ELSE 'central' END,
       CASE MOD(TRUNC((g - 1) / 3), 5) WHEN 2 THEN 'expired' WHEN 3 THEN 'cancelled' ELSE 'active' END,
       ROUND(100 + MOD(g * 37, 900) + MOD(g * 13, 100) / 100, 2),
       DATE '2024-01-01' + MOD(g * 7, 365),
       CASE WHEN MOD(g, 25) = 0 THEN NULL
            ELSE JSON_OBJECT('channel' VALUE CASE MOD(g * 5, 3) WHEN 0 THEN 'web' WHEN 1 THEN 'agent' ELSE 'phone' END,
                             'riders' VALUE MOD(g, 4))
       END
FROM (SELECT LEVEL AS g FROM DUAL CONNECT BY LEVEL <= 300)
/

CREATE TABLE party (
    id NUMBER(10) PRIMARY KEY,
    policy_id NUMBER(10) NOT NULL REFERENCES policy (id),
    role VARCHAR2(20) NOT NULL
)
/

INSERT INTO party (id, policy_id, role)
SELECT g, 1 + TRUNC((g - 1) / 2), CASE WHEN MOD(g, 2) = 1 THEN 'insured' ELSE 'nominee' END
FROM (SELECT LEVEL AS g FROM DUAL CONNECT BY LEVEL <= 600)
/

CREATE VIEW policy_by_region AS
SELECT region, COUNT(*) AS policies
FROM policy
GROUP BY region
/

CREATE TABLE "Policy Lines" (
    line_id NUMBER(10) PRIMARY KEY,
    policy_id NUMBER(10) NOT NULL REFERENCES policy (id),
    amount NUMBER(10, 2) NOT NULL
)
/

INSERT INTO "Policy Lines" (line_id, policy_id, amount)
SELECT g, 1 + MOD(g - 1, 300), ROUND(10 + MOD(g * 17, 190) + MOD(g * 7, 100) / 100, 2)
FROM (SELECT LEVEL AS g FROM DUAL CONNECT BY LEVEL <= 450)
/

CREATE TABLE coverage (
    id NUMBER(10) PRIMARY KEY,
    policy_id NUMBER(10) NOT NULL REFERENCES policy (id),
    kind VARCHAR2(20) NOT NULL
)
PARTITION BY RANGE (id) (
    PARTITION coverage_low VALUES LESS THAN (301),
    PARTITION coverage_high VALUES LESS THAN (601)
)
/

INSERT INTO coverage (id, policy_id, kind)
SELECT g, 1 + MOD(g - 1, 300), CASE MOD(g, 3) WHEN 0 THEN 'base' WHEN 1 THEN 'rider' ELSE 'waiver' END
FROM (SELECT LEVEL AS g FROM DUAL CONNECT BY LEVEL <= 600)
/

CREATE TABLE coverage_claim (
    id NUMBER(10) PRIMARY KEY,
    coverage_id NUMBER(10) NOT NULL REFERENCES coverage (id),
    amount NUMBER(10, 2) NOT NULL
)
/

INSERT INTO coverage_claim (id, coverage_id, amount)
SELECT g, 1 + MOD(g * 7, 600), ROUND(50 + MOD(g * 29, 950) + MOD(g * 3, 100) / 100, 2)
FROM (SELECT LEVEL AS g FROM DUAL CONNECT BY LEVEL <= 120)
/

COMMIT
/

BEGIN
    DBMS_STATS.GATHER_SCHEMA_STATS(USER);
END;
/
