"""The fan-out check (register M109): refuse an aggregate whose rows a join has multiplied.

The fixtures restate, against a hand-built profile instead of a live database, the controls the
rule was validated against before any accuracy number was read, plus the edges the engine port
adds.
"""
from __future__ import annotations

import pytest
import sqlglot
from sqlglot import exp

from mnemiq.contract import Column, Snapshot
from mnemiq.sql.fanout_check import KeyFacts, OffGrain, check_fanout, key_facts, tables_off_their_grain, value_terms
from mnemiq.sql.verdict import RefusalCode

# The acme_syn shapes, profiled the way the glossary arm found them: 30,000 claims over 23,322
# policies, 125,000 premium rows over 50,000 policies, one dim_policy row per policy.
_PROFILE = {
    # table: {column: (row_count, distinct_count, null_count)}
    "fact_claim": {"claim_id": (30000, 30000, 0), "policy_id": (30000, 23322, 0),
                   "paid_amount_cents": (30000, 29000, 0), "settlement_days": (30000, 400, 0)},
    "fact_premium": {"premium_id": (125000, 125000, 0), "policy_id": (125000, 50000, 0),
                     "earned_premium_cents": (125000, 90000, 0)},
    "dim_policy": {"policy_id": (50000, 50000, 0), "region": (50000, 4, 0)},
    "policy": {"policy_id": (50000, 50000, 0)},
    "claim": {"claim_id": (30000, 30000, 0), "policy_id": (30000, 23322, 0),
              "settlement_days": (30000, 400, 0)},
    "claim_amount": {"claim_id": (90000, 30000, 0), "amount_component_type": (90000, 3, 0),
                     "amount": (90000, 80000, 0)},
}


def _snapshot(profile=_PROFILE) -> Snapshot:
    return Snapshot(
        version="v1", source_id="acme", created_at="t",
        columns=[
            Column(id=f"{t}.{c}", object_id=t, name=c,
                   row_count=r, distinct_count=d, null_count=n)
            for t, cols in profile.items() for c, (r, d, n) in cols.items()
        ],
    )


VISIBLE = {t: set(cols) for t, cols in _PROFILE.items()}
KEYS = key_facts(_snapshot())


def _check(sql: str, keys=KEYS, visible=VISIBLE):
    return check_fanout(sqlglot.parse_one(sql, read="duckdb"), visible, keys)


# A retail star: many line items per order and per product, one products row per product.
_RETAIL = {
    "order_items": {"order_id": (1000, 300, 0), "product_id": (1000, 50, 0),
                    "quantity": (1000, 20, 0)},
    "products": {"product_id": (50, 50, 0), "unit_price": (50, 40, 0), "category": (50, 5, 0)},
}


def _check_profile(sql: str, profile: dict):
    return _check(sql, keys=key_facts(_snapshot(profile)),
                  visible={t: set(c) for t, c in profile.items()})


def _check_retail(sql: str):
    return _check_profile(sql, _RETAIL)


# Tables that join by no equi-key: a rates table beside the acme facts, and price tiers matched to
# line items by a quantity range.
_WITH_FX = {**_PROFILE, "fx": {"ccy": (10, 10, 0), "rate": (10, 8, 0), "valid_from": (10, 10, 0),
                               "valid_to": (10, 10, 0)}}
_WITH_TIERS = {**_RETAIL, "tiers": {"lo": (5, 5, 0), "hi": (5, 5, 0), "discount": (5, 5, 0)}}


# -- key facts ------------------------------------------------------------------------------------


def test_a_key_is_unique_when_every_non_null_value_is_distinct():
    snap = Snapshot(version="v1", source_id="s", created_at="t", columns=[
        Column(id="t.a", object_id="t", name="a", row_count=10, distinct_count=10, null_count=0),
        Column(id="t.b", object_id="t", name="b", row_count=10, distinct_count=7, null_count=3),
        Column(id="t.c", object_id="t", name="c", row_count=10, distinct_count=6, null_count=3),
    ])
    assert key_facts(snap) == {("t", "a"): True, ("t", "b"): True, ("t", "c"): False}


@pytest.mark.parametrize("counts", [
    {"row_count": None, "distinct_count": 10, "null_count": 0},
    {"row_count": 10, "distinct_count": None, "null_count": 0},
    {"row_count": 10, "distinct_count": 10, "null_count": None},
    {},
], ids=["row_count", "distinct_count", "null_count", "none_measured"])
def test_an_unmeasured_column_is_absent_not_guessed(counts):
    """`distinct_count=None` is what profiling writes for a column it could not count (a LOB, a
    user-defined type). Any one count missing leaves uniqueness undecided, and reading that as
    either answer would make the guard guess."""
    snap = Snapshot(version="v1", source_id="s", created_at="t", columns=[
        Column(id="t.a", object_id="t", name="a", **counts),
    ])
    assert key_facts(snap) == {}


# -- fires ------------------------------------------------------------------------------------------


def test_the_14b_loss_ratio_is_refused():
    """The query the local 14B wrote for loss ratio in every glossary arm: 1.034778 against a
    correct 0.247626, approved every time."""
    verdict = _check(
        "SELECT SUM(fact_claim.paid_amount_cents) / SUM(fact_premium.earned_premium_cents) "
        "AS loss_ratio FROM fact_claim JOIN fact_premium "
        "ON fact_claim.policy_id = fact_premium.policy_id"
    )
    assert verdict is not None and verdict.code == RefusalCode.FAN_OUT
    assert verdict.repairable


def test_a_duplicating_join_two_hops_away_is_still_found():
    """claim -> policy is many-to-one and harmless; policy -> fact_premium is where the claim rows
    repeat. The walk has to carry on through the harmless hop to find it."""
    verdict = _check(
        "SELECT dim_policy.region, SUM(fact_claim.paid_amount_cents) / "
        "SUM(fact_premium.earned_premium_cents) FROM fact_claim "
        "JOIN policy ON fact_claim.policy_id = policy.policy_id "
        "JOIN dim_policy ON policy.policy_id = dim_policy.policy_id "
        "JOIN fact_premium ON policy.policy_id = fact_premium.policy_id GROUP BY dim_policy.region"
    )
    assert verdict is not None and verdict.code == RefusalCode.FAN_OUT


def test_a_using_join_is_read_as_an_equi_join():
    verdict = _check(
        "SELECT p.region, SUM(f.paid_amount_cents) / SUM(fp.earned_premium_cents) "
        "FROM fact_claim f JOIN fact_premium fp USING (policy_id) "
        "JOIN dim_policy p USING (policy_id) GROUP BY 1"
    )
    assert verdict is not None and verdict.code == RefusalCode.FAN_OUT


def test_a_where_clause_join_is_read_as_an_equi_join():
    verdict = _check(
        "SELECT SUM(c.paid_amount_cents) FROM fact_claim c, fact_premium p "
        "WHERE c.policy_id = p.policy_id"
    )
    assert verdict is not None and verdict.code == RefusalCode.FAN_OUT


def test_a_conditional_sum_whose_value_comes_from_the_repeated_table_is_refused():
    verdict = _check(
        "SELECT SUM(CASE WHEN a.amount_component_type = 'loss_payment' THEN c.settlement_days "
        "ELSE 0 END) FROM claim c JOIN claim_amount a ON a.claim_id = c.claim_id"
    )
    assert verdict is not None and verdict.code == RefusalCode.FAN_OUT


def test_a_dimension_attribute_summed_alone_over_its_facts_is_refused():
    """A term with one table behaves as it did before terms: `p` repeats, and it is all there is."""
    verdict = _check_retail(
        "SELECT SUM(p.unit_price) FROM order_items li JOIN products p "
        "ON li.product_id = p.product_id"
    )
    assert verdict is not None and verdict.code == RefusalCode.FAN_OUT


def test_a_product_of_two_repeated_tables_is_refused():
    """Every table in the term repeats, so no grain counts each row once."""
    verdict = _check(
        "SELECT SUM(c.paid_amount_cents * p.earned_premium_cents) FROM fact_claim c "
        "JOIN fact_premium p ON c.policy_id = p.policy_id"
    )
    assert verdict is not None and verdict.code == RefusalCode.FAN_OUT


@pytest.mark.parametrize("argument", [
    "li.quantity + p.unit_price",
    "li.quantity - p.unit_price",
    "(li.quantity + p.unit_price)",
    "IF(li.quantity > 10, li.quantity, p.unit_price)",
    "IF(li.quantity > 10, 1, 0) * p.unit_price",
    "CASE WHEN li.quantity > 10 THEN li.quantity ELSE p.unit_price END",
    "COALESCE(li.quantity + p.unit_price, 0)",
    "CAST(li.quantity + p.unit_price AS DOUBLE)",
    "-(li.quantity + p.unit_price)",
    "(li.quantity + p.unit_price) * 1.0",
    "(li.quantity + p.unit_price) / 2",
    "(li.quantity + 1) * p.unit_price",
    "(li.quantity - 1) * p.unit_price",
    "COALESCE(li.quantity, 1) * p.unit_price",
    "NULLIF(li.quantity + p.unit_price, 0)",
    "ROUND(li.quantity + p.unit_price, 2)",
])
def test_a_term_that_reads_only_the_repeated_table_is_refused_wherever_it_sits(argument):
    """Added, in a branch, under a function, or multiplied out -- `(li.quantity + 1) *
    p.unit_price` is `li.quantity * p.unit_price + p.unit_price` -- `p.unit_price` is summed on
    its own and repeats. Read as one term with `li`, each of these would pass as a line total."""
    verdict = _check_retail(
        f"SELECT SUM({argument}) FROM order_items li JOIN products p "
        "ON li.product_id = p.product_id"
    )
    assert verdict is not None and verdict.code == RefusalCode.FAN_OUT


_CHASM = "FROM fact_claim c JOIN fact_premium p ON c.policy_id = p.policy_id"


@pytest.mark.parametrize("joined", [
    f"{_CHASM} CROSS JOIN fx",
    "FROM fact_claim c, fact_premium p, fx WHERE c.policy_id = p.policy_id",
    f"{_CHASM} JOIN fx ON c.settlement_days BETWEEN fx.valid_from AND fx.valid_to",
    f"{_CHASM} JOIN fx ON fx.ccy = UPPER(CAST(c.claim_id AS VARCHAR))",
], ids=["cross", "comma", "range", "expression"])
def test_a_cross_joined_table_cannot_excuse_an_inflated_term(joined):
    """No walk marks `fx` repeated because no key reaches it -- which is not the same as `fx`
    appearing once per row. Only a table keyed to every other one, and repeated by none, can carry
    a term at its own grain; read as one, `fx` excused a claim total inflated by premiums."""
    verdict = _check_profile(f"SELECT SUM(c.paid_amount_cents * fx.rate) {joined}", _WITH_FX)
    assert verdict is not None and verdict.code == RefusalCode.FAN_OUT


def test_a_scalar_subquery_column_is_not_an_owner():
    """`rate` belongs to the subquery's scope. Read as an owner here it resolved to nothing, and an
    unresolved owner excuses the term."""
    verdict = _check_profile(
        f"SELECT SUM(c.paid_amount_cents * (SELECT MAX(rate) FROM fx)) {_CHASM}", _WITH_FX
    )
    assert verdict is not None and verdict.code == RefusalCode.FAN_OUT


_LINES = "FROM order_items li JOIN products p ON li.product_id = p.product_id"


@pytest.mark.parametrize("sql, profile", [
    ("SELECT SUM((SELECT MAX(x.rate) FROM fx x WHERE x.valid_from = c.settlement_days)) "
     f"{_CHASM}", _WITH_FX),
    ("SELECT SUM(li.quantity + (SELECT MAX(x.unit_price) FROM products x "
     f"WHERE x.product_id = p.product_id)) {_LINES}", _RETAIL),
    (f"SELECT SUM((SELECT MAX(t.discount) FROM tiers t WHERE t.lo = p.product_id)) {_LINES}",
     _WITH_TIERS),
], ids=["claim_rate", "line_price", "line_tier"])
def test_a_correlated_reference_inside_a_subquery_is_still_an_owner(sql, profile):
    """`c.settlement_days` inside the subquery is a value of the outer row, so the subquery repeats
    with `c`. Dropped with the subquery's own columns, it left the term ownerless and an inflated
    sum approved: 15 against a true 5 in DuckDB for the first case."""
    verdict = _check_profile(sql, profile)
    assert verdict is not None and verdict.code == RefusalCode.FAN_OUT


def test_a_shadowed_alias_inside_a_subquery_is_not_the_outer_table():
    """Inside the subquery `p` is `tiers`, not the outer `products`; read as the outer `p`, which
    repeats per line item, it would refuse a sum of one constant subquery value."""
    assert _check_profile(
        f"SELECT SUM((SELECT MAX(p.discount) FROM tiers p)) {_LINES}", _WITH_TIERS
    ) is None


def test_a_range_joined_tier_cannot_excuse_a_repeated_price():
    """`p` repeats per line item, and nothing shows the range-joined tier appears once per line
    item, so the tier cannot carry `p.unit_price` at a grain of its own."""
    verdict = _check_profile(
        "SELECT SUM(p.unit_price * t.discount) FROM order_items li JOIN products p "
        "ON li.product_id = p.product_id JOIN tiers t ON li.quantity BETWEEN t.lo AND t.hi",
        _WITH_TIERS,
    )
    assert verdict is not None and verdict.code == RefusalCode.FAN_OUT


@pytest.mark.parametrize("argument, refused", [
    ("p.unit_price / COALESCE(li.quantity, 1)", True),
    ("p.unit_price / CASE WHEN li.quantity > 0 THEN li.quantity ELSE 1 END", True),
    ("p.unit_price / NULLIF(li.quantity, 0)", False),
    ("p.unit_price / li.quantity", False),
    ("p.unit_price / (li.quantity + 1)", False),
])
def test_a_conditional_denominator_is_split_like_a_conditional_factor(argument, refused):
    """Where `li.quantity` is null, `p.unit_price / COALESCE(li.quantity, 1)` divides by 1 and sums
    `p.unit_price` alone -- as `p.unit_price * COALESCE(li.quantity, 1)` does, which was refused
    while the quotient was approved. A sum is not split: 1 / (a + b) is not 1/a + 1/b."""
    profile = {**_RETAIL, "order_items": {**_RETAIL["order_items"], "quantity": (1000, 20, 5)}}
    verdict = _check_profile(
        f"SELECT SUM({argument}) FROM order_items li JOIN products p "
        "ON li.product_id = p.product_id", profile,
    )
    assert (verdict is not None and verdict.code == RefusalCode.FAN_OUT) is refused


def test_a_capped_product_keeps_its_constant_term():
    """Seven `(li.quantity + 1)` factors pass the expansion cap. The fallback dropped the constant
    term, so `p.unit_price` alone -- refused with one factor -- merged into `li`'s terms and the
    same sum was approved. It keeps only a constant the product had: with none in any factor,
    every term still reads `li`."""
    def check(factor: str, n: int):
        factors = " * ".join([factor] * n)
        return _check_retail(
            f"SELECT SUM({factors} * p.unit_price) FROM order_items li "
            "JOIN products p ON li.product_id = p.product_id"
        )

    for n in (1, 7):
        verdict = check("(li.quantity + 1)", n)
        assert verdict is not None and verdict.code == RefusalCode.FAN_OUT, n
    assert check("(li.quantity + li.order_id)", 7) is None


def test_a_join_key_repeated_in_where_is_still_one_key():
    """Stated twice, the pair read as a two-column composite the profile cannot settle, and the
    check went silent."""
    verdict = _check(
        "SELECT SUM(c.paid_amount_cents) FROM fact_claim c JOIN fact_premium p "
        "ON c.policy_id = p.policy_id WHERE c.policy_id = p.policy_id"
    )
    assert verdict is not None and verdict.code == RefusalCode.FAN_OUT


def test_a_sum_over_the_asof_right_side_is_still_refused():
    """ASOF never repeats a left row, but one right row can meet many left rows: this premium is
    counted once per claim that matched it."""
    verdict = _check(
        "SELECT SUM(p.earned_premium_cents) FROM fact_claim c ASOF JOIN fact_premium p "
        "ON c.policy_id = p.policy_id"
    )
    assert verdict is not None and verdict.code == RefusalCode.FAN_OUT


def test_a_semi_join_leaves_the_count_over_a_chasm_refused():
    """The SEMI-joined table brings no row into the result. Kept as a table of the join, it could
    never be repeated, and a COUNT refused only when every table is could never fire past it."""
    verdict = _check(
        "SELECT COUNT(*) FROM fact_claim c JOIN fact_premium p ON c.policy_id = p.policy_id "
        "SEMI JOIN dim_policy d ON d.policy_id = c.policy_id"
    )
    assert verdict is not None and verdict.code == RefusalCode.FAN_OUT


_SCD = {
    "orders": {"order_id": (1000, 1000, 0), "customer_id": (1000, 200, 0),
               "amount": (1000, 900, 0), "order_date": (1000, 300, 0)},
    "dim_customer": {"customer_id": (600, 200, 0), "is_current": (600, 2, 0),
                     "valid_from": (600, 500, 0), "valid_to": (600, 400, 200),
                     "segment": (600, 4, 0)},
}


def _scd(sql):
    return _check(sql, keys=key_facts(_snapshot(_SCD)),
                  visible={t: set(c) for t, c in _SCD.items()})


_SCD_JOIN = "SELECT d.segment, SUM(o.amount) FROM orders o JOIN dim_customer d ON d.customer_id = o.customer_id"


_AS_OF = " AND o.order_date BETWEEN d.valid_from AND d.valid_to GROUP BY d.segment"


@pytest.mark.parametrize("narrowing", [
    _AS_OF,
    " WHERE o.amount > 0 AND (o.order_date BETWEEN d.valid_from AND d.valid_to) GROUP BY d.segment",
])
def test_an_as_of_join_to_a_versioned_table_makes_its_key_unknown(narrowing):
    """A type-2 dimension joined as of the fact's date is correct: one version per customer per
    order. Uniqueness is read table-wide and the profile cannot see the dates, so this was
    refused, and every repair that kept the join was refused again until the question deferred.
    A BETWEEN on two of the table's own columns, tested against another table's value, MAY leave
    one row per key; unknown, and unknown never fires."""
    assert _scd(_SCD_JOIN + narrowing) is None


@pytest.mark.parametrize("current_row", [
    " AND d.is_current GROUP BY d.segment",
    " AND d.is_current = 1 GROUP BY d.segment",
    " AND d.is_current IS TRUE GROUP BY d.segment",
    " AND d.valid_to IS NULL GROUP BY d.segment",
])
def test_a_current_row_filter_still_refuses_known_limit(current_row):
    """Correct on a type-2 dimension, and still refused. Syntax cannot tell `is_current` from an
    ordinary binary filter (`is_returned = 'N'`), nor `valid_to IS NULL` from `cancel_date IS
    NULL`; reading them as narrowing let an ordinary filter switch the guard off for an inflated
    sum -- a silent wrong number, where this is a visible deferral. The data tells them apart --
    key uniqueness per partition, profiled at enrichment (test_partition_uniqueness) -- but these
    facts carry no partitions, as an older snapshot does not: then it refuses. Pinned."""
    assert _scd(_SCD_JOIN + current_row) is not None


def test_a_two_valued_filter_on_the_only_repeating_table_still_refuses():
    """Line items repeat each product, and `is_returned = 'N'` keeps many of them per product:
    summing the product's price per kept line item is still inflated."""
    profile = {**_RETAIL, "order_items": {**_RETAIL["order_items"], "is_returned": (1000, 2, 0)}}
    assert _check_profile("SELECT SUM(p.unit_price) FROM order_items li JOIN products p "
                          "ON li.product_id = p.product_id WHERE li.is_returned = 'N'",
                          profile) is not None


def test_a_between_tested_against_the_same_table_does_not_narrow():
    """Only the as-of shape counts: bounds from the versioned table, value from another."""
    assert _scd(_SCD_JOIN + " WHERE d.valid_from BETWEEN d.valid_from AND d.valid_to "
                "GROUP BY d.segment") is not None


def test_a_filter_on_the_join_key_itself_does_not_narrow_it():
    """`d.customer_id = 7` pins the key, not the version: customer 7's history still repeats."""
    assert _scd(_SCD_JOIN + " WHERE d.customer_id = 7 GROUP BY d.segment") is not None


def test_a_range_filter_against_a_literal_does_not_narrow_a_key():
    """A period filter keeps a slice of rows per key, not one row per key: the loss ratio for
    premiums above a threshold still sums each claim once per matching premium."""
    assert _check(_LOSS_RATIO + " WHERE p.earned_premium_cents > 0") is not None


def test_a_filter_on_the_other_table_does_not_excuse_the_repeating_one():
    assert _scd(_SCD_JOIN + " WHERE o.amount = 5 GROUP BY d.segment") is not None


def test_a_count_over_a_chasm_is_refused():
    """Every table repeated: the count is of combinations, not of claims or of premiums."""
    verdict = _check(
        "SELECT COUNT(*) FROM fact_claim c JOIN fact_premium p ON c.policy_id = p.policy_id"
    )
    assert verdict is not None and verdict.code == RefusalCode.FAN_OUT
    assert "COUNT(DISTINCT" in verdict.message


def test_the_table_name_is_matched_ignoring_case():
    verdict = _check(
        "SELECT SUM(C.PAID_AMOUNT_CENTS) FROM FACT_CLAIM C JOIN FACT_PREMIUM P "
        "ON C.POLICY_ID = P.POLICY_ID"
    )
    assert verdict is not None and verdict.code == RefusalCode.FAN_OUT


def test_a_federated_catalog_qualified_name_resolves_to_its_object_id():
    """A federated deployment's object ids are `catalog.table`, and the model writes them that
    way. `object_key` is the one place a table node becomes an object id."""
    profile = {f"pg.{t}": cols for t, cols in _PROFILE.items()}
    visible = {t: set(cols) for t, cols in profile.items()}
    verdict = _check(
        "SELECT SUM(c.paid_amount_cents) FROM pg.fact_claim c JOIN pg.fact_premium p "
        "ON c.policy_id = p.policy_id",
        keys=key_facts(_snapshot(profile)), visible=visible,
    )
    assert verdict is not None and verdict.code == RefusalCode.FAN_OUT


# -- does not fire ----------------------------------------------------------------------------------


def test_the_frontier_loss_ratio_with_a_cte_per_fact_is_approved():
    """What the hosted model wrote with the same definition, and exactly the rewrite the refusal
    asks for. A derived source is opaque and treated as unique, so this has one base table per
    scope and nothing to walk."""
    assert _check(
        "WITH claim_totals AS (SELECT SUM(paid_amount_cents) AS paid FROM fact_claim), "
        "premium_totals AS (SELECT SUM(earned_premium_cents) AS earned FROM fact_premium) "
        "SELECT paid / NULLIF(earned, 0) FROM claim_totals CROSS JOIN premium_totals"
    ) is None


def test_a_per_key_cte_joined_back_to_the_raw_facts_is_refused():
    """The CTE is one row per policy, but joined to the claims each policy's premium repeats once per claim, so the
    denominator is inflated by the claims per policy. This was approved while the guard could not read the CTE (it
    was opaque, M539); the rewrite the refusal asks for aggregates the claims too, below."""
    refusal = _check(
        "WITH prem AS (SELECT policy_id, SUM(earned_premium_cents) AS earned FROM fact_premium "
        "GROUP BY policy_id) SELECT SUM(c.paid_amount_cents) / SUM(prem.earned) "
        "FROM fact_claim c JOIN prem ON c.policy_id = prem.policy_id"
    )
    assert refusal is not None and "each prem row is repeated once per matching fact_claim row" in refusal.message


def test_a_plain_many_to_one_average_is_approved():
    """The negative control the first prototype failed: the policy row repeated per claim is
    policy's repetition, not claim's."""
    assert _check(
        "SELECT d.region, AVG(c.settlement_days) FROM claim c "
        "JOIN policy p ON c.policy_id = p.policy_id "
        "JOIN dim_policy d ON d.policy_id = p.policy_id GROUP BY 1"
    ) is None


def test_a_line_total_over_a_many_to_one_join_is_approved():
    """The canonical revenue query. Each product row meets many line items, so `p` repeats -- but
    the product is computed per line item, line items do not repeat, and the sum is right."""
    revenue = ("SELECT {}SUM(li.quantity * p.unit_price) FROM order_items li "
               "JOIN products p ON li.product_id = p.product_id{}")
    assert _check_retail(revenue.format("", "")) is None
    assert _check_retail(revenue.format("p.category, ", " GROUP BY p.category")) is None


@pytest.mark.parametrize("argument", [
    "li.quantity * (p.unit_price - 1)",
    "p.unit_price / (li.quantity + 1)",
    "ROUND(li.quantity * p.unit_price, 2)",
    "CAST(li.quantity AS DOUBLE) * p.unit_price",
    "COALESCE(li.quantity, 0) * p.unit_price",
    "CASE WHEN li.quantity > 10 THEN li.quantity ELSE 0 END * p.unit_price",
    "CASE WHEN li.quantity > 10 THEN li.quantity ELSE NULL END * p.unit_price",
])
def test_a_factor_that_does_not_repeat_reaches_every_term_it_multiplies(argument):
    """Every term here has `li` in it, so each is right at the line-item grain: a discount
    multiplied out, a denominator (which does not split), a function over a product, and a
    parameter, a zero or a NULL that is no summand of its own."""
    assert _check_retail(
        f"SELECT SUM({argument}) FROM order_items li "
        "JOIN products p ON li.product_id = p.product_id"
    ) is None


def test_a_deeply_nested_product_is_not_multiplied_out():
    """Sixteen binomials multiplied out are 65,536 terms; past a bound, a product falls back to
    one term per column -- which refuses what the rule did before terms."""
    argument = " * ".join(["(li.quantity + p.unit_price)"] * 16)
    assert len(value_terms(sqlglot.parse_one(argument, read="duckdb"))) < 1000
    verdict = _check_retail(
        f"SELECT SUM({argument}) FROM order_items li "
        "JOIN products p ON li.product_id = p.product_id"
    )
    assert verdict is not None and verdict.code == RefusalCode.FAN_OUT


def test_a_term_with_an_owner_it_cannot_resolve_does_not_fire_known_limit():
    """Accepted limit: a column the check cannot place on a base table -- here a CTE's -- might be
    the grain that makes the term right, and unknown never fires. So a real fan-out scaled by a
    CTE column is approved. Pinned so a change here is a decision, not a drift."""
    assert _check(
        "WITH fx AS (SELECT 2 AS rate) SELECT SUM(c.paid_amount_cents * fx.rate) "
        "FROM fact_claim c JOIN fact_premium p ON c.policy_id = p.policy_id CROSS JOIN fx"
    ) is None


def test_semi_anti_and_asof_joins_never_repeat_rows():
    """SEMI and ANTI keep or drop each left row once; ASOF matches at most one right row. Whatever
    the key, none of them repeats a left row."""
    for join in ("SEMI JOIN", "ANTI JOIN", "ASOF JOIN"):
        assert _check(
            f"SELECT SUM(c.paid_amount_cents) FROM fact_claim c {join} fact_premium p "
            "ON c.policy_id = p.policy_id"
        ) is None, join


def test_a_count_over_a_plain_one_to_many_is_approved():
    """It counts the finer table, which may be what was asked."""
    assert _check(
        "SELECT COUNT(*) FROM claim c JOIN claim_amount a ON a.claim_id = c.claim_id"
    ) is None


def test_a_conditional_sum_whose_condition_is_on_the_repeated_side_is_approved():
    """The shape that made the second prototype fire on 14.6% of BIRD's gold."""
    assert _check(
        "SELECT SUM(CASE WHEN p.region = 'east' THEN c.paid_amount_cents ELSE 0 END) "
        "FROM fact_claim c JOIN dim_policy p ON p.policy_id = c.policy_id"
    ) is None


def test_a_sqlite_iif_whose_condition_is_on_the_repeated_side_is_approved():
    """SQLite spells the conditional `IIF`, and it reaches the rule as the same IF node: its
    condition is never summed."""
    ast = sqlglot.parse_one(
        "SELECT SUM(IIF(p.region = 'east', c.paid_amount_cents, 0)) FROM fact_claim c "
        "JOIN dim_policy p ON p.policy_id = c.policy_id", read="sqlite",
    )
    assert check_fanout(ast, VISIBLE, KEYS) is None


def test_nullif_never_returns_its_second_argument():
    """`NULLIF(li.quantity, p.unit_price)` is `li.quantity` or NULL: the price is compared, and
    never summed."""
    assert _check_retail(
        "SELECT SUM(NULLIF(li.quantity, p.unit_price)) FROM order_items li "
        "JOIN products p ON li.product_id = p.product_id"
    ) is None


def test_a_deeply_nested_quotient_computes_each_denominator_once():
    """Recomputing the denominator for every numerator term cost width ** depth: this shape took
    seconds. Each denominator's alternatives are now computed once."""
    total = "(li.a0 + li.a1 + li.a2 + li.a3)"
    nested = total
    for _ in range(10):
        nested = f"{total} / ({nested})"
    assert _check_retail(
        f"SELECT SUM({nested}) FROM order_items li JOIN products p ON li.product_id = p.product_id"
    ) is None


def test_a_simple_case_operand_is_a_condition():
    """`CASE p.region WHEN ...` compares `p.region`; it never adds it up."""
    assert _check(
        "SELECT SUM(CASE p.region WHEN 'east' THEN c.paid_amount_cents ELSE 0 END) "
        "FROM fact_claim c JOIN dim_policy p ON p.policy_id = c.policy_id"
    ) is None


def test_a_sum_of_constants_over_a_one_to_many_is_a_count_and_is_approved():
    assert _check(
        "SELECT SUM(CASE WHEN a.amount_component_type = 'loss_payment' THEN 1 ELSE 0 END) "
        "FROM claim c JOIN claim_amount a ON a.claim_id = c.claim_id"
    ) is None


def test_min_max_and_distinct_aggregates_are_immune_to_repetition():
    for agg in ("MIN(c.paid_amount_cents)", "MAX(c.paid_amount_cents)",
                "COUNT(DISTINCT c.claim_id)", "SUM(DISTINCT c.paid_amount_cents)"):
        assert _check(
            f"SELECT {agg} FROM fact_claim c JOIN fact_premium p ON c.policy_id = p.policy_id"
        ) is None, agg


def test_a_join_whose_key_was_never_profiled_does_not_fire():
    """Unknown is not non-unique. A snapshot without profiles must leave every query alone."""
    assert _check(
        "SELECT SUM(fact_claim.paid_amount_cents) FROM fact_claim JOIN fact_premium "
        "ON fact_claim.policy_id = fact_premium.policy_id",
        keys={},
    ) is None


def test_a_composite_key_the_profile_cannot_settle_does_not_fire():
    """Each column repeats, but the pair may be unique -- per-column profiles cannot tell."""
    profile = {"a": {"k1": (100, 50, 0), "k2": (100, 20, 0), "v": (100, 90, 0)},
               "b": {"k1": (100, 50, 0), "k2": (100, 20, 0), "w": (100, 90, 0)}}
    visible = {t: set(c) for t, c in profile.items()}
    assert _check(
        "SELECT SUM(a.v) FROM a JOIN b ON a.k1 = b.k1 AND a.k2 = b.k2",
        keys=key_facts(_snapshot(profile)), visible=visible,
    ) is None


def test_an_equality_inside_a_subquery_is_not_a_join_of_the_outer_scope():
    assert _check(
        "SELECT SUM(c.paid_amount_cents) FROM fact_claim c JOIN dim_policy d "
        "ON c.policy_id = d.policy_id WHERE EXISTS (SELECT 1 FROM fact_premium p "
        "WHERE p.policy_id = c.policy_id)"
    ) is None


def test_an_aggregate_inside_a_scalar_subquery_belongs_to_the_subquery():
    """The outer SELECT aggregates nothing; the SUM is over `fact_claim` alone, in its own
    scope. Charged to the outer scope, where `fact_claim` repeats per premium row, it would
    refuse a per-claim share of the total."""
    assert _check(
        "SELECT c.claim_id, c.paid_amount_cents * 1.0 / (SELECT SUM(paid_amount_cents) "
        "FROM fact_claim) FROM fact_claim c JOIN dim_policy d ON d.policy_id = c.policy_id "
        "JOIN fact_premium p ON p.policy_id = c.policy_id"
    ) is None


def test_a_subquery_alias_that_shadows_an_outer_table_adds_no_join():
    """Inside the EXISTS, `b` is `x`, not the outer `b`. Reading `b.k = a.k` as a join of the outer
    scope would invent a repeating a -> b edge and refuse a query that multiplies nothing."""
    profile = {"a": {"id": (100, 100, 0), "k": (100, 10, 0), "v": (100, 90, 0)},
               "b": {"id": (100, 100, 0), "k": (100, 10, 0)},
               "c": {"id": (100, 100, 0)},
               "x": {"k": (100, 10, 0)}}
    visible = {t: set(c) for t, c in profile.items()}
    assert _check(
        "SELECT SUM(a.v) FROM a JOIN c ON a.id = c.id JOIN b ON b.id = c.id "
        "WHERE EXISTS (SELECT 1 FROM x b WHERE b.k = a.k)",
        keys=key_facts(_snapshot(profile)), visible=visible,
    ) is None


# -- the message ------------------------------------------------------------------------------------


def test_the_message_names_the_tables_the_key_and_the_restructure():
    verdict = _check(
        "SELECT SUM(fact_claim.paid_amount_cents) / SUM(fact_premium.earned_premium_cents) "
        "FROM fact_claim JOIN fact_premium ON fact_claim.policy_id = fact_premium.policy_id"
    )
    for needed in ("fact_claim", "fact_premium", "policy_id", "CTE"):
        assert needed in verdict.message, needed


_LOSS_RATIO = (
    "SELECT SUM(c.paid_amount_cents) / SUM(p.earned_premium_cents) "
    "FROM fact_claim c JOIN fact_premium p ON c.policy_id = p.policy_id"
)


def test_an_overall_total_is_told_to_total_each_table_and_cross_join():
    """The first message said "grouped by the key you join or group on". The local 14B did exactly
    that: one CTE per fact grouped by policy_id, inner-joined on policy_id -- which drops every
    policy with premium but no claim, and scored 0 of 8 repairs. An overall answer has no grain
    but the whole table, so the message has to say so."""
    message = _check(_LOSS_RATIO).message
    assert "no GROUP BY" in message
    assert "CROSS JOIN" in message
    assert "not by the join key (policy_id)" in message


_BY_REGION = (_LOSS_RATIO.replace("FROM", ", d.region FROM", 1)
              + " JOIN dim_policy d ON d.policy_id = c.policy_id GROUP BY ")


def test_a_grouped_answer_is_told_to_aggregate_by_its_own_group_columns():
    """And to combine the groups with a FULL OUTER JOIN: an inner join of per-region aggregates
    drops a region with premium but no claims -- the same loss, one grain up."""
    message = _check(_BY_REGION + "d.region").message
    assert "(d.region)" in message
    assert "FULL OUTER JOIN" in message
    assert "CROSS JOIN" not in message
    assert "not by the join key (policy_id)" in message


def test_grouped_results_are_joined_null_safely():
    """GROUP BY puts NULL keys in one group; `=` never matches NULL to NULL, so a FULL OUTER JOIN
    on plain equality returns a NULL region as two half-rows, each with half the ratio missing."""
    message = _check(_BY_REGION + "d.region").message
    assert "IS NOT DISTINCT FROM" in message
    assert "COALESCE" in message


@pytest.mark.parametrize("group_by", ["ALL", "ROLLUP (d.region)", "CUBE (d.region)",
                                      "GROUPING SETS ((d.region), ())"])
def test_every_grouping_form_gets_grouped_advice(group_by):
    """Reading only plain GROUP BY expressions sent these to the one-overall-total advice, and a
    repair that follows it returns one figure where the question asked for one per region --
    a wrong answer that no longer fans out and so passes this check."""
    message = _check(_BY_REGION + group_by).message
    assert "no GROUP BY" not in message and "CROSS JOIN" not in message
    assert "d.region" in message


@pytest.mark.parametrize("form", ["ROLLUP (d.region)", "CUBE (d.region)",
                                  "GROUPING SETS ((d.region), ())"])
def test_a_subtotal_grouping_is_kept_whole_and_matched_by_level(form):
    """Flattening ROLLUP to its columns told the model to group by d.region alone, and a repair
    that follows it drops the grand-total row -- a changed answer that no longer fans out. Keep the
    query's own grouping in each part, and match rows by level as well as by value: a subtotal row
    and a real NULL region are both NULL in d.region, and only GROUPING() tells them apart."""
    message = _check(_BY_REGION + form).message
    assert form.split(" (")[0] in message
    assert "GROUPING(d.region)" in message


def test_an_answer_grouped_by_the_join_key_is_not_told_to_avoid_it():
    """Per policy, the key IS the answer's grain; "not by the join key" would contradict the
    group it just named. What still holds is how to combine them."""
    message = _check("SELECT c.policy_id, SUM(c.paid_amount_cents) / SUM(p.earned_premium_cents) "
                     "FROM fact_claim c JOIN fact_premium p ON c.policy_id = p.policy_id "
                     "GROUP BY c.policy_id").message
    assert "not by the join key" not in message
    assert "FULL OUTER JOIN" in message


def test_a_positional_group_by_is_named_by_its_column():
    message = _check("SELECT d.region, SUM(c.paid_amount_cents) / SUM(p.earned_premium_cents) "
                     "FROM fact_claim c JOIN fact_premium p ON c.policy_id = p.policy_id "
                     "JOIN dim_policy d ON d.policy_id = c.policy_id GROUP BY 1").message
    assert "(d.region)" in message


def test_the_message_warns_what_an_inner_join_of_per_key_aggregates_loses():
    assert "appears in only one table" in _check(_LOSS_RATIO).message


def test_the_message_keeps_a_cohort_only_when_the_question_asks_for_one():
    """An inner join can mean "only products that had returns". Whole-table totals, CROSS JOINed,
    silently widen that cohort; the model is told to keep the restriction, with EXISTS, only
    when the question itself sets it -- the loss ratio's inner join was an accident, not a filter."""
    message = _check(_LOSS_RATIO).message
    assert "EXISTS" in message and "only if the question itself" in message


def test_a_window_aggregate_is_told_to_keep_its_partition():
    """SUM() OVER (PARTITION BY ...) got the one-overall-total advice, which discards the
    partition and the row-level output the query asked for."""
    message = _check("SELECT c.claim_id, SUM(c.paid_amount_cents) OVER (PARTITION BY c.policy_id) "
                     "FROM fact_claim c JOIN fact_premium p ON c.policy_id = p.policy_id").message
    assert "PARTITION BY" in message
    assert "no GROUP BY" not in message and "CROSS JOIN" not in message


def test_the_message_quotes_no_profile_number():
    """The profile is taken with no row filter, and this runs before the RLS rewrite -- the same
    position `check_values` is in (M5). The counts are never quoted. The refusal does disclose one
    bit: whether the key repeats table-wide, which for a row-filtered identity includes rows
    outside its slice. That is the posture `check_values` holds under M5, accepted because the
    key's name is already in the identity's own query."""
    verdict = _check(
        "SELECT SUM(fact_claim.paid_amount_cents) / SUM(fact_premium.earned_premium_cents) "
        "FROM fact_claim JOIN fact_premium ON fact_claim.policy_id = fact_premium.policy_id"
    )
    for number in ("30000", "23322", "125000", "50000"):
        assert number not in verdict.message, number


# -- a derived table that only projects a join ---------------------------------------------------

_JOINED_ROWS = ("SELECT c.paid_amount_cents AS paid, p.earned_premium_cents AS earned "
                "FROM fact_claim c JOIN fact_premium p ON c.policy_id = p.policy_id")


@pytest.mark.parametrize("sql", [
    f"SELECT SUM(t.paid) / SUM(t.earned) FROM ({_JOINED_ROWS}) t",
    f"WITH j AS ({_JOINED_ROWS}) SELECT SUM(paid) / SUM(earned) FROM j",
])
def test_a_fan_out_wrapped_in_a_projecting_subquery_is_still_refused(sql):
    """Derived sources are opaque, so wrapping the fan-out join in a subquery that only passes its
    rows through got an inflated sum approved -- a bypass, and the same opacity hid BIRD gold that
    computes the inflation that way. A derived table with no aggregate, DISTINCT, window or LIMIT
    is merged into the outer query (sqlglot's merge_subqueries) and the flat form is checked."""
    verdict = _check(sql)
    assert verdict is not None and verdict.code == RefusalCode.FAN_OUT


def test_a_distinct_subquery_is_not_merged():
    """DISTINCT restores the claim grain, so the sum over it is not inflated."""
    assert _check("SELECT SUM(t.paid) FROM (SELECT DISTINCT c.claim_id, c.paid_amount_cents AS paid "
                  "FROM fact_claim c JOIN fact_premium p ON c.policy_id = p.policy_id) t") is None


def test_a_projecting_subquery_over_a_harmless_join_is_approved():
    assert _check("SELECT t.region, SUM(t.paid) FROM (SELECT d.region, c.paid_amount_cents AS paid "
                  "FROM fact_claim c JOIN dim_policy d ON d.policy_id = c.policy_id) t "
                  "GROUP BY t.region") is None


def test_a_federated_projecting_subquery_is_merged_too():
    profile = {f"pg.{t}": cols for t, cols in _PROFILE.items()}
    visible = {t: set(cols) for t, cols in profile.items()}
    verdict = _check(
        "SELECT SUM(t.paid) FROM (SELECT c.paid_amount_cents AS paid FROM pg.fact_claim c "
        "JOIN pg.fact_premium p ON c.policy_id = p.policy_id) t",
        keys=key_facts(_snapshot(profile)), visible=visible,
    )
    assert verdict is not None and verdict.code == RefusalCode.FAN_OUT


def test_a_mixed_depth_catalog_still_merges():
    """A federated catalog can mix bare and qualified object ids; sqlglot's schema rejects mixed
    depths, and that turned the merge off for every query against the catalog."""
    visible = {**VISIBLE, "pg.other": {"x"}}
    verdict = _check(f"SELECT SUM(t.paid) / SUM(t.earned) FROM ({_JOINED_ROWS}) t", visible=visible)
    assert verdict is not None and verdict.code == RefusalCode.FAN_OUT


def test_a_cte_read_twice_is_not_merged_known_limit():
    """sqlglot merges a CTE only when it is read once, so a pass-through CTE read twice stays
    opaque and its inflated sum is approved. Narrowed, not closed; pinned so a change is a choice."""
    assert _check(f"WITH j AS ({_JOINED_ROWS}) SELECT SUM(paid) FROM j "
                  "UNION ALL SELECT SUM(paid) FROM j") is None


@pytest.mark.parametrize("form, arg", [("ROLLUP (d.region)", "rollup"), ("CUBE (d.region)", "cube"),
                                       ("GROUPING SETS ((d.region), ())", "grouping_sets")])
def test_subtotal_forms_are_found_where_newer_sqlglot_keeps_them(form, arg):
    """sqlglot 30.19 moved these nodes from their own Group args into `expressions`; the lock
    pinned 30.12 when this was written, so both shapes are built by hand and both readers checked on
    any version (M121)."""
    from mnemiq.sql.fanout_check import _grouping, _subtotal_forms

    select = sqlglot.parse_one(_BY_REGION + form, read="duckdb")
    group = select.args["group"]
    nodes = group.args.get(arg) or [n for n in group.expressions if not isinstance(n, exp.Column)]
    group.set(arg, None)
    group.set("expressions", list(nodes))
    assert [type(n) for n in _subtotal_forms(group)] == [type(n) for n in nodes]
    assert _grouping(select) == ["d.region"], "named by its column, not as the subtotal form itself"


# -- own grain: which tables a join repeats ------------------------------------------------------
#
# A measure defined on one table's own rows (a saved metric carried onto a join) is right only
# where the join leaves that table's rows each once. `check_fanout` excuses a count over a
# repeated table unless every table repeats, so this is read on the same facts and walk, and
# stricter. Many trx rows per customer; one customer row per customer, one region per region.
_SALES = {
    "trx": {"trx_id": (1000, 1000, 0), "customer_id": (1000, 200, 0), "amount": (1000, 900, 0),
            "region_id": (1000, 10, 0)},
    "customer": {"customer_id": (200, 200, 0), "status": (200, 3, 0), "region_id": (200, 10, 0),
                 "credit_limit": (200, 50, 0)},
    "region": {"region_id": (10, 10, 0), "name": (10, 10, 0)},
    "payment": {"payment_id": (500, 500, 0), "region_id": (500, 10, 0)},
}
_SALES_VISIBLE = {t: set(c) for t, c in _SALES.items()}
_SALES_KEYS = key_facts(_snapshot(_SALES))
_SALES_JOIN = "FROM trx t JOIN customer c ON c.customer_id = t.customer_id"
_CUSTOMER_REPEATED = ("each customer row is repeated once per matching trx row "
                      "(trx.customer_id is not unique)")


def _grain(sql: str, keys=_SALES_KEYS, visible=_SALES_VISIBLE):
    return tables_off_their_grain(sqlglot.parse_one(sql, read="postgres"), visible, keys, "postgres")


def _off(sql: str, keys=_SALES_KEYS, visible=_SALES_VISIBLE) -> dict[str, str]:
    return {table: off.reason for table, off in _grain(sql, keys, visible).items()}


def _kinds(sql: str, keys=_SALES_KEYS, visible=_SALES_VISIBLE) -> dict[str, bool]:
    return {table: off.repeats for table, off in _grain(sql, keys, visible).items()}


@pytest.mark.parametrize("aggregate", [
    "COUNT(c.customer_id)", "SUM(CASE WHEN c.status = 'A' THEN 1 ELSE 0 END)", "COUNT(*)",
])
def test_a_count_over_the_repeated_side_is_off_its_own_grain(aggregate):
    """The guard approves these, reading a count over a one-to-many as a count of the finer
    table; a measure defined on customer's own rows counts each customer once per trx row."""
    sql = f"SELECT {aggregate} {_SALES_JOIN}"
    assert _check(sql, keys=_SALES_KEYS, visible=_SALES_VISIBLE) is None
    assert _off(sql) == {"customer": _CUSTOMER_REPEATED}


def test_the_reason_is_the_guards_own_words():
    """Where the guard refuses (an AVG over the repeated side), it says why in the same words."""
    sql = f"SELECT AVG(c.credit_limit) {_SALES_JOIN}"
    verdict = _check(sql, keys=_SALES_KEYS, visible=_SALES_VISIBLE)
    assert verdict is not None and verdict.code == RefusalCode.FAN_OUT
    assert _CUSTOMER_REPEATED in verdict.message
    assert _off(sql) == {"customer": _CUSTOMER_REPEATED}


def test_the_side_the_join_does_not_repeat_is_on_its_own_grain():
    """Each trx row meets one customer: trx's rows are each read once, whatever is aggregated."""
    for aggregate in ("SUM(t.amount)", "COUNT(t.trx_id)", "COUNT(*)"):
        assert "trx" not in _off(f"SELECT {aggregate} {_SALES_JOIN}"), aggregate


def test_an_outer_join_repeats_its_preserved_side_as_an_inner_join_does():
    assert _off("SELECT 1 FROM customer c LEFT JOIN trx t ON t.customer_id = c.customer_id") \
        == {"customer": _CUSTOMER_REPEATED}


def test_a_table_repeated_two_hops_away_names_the_table_it_meets_first():
    off = _off(f"SELECT 1 {_SALES_JOIN} JOIN region r ON r.region_id = c.region_id")
    assert off == {"customer": _CUSTOMER_REPEATED,
                   "region": "each region row is repeated once per matching customer row "
                             "(customer.region_id is not unique)"}


def _cannot_tell(table: str, key: str) -> str:
    return f"mnemiq cannot tell whether this join repeats {table}'s rows: {key} has no uniqueness profile"


def test_a_key_with_no_uniqueness_profile_leaves_the_tables_it_joins_off_their_own_grain():
    """A table is at its own grain only where every key it meets on another table is known unique: with no profile,
    each side may meet many rows of the other."""
    assert _off(f"SELECT COUNT(c.customer_id) {_SALES_JOIN}", keys={}) == {
        "trx": _cannot_tell("trx", "customer.customer_id"),
        "customer": _cannot_tell("customer", "trx.customer_id")}


def test_a_key_known_unique_leaves_the_table_meeting_it_at_its_own_grain():
    """customer's key is known unique, so each trx row meets one customer; trx's key has no profile, so whether each
    customer row meets one trx row is not known."""
    assert _off(f"SELECT 1 {_SALES_JOIN}", keys={("customer", "customer_id"): True}) == {
        "customer": _cannot_tell("customer", "trx.customer_id")}


def test_a_key_with_no_uniqueness_profile_two_hops_away_leaves_the_table_off_its_own_grain():
    """trx meets one customer, but each customer may meet many region rows: region's key has no profile."""
    keys = {("customer", "customer_id"): True, ("trx", "customer_id"): False, ("customer", "region_id"): False}
    assert _off(f"SELECT 1 {_SALES_JOIN} JOIN region r ON r.region_id = c.region_id", keys=keys) == {
        "trx": _cannot_tell("trx", "region.region_id"),
        "customer": _CUSTOMER_REPEATED,
        "region": "each region row is repeated once per matching customer row (customer.region_id is not unique)"}


def test_a_key_a_range_narrows_leaves_the_table_meeting_it_off_its_own_grain():
    """dim_customer's key repeats, once per version, and the join narrows it by a range of its own columns: whether
    that leaves one version per order is not known."""
    off = _off("SELECT 1 FROM orders o JOIN dim_customer d ON d.customer_id = o.customer_id "
               "AND o.order_date BETWEEN d.valid_from AND d.valid_to",
               keys=key_facts(_snapshot(_SCD)), visible={t: set(c) for t, c in _SCD.items()})
    assert off == {
        "orders": "mnemiq cannot tell whether this join repeats orders's rows: dim_customer.customer_id is not unique, "
                  "and mnemiq cannot read whether the join's range on dim_customer leaves one row per key",
        "dim_customer": "each dim_customer row is repeated once per matching orders row "
                        "(orders.customer_id is not unique)"}


def test_a_key_a_profiled_partition_pins_is_known_unique():
    """Among dim_customer's current rows customer_id is unique, a fact the profile holds: each order meets one."""
    facts = KeyFacts(key_facts(_snapshot(_SCD)))
    facts.partitions = {("dim_customer", "is_current", "=1"): frozenset({"customer_id"})}
    off = _off("SELECT 1 FROM orders o JOIN dim_customer d ON d.customer_id = o.customer_id AND d.is_current = 1",
               keys=facts, visible={t: set(c) for t, c in _SCD.items()})
    assert off == {"dim_customer": "each dim_customer row is repeated once per matching orders row "
                                   "(orders.customer_id is not unique)"}


@pytest.mark.parametrize("join", [
    "FROM trx t JOIN customer c ON t.amount > c.credit_limit",
    "FROM trx t CROSS JOIN customer c",
    "FROM trx t, customer c",
])
def test_a_table_joined_by_no_key_is_off_its_own_grain(join):
    """With no key, nothing the profile holds says how often a row meets the other table."""
    assert _off(f"SELECT 1 {join}") == {
        "trx": "trx is joined by no key to every other table",
        "customer": "customer is joined by no key to every other table"}


def test_a_table_keyed_to_only_part_of_the_join_is_off_its_own_grain():
    """trx meets one customer per row, but region is joined to neither by a key."""
    assert _off(f"SELECT 1 {_SALES_JOIN} CROSS JOIN region r") == {
        "trx": "trx is joined by no key to every other table",
        "customer": _CUSTOMER_REPEATED,
        "region": "region is joined by no key to every other table"}


def test_one_table_is_at_its_own_grain():
    assert _off("SELECT COUNT(*) FROM customer") == {}


def test_a_pass_through_derived_table_is_read_flat():
    """As the guard reads it: a derived table that only passes the join's rows through is merged."""
    assert _off(f"SELECT COUNT(j.status) FROM (SELECT c.status {_SALES_JOIN}) AS j") \
        == {"customer": _CUSTOMER_REPEATED}


def _no_key(*tables: str) -> dict[str, str]:
    return {t: f"{t} is joined by no key to every other table" for t in tables}


@pytest.mark.parametrize("join, off", [
    # An equality under OR, NOT or IS NOT FALSE is no key for own grain.
    ("trx t JOIN customer c ON c.customer_id = t.customer_id OR c.region_id = t.region_id",
     _no_key("trx", "customer")),
    ("trx t JOIN customer c ON c.customer_id = t.customer_id OR TRUE", _no_key("trx", "customer")),
    ("trx t JOIN customer c ON NOT (c.customer_id = t.customer_id)", _no_key("trx", "customer")),
    ("trx t JOIN customer c ON (c.customer_id = t.customer_id) IS NOT FALSE", _no_key("trx", "customer")),
    ("trx t, customer c WHERE c.customer_id = t.customer_id OR t.amount > 0", _no_key("trx", "customer")),
    # The key beside an OR is still the key, and the equality inside the OR is not a second one.
    ("trx t JOIN customer c ON c.customer_id = t.customer_id AND (c.region_id = t.region_id OR t.amount > 0)",
     {"customer": _CUSTOMER_REPEATED}),
    ("trx t JOIN customer c ON (c.customer_id = t.customer_id) AND (c.status = 'A')",
     {"customer": _CUSTOMER_REPEATED}),
])
def test_own_grain_keys_a_join_only_on_an_equality_every_row_meets(join, off):
    """Own grain reads a key pair only from an equality that is a top-level conjunct of an ON or WHERE."""
    assert _off(f"SELECT 1 FROM {join}") == off


def _unread(*tables: str) -> dict[str, str]:
    return {t: f"mnemiq cannot read how this join meets {t}'s rows" for t in tables}


@pytest.mark.parametrize("sql, visible, off", [
    # A derived table that aggregates is not merged, so its rows are not read; the table it reads is named too.
    ("SELECT 1 FROM trx t JOIN (SELECT customer_id, COUNT(*) AS n FROM customer GROUP BY customer_id) d "
     "ON d.customer_id = t.customer_id", _SALES_VISIBLE, _unread("trx", "customer")),
    # A parenthesized join is one source the walk does not read; each table in it is named.
    ("SELECT 1 FROM trx t JOIN (customer c JOIN region r ON r.region_id = c.region_id) "
     "ON c.customer_id = t.customer_id", _SALES_VISIBLE, _unread("trx", "customer", "region")),
    # A table `visible` names twice, by case.
    (f"SELECT 1 {_SALES_JOIN}", {**_SALES_VISIBLE, "Customer": {"customer_id"}}, _unread("trx", "customer")),
    # Two quoted aliases that fold to one.
    ('SELECT 1 FROM trx "T" JOIN customer "t" ON "t".customer_id = "T".customer_id', _SALES_VISIBLE,
     _unread("trx", "customer")),
    # A table `visible` does not hold.
    ("SELECT 1 FROM trx t JOIN ledger l ON l.trx_id = t.trx_id", _SALES_VISIBLE, _unread("trx", "ledger")),
    # One table twice under one alias: two sources, one read.
    ("SELECT 1 FROM customer c JOIN customer c ON c.customer_id = c.customer_id", _SALES_VISIBLE,
     _unread("customer")),
    # Two aliases that fold to one beside a parenthesized join, so as many sources are read as the tree has.
    ('SELECT 1 FROM trx "T" JOIN customer "t" ON "t".customer_id = "T".customer_id '
     "JOIN (region r CROSS JOIN region r2) ON r.region_id = \"t\".region_id", _SALES_VISIBLE,
     _unread("trx", "customer", "region")),
])
def test_own_grain_fails_closed_on_a_source_it_cannot_read(sql, visible, off):
    """Own grain is the stricter reading: where the join's FROM tree holds a source the walk does not read, nothing
    says how often that source meets the others' rows, so every table is off its grain."""
    assert _off(sql, visible=visible) == off


def test_own_grain_reads_the_join_of_one_select():
    with pytest.raises(ValueError):
        _off("SELECT 1 FROM trx UNION SELECT 1 FROM customer")


@pytest.mark.parametrize("written, read", [("CUSTOMER", "customer"), ('"Customer"', "Customer")])
def test_a_table_own_grain_cannot_resolve_is_named_as_the_engine_reads_it(written, read):
    """`visible` holds `customer` and `Customer`, so neither spelling resolves to one table: the table is named as
    Postgres reads the name, folded unless quoted, as the planner names a joined table."""
    visible = {**_SALES_VISIBLE, "Customer": {"customer_id"}}
    assert _off(f"SELECT 1 FROM trx t JOIN {written} c ON c.customer_id = t.customer_id", visible=visible) \
        == _unread("trx", read)


def test_a_key_read_through_is_not_false_still_refuses_an_inflated_sum():
    """`ON (c.customer_id = t.customer_id) IS NOT FALSE` meets each customer row once per matching trx row: the sum
    over customer's rows is inflated, and refused."""
    verdict = _check("SELECT SUM(c.credit_limit) FROM trx t JOIN customer c "
                     "ON (c.customer_id = t.customer_id) IS NOT FALSE", keys=_SALES_KEYS, visible=_SALES_VISIBLE)
    assert verdict is not None and verdict.code == RefusalCode.FAN_OUT
    assert _CUSTOMER_REPEATED in verdict.message


@pytest.mark.parametrize("side", ["LEFT", "RIGHT", "FULL"])
def test_an_outer_joins_on_joins_only_the_table_it_brings_in(side):
    """A LEFT or FULL JOIN keeps every row of trx and customer's product, matched or not, so its ON cannot join trx to
    customer: it joins region to them, and trx and customer are joined by no key. Own grain reads every outer join's
    ON so."""
    assert _off(f"SELECT 1 FROM trx t JOIN customer c ON TRUE "
                f"{side} JOIN region r ON t.trx_id = c.customer_id AND c.customer_id = r.region_id") \
        == _no_key("trx", "customer", "region")


def test_an_outer_join_on_the_table_it_brings_in_keys_it_as_an_inner_join_does():
    """region, joined with LEFT JOIN on its own key: each customer row meets one region row, so trx stays at its own
    grain, as on the inner join."""
    assert _off(f"SELECT 1 {_SALES_JOIN} LEFT JOIN region r ON r.region_id = c.region_id") == {
        "customer": _CUSTOMER_REPEATED,
        "region": "each region row is repeated once per matching customer row (customer.region_id is not unique)"}


def test_a_repeat_the_join_makes_is_told_from_one_mnemiq_cannot_tell():
    """`repeats` where the join's own facts say its rows repeat: a key it meets is known not unique. Not where mnemiq
    cannot tell: a key with no profile, a key a range narrows, a source it cannot read, a table joined by no key to
    every other table (whose rows a range or an expression join may still meet once each)."""
    assert _kinds(f"SELECT 1 {_SALES_JOIN}") == {"customer": True}
    assert _kinds("SELECT 1 FROM trx t CROSS JOIN customer c") == {"trx": False, "customer": False}
    assert _kinds(f"SELECT 1 {_SALES_JOIN}", keys={}) == {"trx": False, "customer": False}
    assert _kinds("SELECT 1 FROM orders o JOIN dim_customer d ON d.customer_id = o.customer_id "
                  "AND o.order_date BETWEEN d.valid_from AND d.valid_to",
                  keys=key_facts(_snapshot(_SCD)), visible={t: set(c) for t, c in _SCD.items()}) \
        == {"orders": False, "dim_customer": True}
    assert _kinds("SELECT 1 FROM trx t JOIN ledger l ON l.trx_id = t.trx_id") == {"trx": False, "ledger": False}


def test_a_key_of_two_columns_whose_pair_is_not_known_unique_is_named_as_such():
    """Each column repeats, so the profile cannot say whether the two together are unique."""
    profile = {"a": {"k1": (100, 50, 0), "k2": (100, 20, 0), "v": (100, 90, 0)},
               "b": {"k1": (100, 50, 0), "k2": (100, 20, 0), "w": (100, 90, 0)}}
    off = _off("SELECT 1 FROM a JOIN b ON a.k1 = b.k1 AND a.k2 = b.k2", keys=key_facts(_snapshot(profile)),
               visible={t: set(c) for t, c in profile.items()})
    assert off == {"a": "mnemiq cannot tell whether this join repeats a's rows: b.k1, k2 is not known to be unique",
                   "b": "mnemiq cannot tell whether this join repeats b's rows: a.k1, k2 is not known to be unique"}


@pytest.mark.parametrize("side, off", [
    ("LEFT", _no_key("trx", "customer")),
    ("FULL", _no_key("trx", "customer")),
    # A RIGHT JOIN's ON does filter trx and customer's product: only the pairs region meets are kept.
    ("RIGHT", {}),
])
def test_a_table_a_left_or_full_join_brings_in_joins_no_two_tables_before_it(side, off):
    """region, brought in on trx's key and on customer's, bounds how many region rows each of them meets. A LEFT or
    FULL JOIN still keeps every row of trx and customer's product, matched or not, so region does not join trx to
    customer: a walk from either reaches region and stops there."""
    assert _off(f"SELECT 1 FROM trx t JOIN customer c ON TRUE {side} JOIN region r "
                "ON r.region_id = t.trx_id AND r.region_id = c.customer_id") == off


def test_a_table_a_left_join_brings_in_still_joins_the_tables_after_it():
    """customer, brought in with LEFT JOIN, is a dead end only toward trx; region, joined after it on its key, is
    reached through it, so trx is at its own grain."""
    assert _off("SELECT 1 FROM trx t LEFT JOIN customer c ON c.customer_id = t.customer_id "
                "LEFT JOIN region r ON r.region_id = c.region_id") == {
        "customer": _CUSTOMER_REPEATED,
        "region": "each region row is repeated once per matching customer row (customer.region_id is not unique)"}


def test_a_table_a_left_join_brings_in_is_walked_on_from_a_table_joined_after_it():
    """payment, joined with JOIN on region's key after the LEFT JOIN, keeps only the rows where region was met, and
    each region row is met by one trx and customer pair: a walk from payment goes on through region to both."""
    off = _off("SELECT 1 FROM trx t JOIN customer c ON TRUE LEFT JOIN region r "
               "ON r.region_id = t.trx_id AND r.region_id = c.customer_id JOIN payment p ON p.region_id = r.region_id")
    assert "payment" not in off, off


def test_a_table_a_walk_first_meets_as_a_dead_end_is_walked_on_when_met_from_a_table_after_it():
    """trx reaches region, which the LEFT JOIN brings in, only as a dead end; payment, joined after it on payment's
    unique key, meets region again and goes on through it to customer. Each trx row meets one region row, one payment
    row and one customer row: trx and customer are at their own grain."""
    off = _off("SELECT 1 FROM trx t JOIN customer c ON TRUE LEFT JOIN region r "
               "ON r.region_id = t.trx_id AND r.region_id = c.customer_id JOIN payment p ON p.payment_id = r.region_id")
    assert "trx" not in off and "customer" not in off, off


# -- a source profiled from its statistics: declared keys and estimates ----------------------------

def _estimated(rows, distinct, nulls=0, declared_unique=False):
    from mnemiq.contract.semantic import ColumnEstimate

    return {"estimate": ColumnEstimate(rows=rows, distinct=distinct, nulls=nulls, analyzed="2026-11-01",
                                       sampled=False, stale=False),
            "declared_unique": declared_unique}


def _facts(**columns):
    return key_facts(Snapshot(version="v", source_id="s", created_at="t", columns=[
        Column(id=f"t.{name}", object_id="t", name=name, **kw) for name, kw in columns.items()]))


def test_declared_unique_is_unique():
    assert _facts(id=_estimated(1000, 990, declared_unique=True)) == {("t", "id"): True}
    assert _facts(id={"declared_unique": True}) == {("t", "id"): True}, "a declaration needs no counts"


def test_an_estimate_far_below_the_rows_repeats():
    assert _facts(customer_id=_estimated(1000, 400)) == {("t", "customer_id"): False}
    assert _facts(customer_id=_estimated(1100, 500, nulls=100)) == {("t", "customer_id"): False}, "of non-null rows"


def test_an_estimate_near_the_rows_is_unknown():
    """An approximate distinct count can never prove a key, and 990 of 1,000 says nothing either way."""
    assert _facts(code=_estimated(1000, 990)) == {}
    assert _facts(code=_estimated(1000, 501)) == {}
    assert _facts(code=_estimated(1000, 500)) == {("t", "code"): False}


def test_an_estimate_without_its_counts_is_unknown():
    assert _facts(code=_estimated(None, 10)) == {}
    assert _facts(code=_estimated(0, 0)) == {}


def test_exact_counts_win_over_an_estimate():
    both = {**_estimated(1000, 400), "row_count": 1000, "distinct_count": 1000, "null_count": 0}
    assert _facts(id=both) == {("t", "id"): True}


def test_a_join_through_a_repeating_estimated_key_is_refused():
    """The loss-ratio shape again, both facts estimated. By the dictionary's counts policy_id repeats in fact_premium
    (50,000 of 125,000) and is unknown in fact_claim (23,322 of 30,000, more than half): one repeating side is enough."""
    snap = Snapshot(version="v", source_id="s", created_at="t", columns=[
        Column(id="fact_claim.policy_id", object_id="fact_claim", name="policy_id", **_estimated(30000, 23322)),
        Column(id="fact_claim.paid_amount_cents", object_id="fact_claim", name="paid_amount_cents",
               **_estimated(30000, 29000)),
        Column(id="fact_premium.policy_id", object_id="fact_premium", name="policy_id", **_estimated(125000, 50000)),
        Column(id="fact_premium.earned_premium_cents", object_id="fact_premium", name="earned_premium_cents",
               **_estimated(125000, 90000)),
    ])
    sql = ("SELECT SUM(fact_claim.paid_amount_cents) / SUM(fact_premium.earned_premium_cents) "
           "FROM fact_claim JOIN fact_premium ON fact_claim.policy_id = fact_premium.policy_id")
    visible = {"fact_claim": {"policy_id", "paid_amount_cents"},
               "fact_premium": {"policy_id", "earned_premium_cents"}}
    verdict = _check(sql, keys=key_facts(snap), visible=visible)
    assert verdict is not None and verdict.code == RefusalCode.FAN_OUT


def test_a_join_to_a_declared_key_is_answered():
    snap = Snapshot(version="v", source_id="s", created_at="t", columns=[
        Column(id="fact_claim.policy_id", object_id="fact_claim", name="policy_id", **_estimated(30000, 23322)),
        Column(id="fact_claim.paid_amount_cents", object_id="fact_claim", name="paid_amount_cents",
               **_estimated(30000, 29000)),
        Column(id="dim_policy.policy_id", object_id="dim_policy", name="policy_id",
               **_estimated(50000, 49100, declared_unique=True)),
        Column(id="dim_policy.region", object_id="dim_policy", name="region", **_estimated(50000, 4)),
    ])
    sql = ("SELECT dim_policy.region, SUM(fact_claim.paid_amount_cents) FROM fact_claim "
           "JOIN dim_policy ON fact_claim.policy_id = dim_policy.policy_id GROUP BY dim_policy.region")
    visible = {"fact_claim": {"policy_id", "paid_amount_cents"}, "dim_policy": {"policy_id", "region"}}
    assert _check(sql, keys=key_facts(snap), visible=visible) is None


# --- exact counts beside the flags: what a derived table's grain is read from ---------------------------------------


def test_key_facts_carry_exact_counts_beside_the_flags():
    counts = key_facts(_snapshot()).counts
    assert counts[("fact_premium", "policy_id")] == (50000, 0)
    assert counts[("fact_premium", "earned_premium_cents")] == (90000, 0)


def test_estimated_columns_carry_no_counts():
    from mnemiq.contract import ColumnEstimate

    snap = Snapshot(version="v1", source_id="acme", created_at="t", columns=[
        Column(id="t.k", object_id="t", name="k",
               estimate=ColumnEstimate(rows=1000, distinct=10, nulls=0, analyzed="2026-11-01")),
    ])
    facts = key_facts(snap)
    assert ("t", "k") not in facts.counts and facts[("t", "k")] is False  # the estimate still says it repeats


def test_a_plain_dict_of_facts_has_no_counts():
    assert getattr({}, "counts", {}) == {} and KeyFacts().counts == {}


# --- a derived table's own grain (M539) -----------------------------------------------------------------------------


def _sel(sql: str) -> exp.Select:
    return sqlglot.parse_one(sql, read="duckdb")


def _facts_of(profile: dict) -> KeyFacts:
    return key_facts(_snapshot(profile))


def _derived(sql: str, visible=VISIBLE, facts=KEYS, read: str = "duckdb"):
    # Read as the walk reads it: the SELECT's own scope, whose sources say which names are tables.
    from sqlglot.optimizer.scope import build_scope

    from mnemiq.sql.fanout_check import _derived_grain

    return _derived_grain(build_scope(sqlglot.parse_one(sql, read=read)), visible, facts)


WIDER_INNER = ("SELECT policy_id, earned_premium_cents FROM fact_premium "
               "GROUP BY policy_id, earned_premium_cents")


def test_a_derived_table_is_unique_on_its_whole_grouping_key():
    g = _derived("SELECT policy_id, SUM(earned_premium_cents) AS e FROM fact_premium GROUP BY policy_id")
    assert g.unique_on(("policy_id",)) is True
    assert _derived(WIDER_INNER).unique_on(("policy_id", "earned_premium_cents")) is True


def test_a_derived_table_over_a_table_unique_on_the_key_is_unique():
    g = _derived("SELECT policy_id, region FROM dim_policy GROUP BY policy_id, region")
    assert g.unique_on(("policy_id",)) is True  # grouping only merges rows: a key held once stays once


def test_more_values_than_keys_prove_the_key_repeats():
    # 90,000 premium amounts over 50,000 policies, no key null: some policy has two amounts, so two rows
    assert _derived(WIDER_INNER).unique_on(("policy_id",)) is False


@pytest.mark.parametrize("sql", [
    "SELECT policy_id, earned_premium_cents FROM fact_premium WHERE earned_premium_cents > 0 "
    "GROUP BY policy_id, earned_premium_cents",
    "SELECT policy_id, earned_premium_cents FROM fact_premium GROUP BY ROLLUP (policy_id, earned_premium_cents)",
    "SELECT p.policy_id, p.earned_premium_cents FROM fact_premium p JOIN dim_policy d ON p.policy_id = d.policy_id "
    "GROUP BY p.policy_id, p.earned_premium_cents",
    "SELECT policy_id, earned_premium_cents FROM fact_premium GROUP BY policy_id, earned_premium_cents LIMIT 10",
    "SELECT policy_id, earned_premium_cents FROM fact_premium GROUP BY policy_id, earned_premium_cents "
    "HAVING COUNT(*) > 1",
    "SELECT policy_id, x FROM not_a_known_table GROUP BY policy_id, x",
    "SELECT policy_id, e FROM (SELECT policy_id, earned_premium_cents AS e FROM fact_premium) s GROUP BY policy_id, e",
])
def test_unprovable_part_key_grains_are_unknown(sql):
    assert _derived(sql).unique_on(("policy_id",)) is None


def test_a_join_key_with_nulls_proves_no_repeat():
    facts = _facts_of({"t": {"k": (1000, 100, 5), "x": (1000, 900, 0)}})
    assert facts.counts[("t", "k")] == (100, 5)
    g = _derived("SELECT k, x FROM t GROUP BY k, x", visible={"t": {"k", "x"}}, facts=facts)
    assert g.unique_on(("k",)) is None  # every non-null x may sit with the NULL k: no pigeonhole


def test_as_many_values_as_keys_prove_no_repeat():
    # 100 x values over 100 k values: each k may carry exactly one x, so the groups need not outnumber the keys
    facts = _facts_of({"t": {"k": (1000, 100, 0), "x": (1000, 100, 0)}})
    g = _derived("SELECT k, x FROM t GROUP BY k, x", visible={"t": {"k", "x"}}, facts=facts)
    assert g.unique_on(("k",)) is None


def test_estimate_only_counts_prove_no_repeat():
    from mnemiq.contract import ColumnEstimate

    snap = Snapshot(version="v1", source_id="acme", created_at="t", columns=[
        Column(id=f"t.{c}", object_id="t", name=c,
               estimate=ColumnEstimate(rows=1000, distinct=d, nulls=0, analyzed="2026-11-01"))
        for c, d in (("k", 10), ("x", 900))
    ])
    g = _derived("SELECT k, x FROM t GROUP BY k, x", visible={"t": {"k", "x"}}, facts=key_facts(snap))
    assert g.unique_on(("k",)) is None


def test_select_distinct_reads_as_group_by():
    g = _derived("SELECT DISTINCT policy_id, earned_premium_cents FROM fact_premium")
    assert g.unique_on(("policy_id",)) is False
    assert g.unique_on(("policy_id", "earned_premium_cents")) is True
    assert _derived("SELECT DISTINCT policy_id FROM fact_premium").unique_on(("policy_id",)) is True


def test_distinct_on_proves_no_repeat():
    # one row per policy_id, whatever the amounts: the pigeonhole over the amounts must not read it as repeating
    g = _derived("SELECT DISTINCT ON (policy_id) policy_id, earned_premium_cents FROM fact_premium")
    assert g.unique_on(("policy_id",)) is None


def test_an_aliased_grouping_column_reads_through_its_alias():
    g = _derived("SELECT policy_id AS pid, earned_premium_cents AS amt FROM fact_premium "
               "GROUP BY policy_id, earned_premium_cents")
    assert g.unique_on(("pid",)) is False and g.unique_on(("pid", "amt")) is True
    assert g.unique_on(("policy_id",)) is None  # not a name the derived table has


@pytest.mark.parametrize("group", ["1, 2", "ALL"])
def test_positional_and_all_grouping_read_as_named(group):
    g = _derived(f"SELECT policy_id, earned_premium_cents FROM fact_premium GROUP BY {group}")
    assert g.unique_on(("policy_id",)) is False
    assert g.unique_on(("policy_id", "earned_premium_cents")) is True


def test_a_grouped_expression_is_unique_on_its_own_name():
    g = _derived("SELECT lower(region) AS r, COUNT(*) AS n FROM dim_policy GROUP BY lower(region)")
    assert g.unique_on(("r",)) is True


def test_spelling_as_stored():
    # An Oracle-style source stores names upper case; the SQL writes them lower.
    facts = _facts_of({"PREMIUM": {"POLICY_ID": (100, 40, 0), "AMOUNT": (100, 90, 0)}})
    g = _derived("SELECT policy_id, amount FROM premium GROUP BY policy_id, amount",
               visible={"PREMIUM": {"POLICY_ID", "AMOUNT"}}, facts=facts)
    assert g.unique_on(("policy_id",)) is False


def test_plain_dict_facts_never_prove_a_repeat():
    assert _derived(WIDER_INNER, facts=dict(KEYS)).unique_on(("policy_id",)) is None
    g = _derived("SELECT policy_id, region FROM dim_policy GROUP BY policy_id, region", facts=dict(KEYS))
    assert g.unique_on(("policy_id",)) is True  # the unique flag a plain dict holds still counts


def test_a_select_that_neither_groups_nor_dedups_is_not_a_derived_grain():
    assert _derived("SELECT policy_id FROM fact_premium") is None
    assert _derived("SELECT SUM(earned_premium_cents) FROM fact_premium") is None


T_PROFILE = {"t": {"k": (1000, 100, 0), "x": (1000, 900, 0), "u": (1000, 1000, 0)}}
T_VISIBLE = {"t": {"k", "x", "u"}}


def _t(sql: str, read: str = "duckdb"):
    return _derived(sql, visible=T_VISIBLE, facts=_facts_of(T_PROFILE), read=read)


def test_distinct_over_a_group_by_is_unique_on_its_outputs_and_proves_no_repeat():
    assert _t("SELECT DISTINCT k FROM t GROUP BY k, x").unique_on(("k",)) is True
    assert _t("SELECT DISTINCT ON (k) k, x FROM t GROUP BY k, x").unique_on(("k",)) is None


@pytest.mark.parametrize("sql", [
    "SELECT k, x FROM t TABLESAMPLE reservoir(5 ROWS) GROUP BY k, x",
    "SELECT DISTINCT k, x FROM t USING SAMPLE 10",
])
def test_a_sample_proves_no_repeat(sql):
    g = _t(sql)
    assert g is None or g.unique_on(("k",)) is None


def test_a_projection_that_multiplies_rows_proves_no_uniqueness():
    assert _t("SELECT k, unnest([1, 2]) AS z FROM t GROUP BY k").unique_on(("k",)) is None
    g = _t("SELECT DISTINCT u, unnest([1, 2]) AS z FROM t")
    assert g.unique_on(("u",)) is None and g.unique_on(("u", "z")) is True


def test_a_lateral_view_is_not_read_as_a_grain():
    g = _t("SELECT u, z FROM t LATERAL VIEW explode(array(1, 2)) e AS z GROUP BY u, z", read="spark")
    assert g is None or g.unique_on(("u",)) is None


def test_rollup_keeps_no_base_key_unique():
    # ROLLUP adds a subtotal row per policy: policy_id repeats though dim_policy holds it once
    g = _derived("SELECT policy_id, region FROM dim_policy GROUP BY ROLLUP (policy_id, region)")
    assert g.unique_on(("policy_id",)) is None


def test_a_cte_named_like_a_table_is_not_that_table():
    g = _derived("WITH fact_premium AS (SELECT policy_id, MIN(earned_premium_cents) AS earned_premium_cents "
                 "FROM premium_raw GROUP BY policy_id) "
                 "SELECT policy_id, earned_premium_cents FROM fact_premium GROUP BY policy_id, earned_premium_cents")
    assert g.unique_on(("policy_id",)) is None  # the CTE is one row per policy, whatever fact_premium's profile says


def test_grouping_expressions_differing_only_in_a_literals_case_stay_apart():
    g = _derived("SELECT region = 'A' AS p, COUNT(*) AS n FROM dim_policy GROUP BY region = 'A', region = 'a'")
    assert g.unique_on(("p",)) is not True


def test_a_qualified_star_is_not_read_as_a_grain():
    assert _derived("SELECT DISTINCT dim_policy.* FROM dim_policy") is None


def test_a_table_alias_that_renames_columns_is_not_a_plain_table():
    # t AS a(u, x, k): the k this SELECT reads is t's third column, u; its counts are not k's
    assert _t("SELECT k, x FROM t AS a(u, x, k) GROUP BY k, x").unique_on(("k",)) is None
    assert _t("SELECT u, x FROM t AS a(u, x, k) GROUP BY u, x").unique_on(("u",)) is None


@pytest.mark.parametrize("group", ["ALL", "1, 2"])
def test_a_grouping_that_would_take_in_a_row_multiplying_output_proves_nothing(group):
    assert _t(f"SELECT u, unnest([1, 2]) AS z FROM t GROUP BY {group}").unique_on(("u",)) is None
    # [1, 1] gives each u the row (u, 1) twice: not unique even on both outputs
    assert _t(f"SELECT u, unnest([1, 1]) AS z FROM t GROUP BY {group}").unique_on(("u", "z")) is None


def test_two_outputs_of_one_name_are_not_read_as_a_grain():
    assert _t("SELECT k, x AS k FROM t GROUP BY k, x") is None


# --- the walk joins a derived table by its own grain (M539) ---------------------------------------------------------

WIDER = ("SELECT SUM(c.paid_amount_cents) FROM fact_claim c JOIN (SELECT policy_id, earned_premium_cents "
         "FROM fact_premium GROUP BY policy_id, earned_premium_cents) p ON c.policy_id = p.policy_id")
BY_KEY = ("SELECT SUM(c.paid_amount_cents) FROM fact_claim c JOIN (SELECT policy_id, SUM(earned_premium_cents) AS e "
          "FROM fact_premium GROUP BY policy_id) p ON c.policy_id = p.policy_id")
WIDER_CTE = ("WITH p AS (SELECT policy_id, earned_premium_cents FROM fact_premium "
             "GROUP BY policy_id, earned_premium_cents) ")


def test_a_join_to_a_derived_table_grouped_wider_than_its_key_is_refused():
    refusal = _check(WIDER)
    assert refusal is not None and refusal.code is RefusalCode.FAN_OUT
    assert "matching p row (p.policy_id is not unique)" in refusal.message  # named by the model's own alias


def test_the_same_through_a_cte_is_refused():
    refusal = _check(WIDER_CTE + "SELECT SUM(c.paid_amount_cents) FROM fact_claim c JOIN p ON c.policy_id = p.policy_id")
    assert refusal is not None and refusal.code is RefusalCode.FAN_OUT


def test_a_cte_read_under_another_alias_is_its_own_derived_source():
    refusal = _check(WIDER_CTE + "SELECT SUM(c.paid_amount_cents) FROM fact_claim c JOIN p AS q ON c.policy_id = q.policy_id")
    assert refusal is not None and "matching q row" in refusal.message


def test_the_pre_aggregated_rewrite_still_passes():
    from sqlglot.optimizer.scope import traverse_scope

    from mnemiq.sql.fanout_check import _scope_sources, _walk

    assert _check(BY_KEY) is None
    # and is known one row per key, not merely unread: nothing is unsure about the join
    root = traverse_scope(sqlglot.parse_one(BY_KEY, read="duckdb"))[-1]
    sources, visible, derived = _scope_sources(root, VISIBLE, KEYS)
    assert _walk(root.expression, sources, visible, KEYS, derived=derived).unsure == {}


def test_a_key_and_what_follows_from_it_still_passes():
    assert _check("SELECT SUM(c.paid_amount_cents) FROM fact_claim c JOIN (SELECT policy_id, region FROM dim_policy "
                  "GROUP BY policy_id, region) d ON c.policy_id = d.policy_id") is None


def test_two_pre_aggregated_ctes_joined_on_their_key_still_pass():
    assert _check("WITH a AS (SELECT policy_id, SUM(paid_amount_cents) AS s FROM fact_claim GROUP BY policy_id), "
                  "b AS (SELECT policy_id, SUM(earned_premium_cents) AS e FROM fact_premium GROUP BY policy_id) "
                  "SELECT SUM(a.s), SUM(b.e) FROM a JOIN b ON a.policy_id = b.policy_id") is None


def test_a_sum_over_a_pre_aggregated_column_a_repeating_join_multiplies_is_refused():
    # each policy's premium total is repeated once per claim on the policy
    refusal = _check("SELECT SUM(p.e) FROM (SELECT policy_id, SUM(earned_premium_cents) AS e FROM fact_premium "
                     "GROUP BY policy_id) p JOIN fact_claim c ON p.policy_id = c.policy_id")
    assert refusal is not None and refusal.code is RefusalCode.FAN_OUT


def test_a_filtered_wider_derived_table_is_unsure_not_refused():
    from sqlglot.optimizer.scope import traverse_scope

    from mnemiq.sql.fanout_check import _scope_sources, _walk

    sql = WIDER.replace("FROM fact_premium GROUP BY", "FROM fact_premium WHERE earned_premium_cents > 0 GROUP BY")
    assert _check(sql) is None
    root = traverse_scope(sqlglot.parse_one(sql, read="duckdb"))[-1]
    sources, visible, derived = _scope_sources(root, VISIBLE, KEYS)
    walk = _walk(root.expression, sources, visible, KEYS, derived=derived)
    assert "c" in walk.unsure and walk.unsure["c"][0] == "p"


def test_the_superset_planners_reading_is_unchanged_by_derived_tables():
    off = tables_off_their_grain(sqlglot.parse_one(WIDER, read="duckdb"), VISIBLE, KEYS)
    assert off == {
        "fact_claim": OffGrain(reason="mnemiq cannot read how this join meets fact_claim's rows", repeats=False),
        "fact_premium": OffGrain(reason="mnemiq cannot read how this join meets fact_premium's rows", repeats=False),
    }


# Each join form the walk reads for a base table, with the derived table on its right side.
PER_POLICY = "(SELECT policy_id, SUM(earned_premium_cents) AS e FROM fact_premium GROUP BY policy_id) p"
CLAIM_POLICY = ("SELECT SUM(c.paid_amount_cents * d.policy_id) FROM fact_claim c "
                "JOIN dim_policy d ON c.policy_id = d.policy_id ")


def test_a_wider_derived_table_joined_using_the_key_is_refused():
    refusal = _check("SELECT SUM(c.paid_amount_cents) FROM fact_claim c JOIN (SELECT policy_id, earned_premium_cents "
                     "FROM fact_premium GROUP BY policy_id, earned_premium_cents) p USING (policy_id)")
    assert refusal is not None and refusal.code is RefusalCode.FAN_OUT


def test_a_semi_join_to_a_wider_derived_table_keeps_each_row_once():
    # SEMI keeps each claim once, however many p rows match: p is no table of the join
    assert _check("SELECT SUM(c.paid_amount_cents) FROM fact_claim c SEMI JOIN (SELECT policy_id, earned_premium_cents "
                  "FROM fact_premium GROUP BY policy_id, earned_premium_cents) p ON c.policy_id = p.policy_id") is None


def test_a_derived_table_joined_using_a_key_is_an_edge():
    assert _check(CLAIM_POLICY + f"JOIN {PER_POLICY} USING (policy_id)") is None


@pytest.mark.parametrize("kind", ["SEMI", "ANTI"])
def test_a_derived_table_on_a_semi_or_anti_join_is_no_table_of_the_join(kind):
    assert _check(CLAIM_POLICY + f"{kind} JOIN {PER_POLICY} USING (policy_id)") is None
    counted = _check("SELECT COUNT(*) FROM fact_claim c JOIN fact_premium f ON c.policy_id = f.policy_id "
                     f"{kind} JOIN {PER_POLICY} USING (policy_id)")
    assert counted is not None and counted.code is RefusalCode.FAN_OUT  # the counted chasm, still refused


def test_a_derived_table_joined_by_no_key_leaves_the_chasm_rule_standing():
    counted = _check("SELECT COUNT(*) FROM fact_claim c JOIN fact_premium f ON c.policy_id = f.policy_id "
                     f"CROSS JOIN {PER_POLICY}")
    assert counted is not None and counted.code is RefusalCode.FAN_OUT


def test_an_asof_derived_right_side_meets_each_left_row_at_most_once():
    assert _check("SELECT SUM(c.paid_amount_cents) FROM fact_claim c ASOF JOIN (SELECT policy_id, earned_premium_cents "
                  "FROM fact_premium GROUP BY policy_id, earned_premium_cents) p "
                  "ON c.policy_id = p.policy_id AND c.paid_amount_cents >= p.earned_premium_cents") is None


def test_a_derived_table_joined_by_an_expression_is_left_unread():
    assert _check(CLAIM_POLICY + f"JOIN {PER_POLICY} ON CAST(c.policy_id AS TEXT) = p.policy_id") is None


PER_POLICY_Q = PER_POLICY.replace(") p", ") q")


@pytest.mark.parametrize("p_join", [f"CROSS JOIN {PER_POLICY}", f"JOIN {PER_POLICY} ON CAST(c.policy_id AS TEXT) = p.policy_id"])
def test_derived_tables_keyed_only_to_each_other_are_left_unread(p_join):
    counted = _check("SELECT COUNT(*) FROM fact_claim c JOIN fact_premium f ON c.policy_id = f.policy_id "
                     f"{p_join} JOIN {PER_POLICY_Q} ON p.policy_id = q.policy_id")
    assert counted is not None and counted.code is RefusalCode.FAN_OUT  # the counted chasm, still refused
    assert _check(CLAIM_POLICY + f"{p_join} JOIN {PER_POLICY_Q} ON p.policy_id = q.policy_id") is None


def test_a_bare_key_a_later_derived_table_also_outputs_keeps_its_edge():
    # The ON binds before the derived table joins: its order_key cannot make the bare name ambiguous.
    profile = {"orders": {"order_key": (100, 100, 0), "amt": (100, 90, 0)},
               "items": {"item_id": (300, 300, 0), "ord_ref": (300, 100, 0)}}
    refusal = _check("SELECT SUM(amt) FROM orders JOIN items ON order_key = ord_ref "
                     "JOIN (SELECT order_key, COUNT(*) AS n FROM orders GROUP BY order_key) a USING (order_key)",
                     keys=_facts_of(profile), visible={t: set(c) for t, c in profile.items()})
    assert refusal is not None and refusal.code is RefusalCode.FAN_OUT  # each order repeats per item


WIDER_P = ("(SELECT policy_id, earned_premium_cents FROM fact_premium GROUP BY policy_id, earned_premium_cents)")


def test_a_cte_a_scope_can_see_but_does_not_select_is_no_source_of_it():
    # The correlation names the outer dim_policy p; the CTE p is never read.
    assert _check(f"WITH p AS {WIDER_P} SELECT p.region, (SELECT SUM(x.paid_amount_cents) FROM fact_claim x "
                  "WHERE x.policy_id = p.policy_id) AS paid FROM dim_policy p") is None
    assert _check(f"WITH p AS {WIDER_P} SELECT t.s FROM p, (SELECT SUM(c.paid_amount_cents) AS s FROM fact_claim c "
                  "WHERE c.policy_id = p.policy_id) t") is None


def test_a_quoted_cte_never_takes_the_place_of_a_table_alias_it_folds_onto():
    per_policy = "(SELECT policy_id, SUM(earned_premium_cents) AS e FROM fact_premium GROUP BY policy_id)"
    refusal = _check(f'WITH "P" AS {per_policy} SELECT SUM(c.paid_amount_cents) FROM fact_claim c '
                     "JOIN fact_premium p ON c.policy_id = p.policy_id")
    assert refusal is not None and refusal.code is RefusalCode.FAN_OUT  # the base fact_premium p still repeats
    assert _check(f'WITH "P" AS {WIDER_P} SELECT SUM(c.paid_amount_cents) FROM fact_claim c '
                  "JOIN dim_policy p ON c.policy_id = p.policy_id") is None
    # Both read in one FROM: the table keeps its place, and its repeating key is still found.
    both = _check(f'WITH "P" AS {per_policy} SELECT SUM(c.paid_amount_cents) FROM fact_claim c '
                  'JOIN fact_premium p ON c.policy_id = p.policy_id JOIN "P" ON c.policy_id = "P".policy_id')
    assert both is not None and both.code is RefusalCode.FAN_OUT


def test_per_policy_ctes_joined_through_a_base_table_are_read_by_their_grain():
    a = "a AS (SELECT policy_id, SUM(paid_amount_cents) AS s FROM fact_claim GROUP BY policy_id)"
    query = ("WITH {a}, b AS {b} SELECT d.region, SUM(a.s) FROM dim_policy d "
             "JOIN a ON d.policy_id = a.policy_id JOIN b ON d.policy_id = b.policy_id GROUP BY d.region")
    per_policy = "(SELECT policy_id, SUM(earned_premium_cents) AS e FROM fact_premium GROUP BY policy_id)"
    assert _check(query.format(a=a, b=per_policy)) is None  # both one row per policy
    refusal = _check(query.format(a=a, b=WIDER_P))  # b repeats per policy: each a row meets several
    assert refusal is not None and refusal.code is RefusalCode.FAN_OUT


SALES_PROFILE = {"stores": {"store_id": (50, 50, 0), "target": (50, 48, 0)},
                 "sales": {"store_id": (36500, 50, 0), "day": (36500, 730, 0), "amt": (36500, 9000, 0)},
                 "holidays": {"day": (12, 12, 0), "name": (12, 12, 0)}}
SALES_VISIBLE = {t: set(c) for t, c in SALES_PROFILE.items()}
PER_STORE_DAY = "(SELECT store_id, day, SUM(amt) AS a FROM sales GROUP BY store_id, day)"


def _sales(sql: str):
    return _check(sql, keys=_facts_of(SALES_PROFILE), visible=SALES_VISIBLE)


@pytest.mark.parametrize("sql", [
    f"SELECT SUM(s.target), SUM(d.a) FROM stores s JOIN {PER_STORE_DAY} d ON s.store_id = d.store_id "
    "AND d.day = '2024-01-01'",
    f"SELECT SUM(s.target), SUM(d.a) FROM stores s JOIN {PER_STORE_DAY} d ON s.store_id = d.store_id "
    "WHERE d.day = '2024-01-01'",
    f"WITH d AS {PER_STORE_DAY} SELECT SUM(s.target), SUM(d.a) FROM stores s LEFT JOIN d "
    "ON s.store_id = d.store_id AND d.day = '2024-01-01'",
    f"WITH d AS {PER_STORE_DAY} SELECT SUM(s.target), SUM(x.a - y.a) FROM stores s "
    "JOIN d x ON s.store_id = x.store_id AND x.day = '2024-01-01' "
    "JOIN d y ON s.store_id = y.store_id AND y.day = '2023-01-01'",
])
def test_a_grouping_column_pinned_to_a_constant_completes_the_derived_key(sql):
    assert _sales(sql) is None  # one row per store: the key and the pinned day cover the whole grouping


def test_a_read_of_another_column_anywhere_leaves_the_repeat_unproved_even_where_it_restricts_nothing():
    # The day = constant sits in the ON that brings in t, so d in fact still multiplies s. The proof reads only the
    # plainest shape, and any read of d's other columns may pin them: unknown, not refused, as on main. The cost of
    # never refusing a right query is missing this one.
    assert _sales(f"SELECT SUM(s.target) FROM stores s JOIN {PER_STORE_DAY} d ON s.store_id = d.store_id "
                  "LEFT JOIN stores t ON t.store_id = s.store_id AND d.day = '2024-01-01'") is None


def test_a_restricted_grouping_column_leaves_the_grain_unknown_whatever_restricts_it():
    # Anything that restricts the derived table's other grouping column in its own join or the WHERE may pin it, so
    # the pigeonhole proves nothing there: unknown, never refused (a value that changes per row included).
    for restriction in ("AND d.day = random()", "AND d.day = CURRENT_DATE", "AND d.day = CURRENT_DATE - 1",
                        "AND d.day IN ('2024-01-01')", "AND d.day = -1", "AND d.day = (SELECT MAX(day) FROM sales)"):
        assert _sales(f"SELECT SUM(s.target) FROM stores s JOIN {PER_STORE_DAY} d ON s.store_id = d.store_id "
                      f"{restriction}") is None, restriction
    assert _sales(f"SELECT SUM(s.target) FROM stores s JOIN {PER_STORE_DAY} d ON s.store_id = d.store_id "
                  "WHERE d.day = (SELECT MAX(day) FROM sales)") is None
    assert _sales(f"WITH latest AS (SELECT MAX(day) AS m FROM sales) SELECT SUM(s.target) FROM stores s "
                  f"JOIN {PER_STORE_DAY} d ON s.store_id = d.store_id JOIN latest l ON d.day = l.m") is None
    assert _sales(f"SELECT SUM(s.target) FROM {PER_STORE_DAY} d RIGHT JOIN stores s "
                  "ON s.store_id = d.store_id AND d.day = '2024-01-01'") is None


def test_a_derived_table_whose_columns_a_list_renames_is_left_unread():
    # The list renames by position: p.policy_id is the first output (the premium amount, aliased x), not the
    # column the SELECT calls policy_id.
    inner = ("(SELECT earned_premium_cents AS x, policy_id FROM fact_premium GROUP BY earned_premium_cents, policy_id)")
    assert _check(f"WITH p(policy_id, x) AS {inner} SELECT SUM(c.paid_amount_cents) FROM fact_claim c "
                  "JOIN p ON c.policy_id = p.policy_id") is None
    assert _check(f"SELECT SUM(c.paid_amount_cents) FROM fact_claim c JOIN {inner} AS p(policy_id, x) "
                  "ON c.policy_id = p.policy_id") is None


def test_without_the_pin_the_derived_table_repeats_per_store():
    refusal = _sales(f"SELECT SUM(s.target) FROM stores s JOIN {PER_STORE_DAY} d ON s.store_id = d.store_id")
    assert refusal is not None and refusal.code is RefusalCode.FAN_OUT  # 730 days over 50 stores


FOLD_PROFILE = {"fact_claim": {"claim_id": (30000, 30000, 0), "policy_id": (30000, 23322, 0),
                               "paid": (30000, 29000, 0)},
                "fact_premium": {"premium_id": (125000, 125000, 0), "policy_id": (125000, 50000, 0),
                                 "claim_id": (125000, 30000, 0)}}


@pytest.mark.parametrize("join", ['JOIN {} "P" USING (claim_id)', 'SEMI JOIN {} "P" USING (claim_id)'])
def test_a_subquery_whose_alias_folds_onto_a_tables_takes_none_of_its_joins(join):
    per_claim = "(SELECT claim_id, COUNT(*) AS n FROM fact_claim GROUP BY claim_id)"
    sql = ("SELECT SUM(c.paid) FROM fact_claim c JOIN fact_premium p ON c.policy_id = p.policy_id "
           + join.format(per_claim))
    refusal = check_fanout(sqlglot.parse_one(sql, read="postgres"), {t: set(c) for t, c in FOLD_PROFILE.items()},
                           _facts_of(FOLD_PROFILE), dialect="postgres")
    assert refusal is not None and refusal.code is RefusalCode.FAN_OUT  # p's policy_id still repeats


# The repeat proof fires only in the plainest shape: no other column of the derived table read anywhere in the scope.
LATEST = "latest AS (SELECT MAX(day) AS day FROM sales)"


@pytest.mark.parametrize("sql", [
    f"SELECT SUM(s.target) FROM stores s JOIN {PER_STORE_DAY} d ON s.store_id = d.store_id WHERE day = '2024-01-01'",
    f"SELECT SUM(s.target) FROM stores s JOIN {PER_STORE_DAY} d ON s.store_id = d.store_id "
    "WHERE day = (SELECT MAX(day) FROM sales)",
    f"SELECT SUM(s.target) FROM stores s JOIN {PER_STORE_DAY} d ON s.store_id = d.store_id AND day = '2024-01-01'",
    f"WITH {LATEST} SELECT SUM(s.target) FROM stores s JOIN {PER_STORE_DAY} d ON s.store_id = d.store_id "
    "JOIN latest USING (day)",
    f"WITH {LATEST} SELECT SUM(s.target) FROM stores s JOIN {PER_STORE_DAY} d ON s.store_id = d.store_id "
    "NATURAL JOIN latest",
    f"WITH {LATEST} SELECT SUM(s.target) FROM stores s JOIN {PER_STORE_DAY} d ON s.store_id = d.store_id "
    "RIGHT JOIN latest l ON d.day = l.day",
    f"WITH {LATEST} SELECT SUM(s.target) FROM stores s JOIN {PER_STORE_DAY} d ON s.store_id = d.store_id "
    "SEMI JOIN latest l ON d.day = l.day",
    f"WITH {LATEST} SELECT SUM(s.target) FROM stores s JOIN {PER_STORE_DAY} d ON s.store_id = d.store_id "
    "ANTI JOIN latest l ON d.day = l.day",
    f"SELECT SUM(s.target) FROM stores s JOIN {PER_STORE_DAY} d ON s.store_id = d.store_id "
    "WHERE EXISTS (SELECT 1 FROM sales x WHERE x.day = d.day AND x.amt > 0)",
    f"SELECT SUM(s.target) FROM stores s JOIN {PER_STORE_DAY} d ON s.store_id = d.store_id "
    "WHERE NOT EXISTS (SELECT 1 FROM sales x WHERE x.day = d.day AND x.amt < 0)",
    f"SELECT d.day, SUM(s.target) FROM stores s JOIN {PER_STORE_DAY} d ON s.store_id = d.store_id GROUP BY d.day",
])
def test_any_read_of_the_derived_tables_other_columns_leaves_the_repeat_unproved(sql):
    assert _sales(sql) is None


@pytest.mark.parametrize("aggregates", ["SUM(CASE WHEN d.day = '2024-01-01' THEN s.target END)",
                                        "SUM(s.target) FILTER (WHERE d.day = '2024-01-01')",
                                        "SUM(s.target), MAX(d.a)"])
def test_a_read_of_another_column_inside_an_aggregate_leaves_the_repeat_unproved(aggregates):
    # A CASE or FILTER inside the aggregate can pin the day as a WHERE does. Every read counts, an aggregate's
    # included, so a plain MAX(d.a) beside the sum is unknown too, not refused: the allow-list errs that way.
    assert _sales(f"SELECT {aggregates} FROM stores s JOIN {PER_STORE_DAY} d ON s.store_id = d.store_id") is None


@pytest.mark.parametrize("join", ["NATURAL JOIN holidays", "JOIN holidays USING (day)"])
def test_a_join_that_matches_on_the_derived_tables_other_column_leaves_the_repeat_unproved(join):
    # Both join holidays on day, which only d holds of the tables before them: d's day is narrowed, unnamed.
    assert _sales(f"SELECT SUM(s.target) FROM stores s JOIN {PER_STORE_DAY} d ON s.store_id = d.store_id {join}") is None


def test_the_derived_tables_own_definition_is_not_read_as_a_use_of_it():
    from sqlglot.optimizer.scope import traverse_scope

    from mnemiq.sql.fanout_check import _scope_sources

    root = traverse_scope(sqlglot.parse_one(WIDER, read="duckdb"))[-1]
    _, _, derived = _scope_sources(root, VISIBLE, KEYS)
    (grain,) = derived.values()
    # the key the join reads, as one side of its equality, and nothing of its definition
    assert grain.read_beside == frozenset({"policy_id"}) and not grain.reads_every_output


# The branch review's counterexamples, end to end.
OIP_PROFILE = {"orders": {"oid": (2, 2, 0), "amt": (2, 2, 0)}, "invoices": {"iid": (2, 2, 0), "oid": (2, 2, 0)},
               "payments": {"pid": (3, 3, 0), "iid": (3, 2, 0), "oid": (3, 2, 0)}}
CF_PROFILE = {"c": {"k": (2, 2, 0), "amt": (2, 2, 0), "loc": (2, 2, 0)},
              "f": {"k": (3, 2, 0), "v": (3, 3, 0), "loc": (3, 2, 0)}}
CF_REPEATING = {"c": {"k": (3, 2, 0), "loc": (3, 2, 0), "amt": (3, 3, 0)},
                "f": {"k": (3, 2, 0), "loc": (3, 2, 0), "v": (3, 3, 0)}}


def _on(profile: dict, sql: str):
    return _check(sql, keys=_facts_of(profile), visible={t: set(c) for t, c in profile.items()})


def test_a_derived_table_joined_to_two_tables_hides_no_proven_fan_out():
    # Orders 100 and 200, the first with two payments: the sum is 400 against 300, and main refuses it.
    refusal = _on(OIP_PROFILE, "SELECT SUM(o.amt) FROM orders o JOIN invoices i ON i.oid = o.oid "
                               "JOIN payments p ON p.iid = i.iid "
                               "JOIN (SELECT DISTINCT oid, pid FROM payments) d ON d.oid = o.oid AND d.pid = p.pid")
    assert refusal is not None and refusal.code is RefusalCode.FAN_OUT


def test_a_derived_table_joined_to_two_tables_leaves_the_count_chasm_refused():
    refusal = _on(CF_REPEATING, "SELECT COUNT(*) FROM c JOIN f ON c.k = f.k JOIN (SELECT DISTINCT k, loc FROM f) d "
                                "ON d.k = c.k AND d.loc = c.loc AND d.k = f.k AND d.loc = f.loc")
    assert refusal is not None and refusal.code is RefusalCode.FAN_OUT


def test_two_unnamed_subqueries_do_not_crash_the_guard():
    assert _on(OIP_PROFILE, "SELECT COUNT(*) FROM (SELECT 1) CROSS JOIN (SELECT 2)") is None


@pytest.mark.parametrize("anti", ["WHERE d.k IS NULL", "WHERE NOT EXISTS (SELECT 1 FROM f x WHERE x.k = d.k)",
                                  "WHERE d.k IS NOT DISTINCT FROM NULL", "WHERE COALESCE(d.k, -1) = -1"])
def test_an_anti_join_on_the_derived_key_is_refused_as_on_a_base_table(anti):
    # It keeps only the claims d does not match, once each, but the guard reads no anti-join, against a base table
    # either (main refuses the same join to f itself): a derived table is read as a table is.
    refusal = _on(CF_PROFILE, f"SELECT SUM(c.amt) FROM c LEFT JOIN (SELECT DISTINCT k, v FROM f) d ON c.k = d.k {anti}")
    assert refusal is not None and refusal.code is RefusalCode.FAN_OUT


@pytest.mark.parametrize("sql", [
    "SELECT d.*, SUM(c.amt) FROM c JOIN (SELECT DISTINCT k, v FROM f) d ON c.k = d.k GROUP BY ALL",
    "SELECT d, SUM(c.amt) FROM c JOIN (SELECT DISTINCT k, v FROM f) d ON c.k = d.k GROUP BY d",
])
def test_a_star_or_whole_row_read_of_the_derived_table_leaves_the_repeat_unproved(sql):
    assert _on(CF_PROFILE, sql) is None


@pytest.mark.parametrize("sql", [
    "WITH d AS (SELECT DISTINCT k, v FROM f) SELECT SUM(c.amt) FROM c JOIN d AS x TABLESAMPLE reservoir (1 ROWS) "
    "ON c.k = x.k",
    "SELECT SUM(c.amt) FROM c JOIN (SELECT DISTINCT k, v FROM f) AS x TABLESAMPLE reservoir (1 ROWS) ON c.k = x.k",
])
def test_a_sample_on_the_derived_reference_leaves_it_unread(sql):
    assert _on(CF_PROFILE, sql) is None


def test_a_repeated_key_the_join_may_not_meet_is_still_refused_as_for_a_base_table():
    # Whole-table facts, as the guard reads every table: some k repeats in the derived table, so the join is refused
    # even where the rows it meets hold that key once. The design's stated risk, shared with base tables.
    refusal = _on(CF_PROFILE, "SELECT SUM(c.amt) FROM c JOIN (SELECT DISTINCT k, v FROM f) d ON c.k = d.k")
    assert refusal is not None and refusal.code is RefusalCode.FAN_OUT


W_DISTINCT = "(SELECT DISTINCT k, v FROM f)"


@pytest.mark.parametrize("sql", [
    f"SELECT d.k, SUM(c.amt) FROM c JOIN {W_DISTINCT} d ON c.k = d.k GROUP BY d.k",
    f"SELECT k, SUM(c.amt) FROM c JOIN {W_DISTINCT} d USING (k) GROUP BY k",
    f"SELECT SUM(c.amt) FROM c JOIN {W_DISTINCT} d ON c.k = d.k WHERE d.k IS NOT NULL",
    f"SELECT SUM(c.amt) FROM c JOIN {W_DISTINCT} d ON c.k = d.k ORDER BY MAX(d.k)",
    f"SELECT SUM(c.amt), COUNT(d.k) FROM c JOIN {W_DISTINCT} d ON c.k = d.k",
    f"SELECT SUM(c.amt), COUNT(CASE WHEN d.k IS NULL THEN 1 END) FROM c LEFT JOIN {W_DISTINCT} d ON c.k = d.k",
    f"SELECT d.k IS NULL AS m, SUM(c.amt) FROM c LEFT JOIN {W_DISTINCT} d ON c.k = d.k GROUP BY 1",
    f"SELECT SUM(c.amt) FROM c JOIN {W_DISTINCT} d ON c.k = d.k WHERE NOT (d.k IS NULL)",
    f"SELECT SUM(c.amt) FROM c JOIN {W_DISTINCT} d ON c.k = d.k WHERE EXISTS (SELECT 1 FROM f x WHERE x.k = d.k)",
])
def test_reading_the_join_key_itself_leaves_the_repeat_proved(sql):
    # Selecting, grouping, ordering or counting by the key cannot pin d's other columns: each c row still repeats
    refusal = _on(CF_PROFILE, sql)
    assert refusal is not None and refusal.code is RefusalCode.FAN_OUT


@pytest.mark.parametrize("sql", [
    f"SELECT *, SUM(c.amt) FROM c JOIN {W_DISTINCT} d ON c.k = d.k GROUP BY ALL",
    f"SELECT SUM(c.amt) FROM c JOIN (({W_DISTINCT[1:-1]})) AS x TABLESAMPLE reservoir (1 ROWS) ON c.k = x.k",
])
def test_a_grouping_by_every_column_or_a_sampled_reference_is_not_refused(sql):
    assert _on(CF_PROFILE, sql) is None


def test_a_projected_star_with_no_grouping_narrows_nothing():
    # A window sum over every joined row: d.* is read, not grouped on, so each c row is still repeated per v
    refusal = _on(CF_PROFILE, f"SELECT d.*, SUM(c.amt) OVER () FROM c JOIN {W_DISTINCT} d ON c.k = d.k")
    assert refusal is not None and refusal.code is RefusalCode.FAN_OUT


def test_a_derived_table_aliased_like_one_of_its_columns_is_read_by_that_column():
    # DuckDB resolves the bare `day` to the column: the pin narrows it, so the repeat is unproved.
    assert _sales("SELECT SUM(s.target) FROM stores s JOIN (SELECT store_id, day, SUM(amt) AS a FROM sales "
                  "GROUP BY store_id, day) day ON s.store_id = day.store_id WHERE day = '2024-01-01'") is None


def test_a_whole_row_read_anywhere_reads_every_column():
    # `d = ROW(1, 5)` pins every column of d, the WHERE as much as a grouping
    assert _on(CF_PROFILE, f"SELECT SUM(c.amt) FROM c JOIN {W_DISTINCT} d ON c.k = d.k WHERE d = ROW(1, 5)") is None


@pytest.mark.parametrize("sql", [
    "WITH d AS ((SELECT DISTINCT k, v FROM f)) SELECT SUM(c.amt) FROM c LEFT JOIN d ON c.k = d.k AND d.v = 5",
    # d.k is f.v here, unique: the CTE's column list renames by position through the extra parentheses
    "WITH d(v, k) AS ((SELECT DISTINCT f.k, f.v FROM f)) SELECT SUM(c.amt) FROM c JOIN d ON c.k = d.k",
])
def test_a_cte_body_in_double_parentheses_is_read_as_its_cte(sql):
    assert _on(CF_PROFILE, sql) is None


STRUCT_PROFILE = {"c": {"k": (2, 2, 0), "amt": (2, 2, 0)}, "f": {"k": (3, 2, 0), "s": (3, 3, 0)}}


@pytest.mark.parametrize("sql", [
    "SELECT SUM(c.amt) FROM c JOIN (SELECT DISTINCT k, s FROM f) x ON c.k = x.k WHERE x.s.f <> 2",
    "SELECT SUM(c.amt) FROM c JOIN (SELECT DISTINCT k, s FROM f) x ON c.k = x.k WHERE s.f <> 2",
    "SELECT x.s.*, SUM(c.amt) FROM c JOIN (SELECT DISTINCT k, s FROM f) x ON c.k = x.k GROUP BY ALL",
])
def test_a_struct_field_of_a_derived_column_is_a_read_of_that_column(sql):
    assert _on(STRUCT_PROFILE, sql) is None


@pytest.mark.parametrize("sql", [
    f"SELECT SUM(c.amt) FROM c JOIN {W_DISTINCT} d ON c.k = d.k WHERE COLUMNS('^v$') = 5",
    f"SELECT SUM(c.amt) FROM c JOIN {W_DISTINCT} d ON c.k = d.k WHERE COLUMNS(d.*) IN (1, 2, 5, 7)",
    f"SELECT SUM(c.amt) FROM c JOIN {W_DISTINCT} d ON c.k = d.k WHERE ROW(d.*) = ROW(1, 5)",
    f"SELECT COLUMNS('^(v)$'), SUM(c.amt) FROM c JOIN {W_DISTINCT} d ON c.k = d.k GROUP BY ALL",
])
def test_a_columns_expression_or_a_star_inside_an_expression_reads_every_output(sql):
    assert _on(CF_PROFILE, sql) is None


def test_a_table_aliased_like_a_derived_column_is_not_read_as_that_column():
    # `v.amt` is the claims table's column: d's own v is never read, so the repeat stays proved
    refusal = _on(CF_PROFILE, f"SELECT SUM(v.amt) FROM c v JOIN {W_DISTINCT} d ON v.k = d.k")
    assert refusal is not None and refusal.code is RefusalCode.FAN_OUT


@pytest.mark.parametrize("sql", [
    "SELECT SUM(c.amt) FROM c JOIN (SELECT DISTINCT s.k, s.s FROM f s) x ON c.k = x.k WHERE s.f <> 2",
    "SELECT SUM(c.amt) FROM c JOIN (SELECT DISTINCT k, s FROM f) x ON c.k = x.k "
    "WHERE s.f <> 2 AND EXISTS (SELECT 1 FROM f s WHERE s.k = c.k)",
])
def test_a_table_alias_the_scope_cannot_see_does_not_hide_a_struct_field_read(sql):
    # `s` names a table only inside the definition or a nested subquery: here, `s.f` is a field of x's column s
    assert _on(STRUCT_PROFILE, sql) is None


def test_a_limit_on_a_parenthesized_cte_body_leaves_it_unread():
    # `LIMIT 1` sits on the wrapper, outside the SELECT the grain reads: d holds one row, so nothing repeats.
    assert _on(CF_PROFILE, "WITH d AS ((SELECT DISTINCT k, v FROM f) LIMIT 1) "
                           "SELECT SUM(c.amt) FROM c JOIN d ON c.k = d.k") is None
    refusal = _on(CF_PROFILE, "WITH d AS ((SELECT DISTINCT k, v FROM f)) SELECT SUM(c.amt) FROM c JOIN d ON c.k = d.k")
    assert refusal is not None and refusal.code is RefusalCode.FAN_OUT


LATERAL_PROFILE = {"c": {"id": (2, 2, 0), "cid": (2, 2, 0), "k": (2, 1, 0), "n": (2, 2, 0)},
                   "f": {"id": (4, 2, 0), "k": (4, 2, 0), "v": (4, 4, 0)}, "g": {"gid": (2, 2, 0), "cid": (2, 2, 0)}}


@pytest.mark.parametrize("sql", [
    "SELECT SUM(d.total) FROM c JOIN (SELECT f.k, SUM(f.v) AS total FROM f WHERE f.id = c.id GROUP BY f.k) d "
    "ON d.k = c.k",
    "SELECT SUM(d.total) FROM c JOIN (SELECT k, SUM(v) AS total FROM f WHERE id = cid GROUP BY k) d ON d.k = c.k",
    "SELECT SUM(d.total) FROM c JOIN (SELECT k, SUM(v) AS total FROM f "
    "WHERE EXISTS (SELECT 1 FROM f g WHERE g.id = c.id) GROUP BY k) d ON d.k = c.k",
])
def test_a_derived_table_that_reads_the_joining_row_is_left_unread(sql):
    # Evaluated once per c row (an implicit lateral), it has no grain of its own to read.
    assert _on(LATERAL_PROFILE, sql) is None


@pytest.mark.parametrize("body", ["WHERE EXISTS (SELECT 1 FROM f g WHERE g.id = f.id) GROUP BY k",
                                  "GROUP BY k HAVING total > 0"])
def test_a_derived_table_that_reads_only_its_own_sources_is_still_read(body):
    # A subquery's read of the derived table's own source, or of its own output, is no read of the joining row
    refusal = _on(LATERAL_PROFILE, f"SELECT SUM(d.total) FROM c JOIN (SELECT k, SUM(v) AS total FROM f {body}) d "
                                   "ON d.k = c.k")
    assert refusal is not None and refusal.code is RefusalCode.FAN_OUT


CTE_FOLD_PROFILE = {"c": {"k": (2, 2, 0), "amt": (2, 2, 0)}, "f": {"k": (3, 2, 0), "v": (3, 3, 0)},
                "raw": {"k": (3, 2, 0), "v": (3, 3, 0)}}


def test_a_base_table_named_like_a_cte_in_another_case_gives_the_derived_table_no_base():
    # The engine folds `f` onto the CTE `F`: the physical f's counts are not the rows this reads.
    assert _on(CTE_FOLD_PROFILE, "WITH F AS (SELECT raw.k, MIN(raw.v) AS v FROM raw GROUP BY raw.k) "
                             "SELECT SUM(c.amt) FROM c JOIN (SELECT DISTINCT k, v FROM f) d ON c.k = d.k") is None
    refusal = _on(CTE_FOLD_PROFILE, "SELECT SUM(c.amt) FROM c JOIN (SELECT DISTINCT k, v FROM f) d ON c.k = d.k")
    assert refusal is not None and refusal.code is RefusalCode.FAN_OUT


@pytest.mark.parametrize("derived", ["(SELECT k, v, MAX(loc) AS m FROM f GROUP BY k, v)",
                                     "(SELECT DISTINCT k, v AS w FROM f ORDER BY w)"])
def test_a_bare_name_of_the_derived_tables_own_table_or_output_is_no_read_of_the_joining_row(derived):
    # `loc` is f's column and `w` the SELECT's own output: neither reads c, so d keeps its grain
    refusal = _on(CF_PROFILE, f"SELECT d.*, SUM(c.amt) OVER () FROM c JOIN {derived} d ON c.k = d.k")
    assert refusal is not None and refusal.code is RefusalCode.FAN_OUT


@pytest.mark.parametrize("sql", [
    "WITH f AS (SELECT DISTINCT k, v FROM f) SELECT SUM(c.amt) FROM c JOIN f ON c.k = f.k",
    "WITH f AS (SELECT DISTINCT k, v FROM f) SELECT SUM(c.amt) FROM c JOIN f d ON c.k = d.k",
    "WITH F AS (SELECT DISTINCT k, v FROM f) SELECT SUM(c.amt) FROM c JOIN F ON c.k = F.k",
    "WITH d AS ((SELECT DISTINCT k, v FROM f) ORDER BY k) SELECT SUM(c.amt) FROM c JOIN d ON c.k = d.k",
])
def test_a_cte_named_after_its_own_table_or_ordered_outside_its_select_keeps_its_base(sql):
    # Inside a CTE's own body its name is the physical table; an ORDER BY on the parentheses removes no row
    refusal = _on(CF_PROFILE, sql)
    assert refusal is not None and refusal.code is RefusalCode.FAN_OUT


@pytest.mark.parametrize("sql", [
    "SELECT SUM(d.total) FROM c JOIN (SELECT k, SUM(v) AS total FROM f GROUP BY k HAVING cid > 1) d ON d.k = c.k",
    "WITH g AS (SELECT DISTINCT k FROM f) SELECT SUM(d.total) FROM c g "
    "JOIN (SELECT f.k, SUM(f.v) AS total FROM f WHERE f.id = g.id GROUP BY f.k) d ON d.k = g.k",
])
def test_a_joining_row_read_in_having_or_through_a_cte_named_like_it_is_still_a_lateral(sql):
    assert _on(LATERAL_PROFILE, sql) is None


def test_a_cte_the_derived_table_cannot_see_leaves_it_its_base_table():
    # The nested `f` is out of the derived table's reach: its `f` is the physical table, read by its counts
    refusal = _on(CF_PROFILE, f"SELECT SUM(c.amt) FROM c JOIN {W_DISTINCT} d ON c.k = d.k "
                              "WHERE EXISTS (WITH f AS (SELECT 1 AS k) SELECT 1 FROM f)")
    assert refusal is not None and refusal.code is RefusalCode.FAN_OUT


def test_a_derived_table_over_unnamed_subqueries_does_not_crash_the_guard():
    assert _on(CF_PROFILE, "SELECT SUM(c.amt) FROM c JOIN (SELECT DISTINCT x.k, x.v FROM f x, (SELECT 1), (SELECT 2)) d "
                           "ON c.k = d.k") is None


@pytest.mark.parametrize("join", ["SEMI", "ANTI"])
def test_a_semi_or_anti_join_inside_a_derived_table_reads_its_own_table_not_the_joining_row(join):
    refusal = _on(CF_PROFILE, f"SELECT SUM(d.n) FROM f JOIN (SELECT f.k, COUNT(*) AS n FROM f {join} JOIN c "
                              "ON c.k = f.k GROUP BY f.k) d ON f.k = d.k")
    assert refusal is not None and refusal.code is RefusalCode.FAN_OUT


MIXED_PROFILE = {"main.c": {"k": (2, 1, 0)}, "main.f": {"k": (3, 2, 0), "v": (3, 3, 0), "s": (3, 3, 0)},
                 "zz": {"a": (1, 1, 0)}}


def test_a_having_on_the_derived_tables_own_output_is_no_read_of_the_joining_row():
    # On a mixed catalog the merged pass has no schema; the lateral check builds its own and reads `n` as the alias
    refusal = _on(MIXED_PROFILE, "SELECT SUM(d.n) FROM main.f JOIN (SELECT k, SUM(v) AS n FROM main.f GROUP BY k "
                                 "HAVING n > 0) d ON f.k = d.k")
    assert refusal is not None and refusal.code is RefusalCode.FAN_OUT


@pytest.mark.parametrize("body", [
    "WHERE EXISTS (SELECT 1 FROM (SELECT k AS kk FROM main.c) z WHERE kk > 0) GROUP BY k",  # a nested output
    "GROUP BY k HAVING SUM(s.a) > 0",  # a field of f's struct column s
])
def test_a_name_the_derived_table_reads_from_its_own_sources_is_no_read_of_the_joining_row(body):
    # On a mixed catalog the merged pass has no schema; the lateral check builds its own from the tables named
    refusal = _on(MIXED_PROFILE, f"SELECT SUM(d.n) FROM main.f JOIN (SELECT k, SUM(v) AS n FROM main.f {body}) d "
                                 "ON f.k = d.k")
    assert refusal is not None and refusal.code is RefusalCode.FAN_OUT


def test_a_qualifier_naming_the_joining_row_is_read_as_it_though_a_column_shares_its_name():
    # `s` is c's alias here and a column of f: `s.k` is read as the joining row's, an implicit lateral (as it is
    # unless f's s is a struct with a field k): the safe side
    assert _on(MIXED_PROFILE, "SELECT SUM(d.n) FROM main.c s JOIN (SELECT k, SUM(v) AS n FROM main.f "
                              "WHERE f.k = s.k GROUP BY k) d ON s.k = d.k") is None


@pytest.mark.parametrize("derived", [
    # The qualified pass reads `c.id` beside a table function as a field of the function's output
    "(SELECT f.k, SUM(f.v) AS total FROM f JOIN range(3) t ON t.range = f.id WHERE f.v > c.id GROUP BY f.k)",
    # A bare name in a table function's arguments is in no scope's columns
    "(SELECT f.k, SUM(f.v) AS total FROM f JOIN range(n) r ON r.range = f.id GROUP BY f.k)",
    # A CTE's body cannot see the FROM items of the SELECT around it, nor a derived table those after it: `cid` is c's
    "(WITH x AS (SELECT f.k, f.v FROM f WHERE f.id = cid) SELECT x.k, SUM(x.v) AS total FROM x "
    "JOIN g ON g.gid = x.k GROUP BY x.k)",
    "(SELECT z.k, SUM(z.v) AS total FROM (SELECT f.k, f.v FROM f WHERE f.id = cid) z JOIN g ON g.gid = z.k "
    "GROUP BY z.k)",
])
def test_a_derived_table_reading_the_joining_row_where_no_name_check_can_tell_is_left_unread(derived):
    assert _on(LATERAL_PROFILE, f"SELECT SUM(d.total) FROM c JOIN {derived} d ON d.k = c.k") is None


def test_an_unaliased_lateral_is_left_unread_in_the_merged_pass_too():
    # The merged SQL names it afresh (`_q_0`): the mark its SELECT carries, not a name, tells that pass
    assert _on(LATERAL_PROFILE, "SELECT SUM(total) FROM c JOIN (WITH x AS (SELECT f.k, f.v FROM f WHERE f.id = cid) "
                                "SELECT x.k AS kk, SUM(x.v) AS total FROM x JOIN g ON g.gid = x.k GROUP BY x.k) "
                                "ON kk = c.k") is None


@pytest.mark.parametrize("source", ["s", "(SELECT * FROM f) z"])
def test_a_star_cte_or_subquery_inside_a_derived_table_reads_its_tables_columns(source):
    # `SELECT * FROM f` outputs f's columns: k and v read from it are the derived table's own, not the joining row's
    refusal = _on(LATERAL_PROFILE, f"WITH s AS (SELECT * FROM f) SELECT SUM(d.total) FROM c "
                                   f"JOIN (SELECT k, SUM(v) AS total FROM {source} GROUP BY k) d ON d.k = c.k")
    assert refusal is not None and refusal.code is RefusalCode.FAN_OUT


@pytest.mark.parametrize("derived", [
    "(SELECT k, cid, SUM(v) AS total FROM f WHERE id = cid GROUP BY k, cid)",
    "(SELECT k, SUM(v * cid) AS cid, SUM(v) AS total FROM f GROUP BY k)",
    "(SELECT z.k, SUM(z.cid) AS total FROM (SELECT f.k, cid FROM f) z GROUP BY z.k)",
])
def test_an_outer_name_the_derived_table_projects_does_not_vouch_for_itself(derived):
    # `cid` is c's column only: projected, or named as an output, it is still read from the joining row
    assert _on(LATERAL_PROFILE, f"SELECT SUM(d.total) FROM c JOIN {derived} d ON d.k = c.k") is None


@pytest.mark.parametrize("sql", [
    # through a chain of CTEs to f
    "WITH s1 AS (SELECT * FROM f), s AS (SELECT * FROM s1) SELECT SUM(d.total) FROM c "
    "JOIN (SELECT k, SUM(v) AS total FROM s GROUP BY k) d ON d.k = c.k",
    # the nearer WITH's s, not the farther one over g
    "WITH s AS (SELECT * FROM g) SELECT SUM(x.t) FROM (WITH s AS (SELECT * FROM f) SELECT SUM(d.total) AS t FROM c "
    "JOIN (SELECT k, SUM(v) AS total FROM s GROUP BY k) d ON d.k = c.k) x",
    # the derived table's own WITH s, not the statement's
    "WITH s AS (SELECT * FROM g) SELECT SUM(d.total) FROM c "
    "JOIN (WITH s AS (SELECT * FROM f) SELECT k, SUM(v) AS total FROM s GROUP BY k) d ON d.k = c.k",
    # inside the CTE f's own body, f is the physical table
    "WITH f AS (SELECT SUM(d.total) AS t FROM c JOIN (SELECT k, SUM(v) AS total FROM f GROUP BY k) d ON d.k = c.k) "
    "SELECT * FROM f",
])
def test_a_derived_table_reads_each_cte_in_its_reach_as_the_engine_does(sql):
    refusal = _on(LATERAL_PROFILE, sql)
    assert refusal is not None and refusal.code is RefusalCode.FAN_OUT


@pytest.mark.parametrize("item", ["range(3) t ON t.range = f.id", "UNNEST([1, 2]) AS u(i) ON u.i = f.id"])
def test_a_derived_table_with_a_table_function_is_left_unread(item):
    # Its arguments may read the joining row and sqlglot reads columns beside it unreliably: read as main reads it
    assert _on(LATERAL_PROFILE, "SELECT SUM(d.total) FROM c JOIN (SELECT f.k, SUM(f.v) AS total FROM f "
                                f"JOIN {item} GROUP BY f.k) d ON d.k = c.k") is None


SCHEMAS_PROFILE = {"a.c": {"k": (2, 1, 0)}, "a.f": {"k": (3, 2, 0), "v": (3, 3, 0)},
                   "b.f": {"k": (3, 2, 0), "w": (3, 3, 0)}}


def test_tables_of_one_name_in_two_schemas_are_each_read_by_their_own_columns():
    refusal = _on(SCHEMAS_PROFILE, "SELECT SUM(d.total) FROM a.c JOIN (SELECT k, SUM(w) AS total FROM b.f "
                                   "WHERE k IN (SELECT k FROM a.f) GROUP BY k) d ON d.k = c.k")
    assert refusal is not None and refusal.code is RefusalCode.FAN_OUT


@pytest.mark.parametrize("sql", [
    "WITH RECURSIVE s AS (SELECT k, v FROM f UNION ALL SELECT k + 1, v FROM s WHERE k < 3) SELECT SUM(d.total) FROM c "
    "JOIN (SELECT k, SUM(v) AS total FROM s GROUP BY k) d ON d.k = c.k",
    # the body's own WITH RECURSIVE, beside a CTE of the statement's
    "WITH s1 AS (SELECT * FROM f) SELECT SUM(d.total) FROM c JOIN (WITH RECURSIVE r AS (SELECT k, v FROM s1 UNION ALL "
    "SELECT k + 1, v FROM r WHERE k < 3) SELECT k, SUM(v) AS total FROM r GROUP BY k) d ON d.k = c.k",
    # VALUES is no table function: read as any other source is
    "SELECT SUM(d.total) FROM c JOIN (SELECT k, SUM(v) AS total FROM (VALUES (1, 2), (1, 3)) z(k, v) GROUP BY k) d "
    "ON d.k = c.k",
    # a lateral `d` in one scope leaves another scope's `d` read
    "SELECT SUM(d.total) FROM c JOIN (SELECT k, SUM(v) AS total FROM f GROUP BY k) d ON d.k = c.k WHERE c.id IN "
    "(SELECT d.k FROM g JOIN (SELECT f.k, SUM(f.v) AS t FROM f WHERE f.id = g.gid GROUP BY f.k) d ON d.k = g.gid)",
])
def test_a_derived_table_no_joining_row_reaches_is_read_by_its_grain(sql):
    refusal = _on(LATERAL_PROFILE, sql)
    assert refusal is not None and refusal.code is RefusalCode.FAN_OUT


QUOTED_PROFILE = {"orders": {"customerId": (2, 1, 0)}, "payments": {"customerId": (4, 2, 0), "amountCents": (4, 4, 0)}}


def test_a_derived_table_reading_quoted_mixed_case_columns_on_postgres_is_read_by_its_grain():
    # Postgres runs no subquery in FROM per outer row without LATERAL: nothing to check, whatever sqlglot normalizes
    sql = ('SELECT SUM(d.total) FROM orders o JOIN (SELECT p."customerId", SUM(p."amountCents") AS total '
           'FROM payments p GROUP BY p."customerId") d ON d."customerId" = o."customerId"')
    refusal = check_fanout(sqlglot.parse_one(sql, read="postgres"), {t: set(c) for t, c in QUOTED_PROFILE.items()},
                           _facts_of(QUOTED_PROFILE), dialect="postgres")
    assert refusal is not None and refusal.code is RefusalCode.FAN_OUT


@pytest.mark.parametrize("derived", [
    # DuckDB reads `n` in the aggregate as the joining row's, sqlglot as the SELECT's own alias
    "(SELECT f.k, f.id AS n, SUM(f.v * n) AS total FROM f GROUP BY f.k, f.id)",
    # an UNPIVOT turns sqlglot's check of outer names off: `n` is c's
    "(SELECT k, SUM(val) AS total FROM f UNPIVOT (val FOR name IN (v)) WHERE val > n * 15 GROUP BY k)",
])
def test_a_joining_row_name_sqlglot_would_resolve_inside_leaves_the_derived_table_unread(derived):
    assert _on(LATERAL_PROFILE, f"SELECT SUM(d.total) FROM c JOIN {derived} d ON d.k = c.k") is None


def test_a_cte_defined_after_the_one_holding_the_derived_table_is_out_of_its_reach():
    # x cannot see the later g, so `n` is c's: the derived table reads the joining row
    assert _on(LATERAL_PROFILE, "WITH x AS (SELECT SUM(d.total) AS t FROM c JOIN (SELECT gid AS k, COUNT(*) AS total "
                                "FROM g WHERE gid <= n GROUP BY gid) d ON d.k = c.k), g AS (SELECT gid, cid, 0 AS n "
                                "FROM g) SELECT * FROM x") is None


@pytest.mark.parametrize("sql", [
    # an UNNEST tested for membership is no FROM item
    "SELECT SUM(d.total) FROM c JOIN (SELECT k, SUM(v) AS total FROM f WHERE 'x' IN (SELECT UNNEST(['x'])) "
    "GROUP BY k) d ON d.k = c.k",
    # a nearer CTE that shadows a farther one, after what it reads
    "WITH s AS (SELECT * FROM g) SELECT * FROM (WITH b AS (SELECT * FROM f), s AS (SELECT * FROM b) "
    "SELECT SUM(d.total) AS t FROM c JOIN (SELECT k, SUM(v) AS total FROM s GROUP BY k) d ON d.k = c.k) y",
])
def test_a_derived_table_beside_these_shapes_is_still_read(sql):
    refusal = _on(LATERAL_PROFILE, sql)
    assert refusal is not None and refusal.code is RefusalCode.FAN_OUT


@pytest.mark.parametrize("elsewhere", [
    "WHERE j.id IN (SELECT r.i FROM (SELECT UNNEST([1, 2]) AS i) r)",
    "WHERE j.id IN (SELECT r.i FROM (SELECT * FROM UNNEST([1, 2]) AS u(i)) r)",
    "WHERE j.id IN (SELECT q.i FROM g JOIN (SELECT f.id AS i FROM f WHERE f.id = g.gid) q ON TRUE)",
])
def test_a_lateral_elsewhere_leaves_the_merged_pass_reading_every_other_derived_table(elsewhere):
    # The fan-out shows only once j is merged into its reader: the merged pass skips the lateral, not d
    refusal = _on(LATERAL_PROFILE, "WITH j AS (SELECT c.id, d.total FROM c JOIN (SELECT k, SUM(v) AS total FROM f "
                                   f"GROUP BY k) d ON d.k = c.k) SELECT SUM(j.total) AS t FROM j {elsewhere}")
    assert refusal is not None and refusal.code is RefusalCode.FAN_OUT


@pytest.mark.parametrize("derived", [
    # DuckDB reads a HAVING name as the SELECT's alias before the joining row's column
    "(SELECT k, SUM(v) AS n, SUM(v) AS total FROM f GROUP BY k HAVING n > 0)",
    # an alias the joining row has no column for is the SELECT's own
    "(SELECT k, SUM(v) AS t, t * 2 AS total FROM f GROUP BY k)",
])
def test_a_derived_tables_own_alias_is_no_read_of_the_joining_row(derived):
    refusal = _on(LATERAL_PROFILE, f"SELECT SUM(d.total) FROM c JOIN {derived} d ON d.k = c.k")
    assert refusal is not None and refusal.code is RefusalCode.FAN_OUT


def test_the_lateral_mark_is_the_guards_own_and_stays_off_the_callers_tree():
    from mnemiq.sql.fanout_check import _LATERAL
    sql = ("WITH j AS (SELECT c.id, d.total FROM c JOIN (SELECT k, SUM(v) AS total FROM f GROUP BY k) d ON d.k = c.k) "
           "SELECT SUM(j.total) AS t FROM j WHERE j.id IN (SELECT q.i FROM g JOIN (SELECT f.id AS i, COUNT(*) AS n "
           "FROM f WHERE f.id = g.gid GROUP BY f.id) q ON TRUE)")
    ast = sqlglot.parse_one(sql, read="duckdb")
    refusal = check_fanout(ast, {t: set(c) for t, c in LATERAL_PROFILE.items()}, _facts_of(LATERAL_PROFILE))
    assert refusal is not None and refusal.code is RefusalCode.FAN_OUT
    assert not any(_LATERAL in s.meta for s in ast.find_all(exp.Select))
    # A value set under the mark's key any other way marks nothing: d is still read
    ast = sqlglot.parse_one(sql, read="duckdb")
    next(s for s in ast.find_all(exp.Select) if s.sql().startswith("SELECT k,")).meta[_LATERAL] = True
    refusal = check_fanout(ast, {t: set(c) for t, c in LATERAL_PROFILE.items()}, _facts_of(LATERAL_PROFILE))
    assert refusal is not None and refusal.code is RefusalCode.FAN_OUT


def test_a_scope_that_does_not_resolve_leaves_no_derived_subquery_read():
    # Two unnamed subqueries leave the laterals unknown: the lateral in the IN is not read by its grain either
    assert _on(LATERAL_PROFILE, "SELECT 1 FROM (SELECT 1), (SELECT 2) WHERE 1 IN (SELECT SUM(d.total) FROM c "
                                "JOIN (SELECT f.k, SUM(f.v) AS total FROM f WHERE f.id = c.id GROUP BY f.k) d "
                                "ON d.k = c.k)") is None


AMT_PROFILE = {"c": {"id": (2, 2, 0), "k": (2, 1, 0), "amt": (2, 2, 0)},
               "f": {"id": (4, 2, 0), "k": (4, 2, 0), "amt": (4, 4, 0)}}


@pytest.mark.parametrize("sql", [
    "SELECT SUM(d.amt) FROM c JOIN (SELECT k, SUM(amt) AS amt FROM f GROUP BY k) d ON d.k = c.k",
    "SELECT SUM(d.total) FROM c JOIN (SELECT k AS k, SUM(amt) AS total FROM f GROUP BY k) d ON d.k = c.k",
    # through its own subquery's output
    "SELECT SUM(d.amt) FROM c JOIN (SELECT k, SUM(amt) AS amt FROM (SELECT k, amt FROM f) z GROUP BY k) d ON d.k = c.k",
    # through a CTE, a star CTE, a CTE's column list, its own WITH, a star subquery
    "WITH s AS (SELECT k, amt FROM f) SELECT SUM(d.amt) FROM c JOIN (SELECT k, SUM(amt) AS amt FROM s GROUP BY k) d "
    "ON d.k = c.k",
    "WITH s AS (SELECT * FROM f) SELECT SUM(d.amt) FROM c JOIN (SELECT k, SUM(amt) AS amt FROM s GROUP BY k) d "
    "ON d.k = c.k",
    "WITH s(k, amt) AS (SELECT k, amt FROM f) SELECT SUM(d.amt) FROM c JOIN (SELECT k, SUM(amt) AS amt FROM s "
    "GROUP BY k) d ON d.k = c.k",
    "WITH s AS (SELECT k, amt FROM f) SELECT SUM(d.total) FROM c JOIN (SELECT k AS k, SUM(amt) AS total FROM s "
    "GROUP BY k) d ON d.k = c.k",
    "SELECT SUM(d.amt) FROM c JOIN (WITH s AS (SELECT k, amt FROM f) SELECT k, SUM(amt) AS amt FROM s GROUP BY k) d "
    "ON d.k = c.k",
    "SELECT SUM(d.amt) FROM c JOIN (SELECT k, SUM(amt) AS amt FROM (SELECT * FROM f) z GROUP BY k) d ON d.k = c.k",
])
def test_an_output_named_after_the_column_it_reads_is_the_derived_tables_own(sql):
    # `amt` and `k` are f's: the engine reads the body's own table before the joining row
    refusal = _on(AMT_PROFILE, sql)
    assert refusal is not None and refusal.code is RefusalCode.FAN_OUT


@pytest.mark.parametrize("sql", [
    # `w` is an outer CTE's output, the outer derived table's, or the outer VALUES' column
    "WITH x AS (SELECT gid AS w FROM g) SELECT SUM(d.total) FROM c JOIN x ON x.w = c.id "
    "JOIN (SELECT f.k, f.id AS w, SUM(f.v * w) AS total FROM f GROUP BY f.k, f.id) d ON d.k = c.k",
    "SELECT SUM(d.total) FROM c JOIN (SELECT gid AS w FROM g) x ON x.w = c.id "
    "JOIN (SELECT f.k, f.id AS w, SUM(f.v * w) AS total FROM f GROUP BY f.k, f.id) d ON d.k = c.k",
    "SELECT SUM(d.total) FROM c JOIN (VALUES (1), (2)) x(w) ON x.w = c.id "
    "JOIN (SELECT f.k, f.id AS w, SUM(f.v * w) AS total FROM f GROUP BY f.k, f.id) d ON d.k = c.k",
    # `range` is the outer table function's default column
    "SELECT SUM(d.total) FROM c JOIN range(3) x ON x.range = c.id "
    "JOIN (SELECT f.k, f.id AS range, SUM(f.v * range) AS total FROM f GROUP BY f.k, f.id) d ON d.k = c.k",
    # `f AS ff(id, k, x)` renames f's amt away: `amt` is the alias, which the engine reads as c's amt
    "SELECT SUM(d.total) FROM c JOIN (SELECT k, id AS amt, SUM(x * amt) AS total FROM f AS ff(id, k, x) "
    "GROUP BY k, id) d ON d.k = c.k",
])
def test_an_alias_the_joining_row_also_names_leaves_the_derived_table_unread(sql):
    assert _on(AMT_PROFILE if " ff(" in sql else LATERAL_PROFILE, sql) is None


@pytest.mark.parametrize("derived", ["(SELECT k, SUM(amt) AS amt FROM f AS ff(id) GROUP BY k)",
                                     "(SELECT k, SUM(x) AS amt FROM f AS ff(x) WHERE id > 0 GROUP BY k)"])
def test_a_partial_column_list_inside_a_derived_table_leaves_it_unread(derived):
    # `ff(id)` or `ff(x)` renames f's columns by position, which the profile does not keep: which of f's names are
    # left (`amt`? `id`?) cannot be told
    assert _on(AMT_PROFILE, f"SELECT SUM(d.amt) FROM c JOIN {derived} d ON d.k = c.k") is None


def test_a_full_column_list_inside_a_derived_table_names_every_column_it_has():
    refusal = _on(AMT_PROFILE, "SELECT SUM(d.total) FROM c JOIN (SELECT k, SUM(x) AS total FROM f AS ff(id, k, x) "
                               "GROUP BY k) d ON d.k = c.k")
    assert refusal is not None and refusal.code is RefusalCode.FAN_OUT


def test_a_quoted_name_is_matched_as_duckdb_matches_it_when_no_dialect_is_given():
    # DuckDB reads "Amt" as f's amt: the derived table's own column, so it is read by its grain
    refusal = _on(AMT_PROFILE, 'SELECT SUM(d.total) FROM c JOIN (SELECT k, SUM("Amt") AS total FROM f GROUP BY k) d '
                               'ON d.k = c.k')
    assert refusal is not None and refusal.code is RefusalCode.FAN_OUT


@pytest.mark.parametrize("derived", [
    # outside an aggregate DuckDB reads the SELECT's own alias, though c has a column n
    "(SELECT k, SUM(v) AS n, n / 2 AS total FROM f GROUP BY k)",
    "(SELECT k, SUM(v) AS n, n AS total FROM f GROUP BY k)",
    "(SELECT k, SUM(v) AS n, ABS(n) AS total FROM f GROUP BY k)",
    "(SELECT k, SUM(v) AS n, CASE WHEN n > 50 THEN 1 ELSE 0 END AS total FROM f GROUP BY k)",
    "(SELECT k, SUM(v) AS n, SUM(n) OVER () AS total FROM f GROUP BY k)",
    # and a plain GROUP BY item that is the alias groups by it
    "(SELECT k, id AS n, SUM(v) AS total FROM f GROUP BY k, n)",
])
def test_an_alias_read_outside_an_aggregate_is_the_derived_tables_own(derived):
    refusal = _on(LATERAL_PROFILE, f"SELECT SUM(d.total) FROM c JOIN {derived} d ON d.k = c.k")
    assert refusal is not None and refusal.code is RefusalCode.FAN_OUT


@pytest.mark.parametrize("sql", [
    # c is the CTE C to an engine folding names: one row per k, so nothing repeats d
    "WITH C AS (SELECT DISTINCT k FROM c) SELECT SUM(d.total) FROM c JOIN (SELECT k, SUM(v) AS total FROM f GROUP BY k) d "
    "ON d.k = c.k",
    # x was defined over the outer f(k, v): its id is none, so `id` is c's, though a nearer WITH redefines f
    "WITH f AS (SELECT k, v FROM f), x AS (SELECT * FROM f) SELECT SUM(y.t) FROM (WITH f AS (SELECT 1 AS dummy) "
    "SELECT SUM(d.total) AS t FROM c JOIN (SELECT k, SUM(v) AS total FROM x WHERE v = id * 10 GROUP BY k) d "
    "ON d.k = c.k) y",
    # an ORDER BY over a set-returning expression can remove rows, on the CTE body's parentheses or on its SELECT
    "WITH d AS ((SELECT DISTINCT k, v FROM f) ORDER BY UNNEST([])) SELECT SUM(c.id) FROM c LEFT JOIN d ON c.k = d.k",
    "WITH d AS (SELECT DISTINCT k, v FROM f ORDER BY UNNEST([])) SELECT SUM(c.id) FROM c LEFT JOIN d ON c.k = d.k",
    # a function sqlglot does not know could be one
    "WITH d AS (SELECT DISTINCT k, v FROM f ORDER BY my_rows(k)) SELECT SUM(c.id) FROM c LEFT JOIN d ON c.k = d.k",
])
def test_a_derived_table_whose_reading_the_query_does_not_fix_is_left_unread(sql):
    assert _on(LATERAL_PROFILE, sql) is None


def test_the_engine_that_runs_the_query_decides_whether_a_subquery_can_read_the_joining_row():
    sql = "SELECT SUM(d.total) FROM c JOIN (SELECT f.k, SUM(f.v) AS total FROM f WHERE f.id = c.id GROUP BY f.k) d ON d.k = c.k"
    visible, facts = {t: set(c) for t, c in LATERAL_PROFILE.items()}, _facts_of(LATERAL_PROFILE)
    ast = sqlglot.parse_one(sql, read="postgres")
    # written for Postgres, run on DuckDB: DuckDB runs it as an implicit lateral
    assert check_fanout(ast, visible, facts, dialect="postgres", target="duckdb") is None
    refusal = check_fanout(ast, visible, facts, dialect="duckdb", target="postgres")
    assert refusal is not None and refusal.code is RefusalCode.FAN_OUT  # Postgres runs no such subquery


@pytest.mark.parametrize("order", ["ORDER BY COUNT(*)", "ORDER BY ALL", "ORDER BY k + 1 DESC"])
def test_a_derived_select_ordered_by_a_key_that_removes_no_row_keeps_its_grain(order):
    refusal = _on(LATERAL_PROFILE, f"WITH d AS (SELECT k, SUM(v) AS total FROM f GROUP BY k {order}) "
                                   "SELECT SUM(d.total) FROM c JOIN d ON d.k = c.k")
    assert refusal is not None and refusal.code is RefusalCode.FAN_OUT


@pytest.mark.parametrize("sql", [
    # x reads the nearer f(g): flattened, it binds that same f
    "WITH f AS (SELECT 1 AS dummy) SELECT SUM(y.t) FROM (WITH f AS (SELECT gid AS k, cid AS v FROM g), "
    "x AS (SELECT * FROM f) SELECT SUM(d.total) AS t FROM c JOIN (SELECT k, SUM(v) AS total FROM x GROUP BY k) d "
    "ON d.k = c.k) y",
    # x reads the table f, the CTE f being written after it
    "WITH x AS (SELECT * FROM f), f AS (SELECT 1 AS dummy) SELECT SUM(d.total) FROM c "
    "JOIN (SELECT k, SUM(v) AS total FROM x GROUP BY k) d ON d.k = c.k",
    # a recursive r reading itself, an f reading a schema's f, an f reading its own nested WITH's f
    "WITH r AS (SELECT 1 AS dummy) SELECT SUM(y.t) FROM (WITH RECURSIVE r AS (SELECT k, v FROM f UNION ALL "
    "SELECT k, v + 100 FROM r WHERE v < 50) SELECT SUM(d.total) AS t FROM c JOIN (SELECT k, SUM(v) AS total FROM r "
    "GROUP BY k) d ON d.k = c.k) y",
    "WITH f AS (SELECT 1 AS dummy) SELECT SUM(y.t) FROM (WITH f AS (SELECT k, v FROM main.f) SELECT SUM(d.total) AS t "
    "FROM c JOIN (SELECT k, SUM(v) AS total FROM f GROUP BY k) d ON d.k = c.k) y",
    "WITH f AS (SELECT 1 AS dummy) SELECT SUM(y.t) FROM (WITH f AS (WITH f AS (SELECT gid AS k, cid AS v FROM g) "
    "SELECT * FROM f) SELECT SUM(d.total) AS t FROM c JOIN (SELECT k, SUM(v) AS total FROM f GROUP BY k) d "
    "ON d.k = c.k) y",
])
def test_a_cte_read_as_written_where_flattening_keeps_its_binding_keeps_its_grain(sql):
    refusal = _on(LATERAL_PROFILE, sql)
    assert refusal is not None and refusal.code is RefusalCode.FAN_OUT


def test_a_set_returning_sort_key_on_postgres_leaves_the_derived_table_unread():
    # On Postgres generate_series returns rows: `ORDER BY generate_series(1, 0)` can empty the table
    sql = ("SELECT SUM(c.id) FROM c LEFT JOIN ((SELECT DISTINCT k, v FROM f) "
           "ORDER BY generate_series(1, 0)) d ON c.k = d.k")
    visible, facts = {t: set(c) for t, c in LATERAL_PROFILE.items()}, _facts_of(LATERAL_PROFILE)
    assert check_fanout(sqlglot.parse_one(sql, read="postgres"), visible, facts, dialect="postgres") is None


NARROWED_PROFILE = {"c": {"k": (3, 3, 0), "amt": (3, 3, 0)}, "raw": {"k": (150, 3, 0), "g": (150, 50, 0), "v": (150, 150, 0)}}
PER_K_AND_G = "(SELECT k, g, MIN(v) AS m FROM raw GROUP BY k, g) d"


def test_an_asof_join_using_the_key_meets_one_row_of_a_derived_table_that_repeats_it():
    # An ASOF join gives each c row one match, though d holds each k fifty times
    assert _on(NARROWED_PROFILE, f"SELECT SUM(c.amt) FROM c ASOF JOIN {PER_K_AND_G} USING (k)") is None


def test_a_using_on_a_values_list_reads_the_derived_tables_other_column():
    # `USING (g)` holds d to the one g the VALUES lists, so to one row per k: a read of g no column in the query shows
    assert _on(NARROWED_PROFILE, f"SELECT SUM(c.amt) FROM c JOIN {PER_K_AND_G} ON c.k = d.k "
                                 "JOIN (VALUES (1)) x(g) USING (g)") is None


def test_the_same_derived_table_joined_plainly_repeats_each_row_it_meets():
    refusal = _on(NARROWED_PROFILE, f"SELECT SUM(c.amt) FROM c JOIN {PER_K_AND_G} ON c.k = d.k")
    assert refusal is not None and refusal.code is RefusalCode.FAN_OUT
