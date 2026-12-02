"""The PostgreSQL server the filtered-write tests run their PostgreSQL cases on.

MNEMIQ_TEST_PG_KEYS_DSN names it, as for the declared-key tests, and the same CI job sets it. Without it those cases
skip, naming it, or fail where MNEMIQ_TEST_PG_KEYS_REQUIRED is `1`, as in that job, so it cannot pass by skipping them;
a switch set to anything but `1` or `0` fails too, rather than reading as unset.
"""
from __future__ import annotations

import os

import pytest

DSN_VARIABLE = "MNEMIQ_TEST_PG_KEYS_DSN"
REQUIRED_VARIABLE = "MNEMIQ_TEST_PG_KEYS_REQUIRED"


def server_dsn() -> str:
    """The server's DSN; else a skip, or a failure where the switch says the cases must run."""
    required = os.environ.get(REQUIRED_VARIABLE, "").strip()
    if required not in ("", "0", "1"):
        pytest.fail(f"{REQUIRED_VARIABLE} is {required!r}: set it to 1 to make these cases fail rather than skip "
                    f"without {DSN_VARIABLE}, or to 0 or nothing to let them skip", pytrace=False)
    dsn = os.environ.get(DSN_VARIABLE, "").strip()
    if not dsn:
        reason = f"{DSN_VARIABLE} is not set: the PostgreSQL cases need a server"
        if required == "1":
            pytest.fail(f"{reason}, and {REQUIRED_VARIABLE}=1 says they must run here, not skip", pytrace=False)
        pytest.skip(reason)
    return dsn
