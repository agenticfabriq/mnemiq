"""The garbage collector runs between tests, never inside one (`pytest_runtest_call` in tests/conftest.py)."""
from __future__ import annotations

import gc

import pytest

from tests import conftest


@pytest.fixture
def collected_around():
    assert gc.isenabled(), "off before the test: nothing would collect during the run"
    yield
    assert gc.isenabled(), "left off by the test before"


def test_the_collector_is_off_while_a_test_runs_and_on_around_it(collected_around):
    assert not gc.isenabled()


def test_a_test_that_fails_leaves_the_collector_as_it_was():
    gc.enable()
    call = conftest.pytest_runtest_call()
    next(call)
    assert not gc.isenabled()
    with pytest.raises(ValueError):
        call.throw(ValueError())
    assert gc.isenabled()


def test_a_run_whose_collector_is_off_stays_that_way():
    call = conftest.pytest_runtest_call()
    next(call)
    with pytest.raises(StopIteration):
        call.send(None)
    assert not gc.isenabled()
