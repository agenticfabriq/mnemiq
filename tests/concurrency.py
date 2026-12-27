"""What the tests of calls made side by side share: a call on a thread of its own, a statement held in flight, and many
calls from many threads at once.

A statement is held in flight by reading a named pipe, which DuckDB waits on until the test writes it: the test knows
the statement is running because it could open the pipe, with no timing to guess at.
"""

from __future__ import annotations

import errno
import os
import threading
import time
import uuid
from collections.abc import Callable
from pathlib import Path

import pytest

HELD_ROW = 41

needs_fifo = pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="holds a statement on a named pipe")


class Call:
    """`work()` on a thread of its own: what it returned, or what it raised."""

    def __init__(self, work: Callable[[], object]) -> None:
        self.value: object = None
        self.raised: BaseException | None = None
        self._thread = threading.Thread(target=self._run, args=(work,), daemon=True)
        self._thread.start()

    def _run(self, work) -> None:
        try:
            self.value = work()
        except BaseException as exc:  # noqa: BLE001 -- reported to the test, which asserts on it
            self.raised = exc

    def join(self, timeout_s: float) -> bool:
        """Whether it finished within `timeout_s`."""
        self._thread.join(timeout_s)
        return not self._thread.is_alive()


class Held:
    """A statement held in flight on `run`: it reads a named pipe, and DuckDB waits there until `release` writes one
    row to it. Entered once the statement has opened the pipe, so it is running. `around` puts the pipe's read inside
    a statement of the caller's, `{held}` marking where."""

    def __init__(self, directory: Path, run: Callable[[str], object], around: str = "{held}") -> None:
        self._pipe = directory / f"held-{uuid.uuid4().hex[:8]}"
        os.mkfifo(self._pipe)
        # Its columns given and nothing detected, so DuckDB opens the pipe only to run the read, never to plan it: a
        # statement on an attached PostgreSQL source is planned before it is sent
        # (`mnemiq.adapters.duckdb.check_projections`), and a read that sniffed its file would read the pipe then.
        held = (f"SELECT v FROM read_csv('{self._pipe}', columns = {{'v': 'INTEGER'}}, header = false, "
                "auto_detect = false)")
        self._run, self._sql, self._fd = run, around.format(held=held), None
        self.call: Call | None = None

    def __enter__(self) -> Held:
        self.call = Call(lambda: self._run(self._sql))
        deadline = time.monotonic() + 30
        while self._fd is None:  # a writer opens only once the statement is reading
            try:
                self._fd = os.open(self._pipe, os.O_WRONLY | os.O_NONBLOCK)
            except OSError as exc:
                if exc.errno != errno.ENXIO or self.call.join(0) or time.monotonic() > deadline:
                    raise AssertionError(f"the held statement never read its pipe: {self.call.raised!r}") from exc
                time.sleep(0.005)
        return self

    def release(self) -> Call:
        """Write the statement its row and wait for it to answer."""
        if self._fd is not None:
            os.write(self._fd, f"{HELD_ROW}\n".encode())
            os.close(self._fd)
            self._fd = None
        assert self.call is not None and self.call.join(60), "the held statement did not answer once released"
        return self.call

    def __exit__(self, *exc) -> None:
        self.release()


def hammer(threads: int, rounds: int, call: Callable[[int, int], bool]) -> tuple[int, int, int]:
    """`call(thread, round)` on `threads` threads at once, `rounds` times each: how many answers differed from the one
    the call gives alone, how many raised, and how many calls ran."""
    differed, raised, ran = [0], [0], [0]
    lock = threading.Lock()
    start = threading.Barrier(threads)

    def work(i: int) -> None:
        start.wait()
        for k in range(rounds):
            try:
                same = call(i, k)
            except Exception:  # noqa: BLE001 -- counted: an error is a failed call
                with lock:
                    raised[0] += 1
            else:
                with lock:
                    differed[0] += 0 if same else 1
            with lock:
                ran[0] += 1

    workers = [threading.Thread(target=work, args=(i,)) for i in range(threads)]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join()
    return differed[0], raised[0], ran[0]


def answered_while_busy(calls: dict[str, Callable[[], object]], expected: dict[str, object]) -> None:
    """Run `calls` side by side, each on a thread of its own, while the caller holds a statement in flight on a shared
    connection: every one answers within 20 s, without raising, and as `expected` says it answers alone."""
    answered = {name: Call(call) for name, call in calls.items()}
    waited = sorted(name for name, call in answered.items() if not call.join(20))
    assert waited == [], f"these waited on the busy connection: {waited}"
    assert {name: call.raised for name, call in answered.items() if call.raised is not None} == {}
    assert {name: call.value for name, call in answered.items()} == expected
