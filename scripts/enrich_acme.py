"""Enrich the ACME source end to end (structural + semantic) and persist the snapshot, by running `mnemiq enrich`.

The command is the one way a snapshot and its values are saved: it lays the certified records over the snapshot before
it harvests values (a column they mark sensitive keeps its values out of the index), refuses a source read as unreadable
or empty rather than replace the last snapshot and its values, and bounds each statement it runs. This script names the
source from `MNEMIQ_PG_DSN` and hands it to the command, so none of that is repeated here.
"""

from __future__ import annotations

import sys

import mnemiq.cli
from mnemiq.config import Settings


def main() -> int:
    if not Settings.from_env().pg_dsn:
        print("set MNEMIQ_PG_DSN", file=sys.stderr)
        return 1
    return mnemiq.cli.main(["enrich"])


if __name__ == "__main__":
    raise SystemExit(main())
