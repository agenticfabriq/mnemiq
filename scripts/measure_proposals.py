#!/usr/bin/env python3
"""Answer a question set without and with a batch of records, and write the results file.

The "without" arm reads a records service's certified records (its open feed); the "with" arm reads
its measurement feed, which serves the same records plus a batch it would certify. The source is
enriched once and each arm is a copy of that store with its feed's records laid on it, so the arms
differ by the batch alone (`mnemiq.eval.measurement`). Kept as a script, as `part2_ablation.py` is: it
is an experiment driver, not product behaviour.

Usage:
    measure_proposals.py --questions <cases.jsonl> --without-url <url> --with-url <url> \\
        --store-dir <dir> --out <results.json> [--repeats 3] [--authz <path>]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mnemiq.config import ManifestError, Settings, shown_url_setting
from mnemiq.contract import EvaluationCase
from mnemiq.eval.measurement import run_measurement


def load_cases(path: Path) -> list[EvaluationCase]:
    """One evaluation case a line; an id asked twice is refused, as the results would merge them."""
    cases = [EvaluationCase.model_validate(json.loads(line))
             for line in path.read_text().splitlines() if line.strip()]
    ids = [case.id for case in cases]
    if len(set(ids)) != len(ids):
        raise SystemExit(f"{path}: a question id appears twice")
    return cases


def main() -> int:
    """`_main`, with a sources manifest the engine cannot read refused in a sentence and exit code 2."""
    try:
        return _main()
    except ManifestError as exc:
        print(f"{Path(__file__).stem}: the sources manifest is refused: {exc}", file=sys.stderr)
        return 2


def _main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--questions", required=True, type=Path, help="evaluation cases, one JSON object a line")
    parser.add_argument("--without-url", required=True, help="the certified records feed")
    parser.add_argument("--with-url", required=True, help="the measurement feed: certified records plus the batch")
    parser.add_argument("--store-dir", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path, help="write the results file here")
    parser.add_argument("--repeats", type=int, default=3, help="answers per question per arm")
    parser.add_argument("--authz", default=None,
                        help="the access policy every answer is asked under (default: MNEMIQ_AUTHZ_PATH)")
    args = parser.parse_args()

    cases = load_cases(args.questions)
    base = Settings.from_env()
    print(f"questions: {len(cases)} from {args.questions}", flush=True)
    print(f"without:   {shown_url_setting(args.without_url)}", flush=True)
    print(f"with:      {shown_url_setting(args.with_url)}", flush=True)
    print(f"repeats:   {args.repeats}", flush=True)
    run = run_measurement(
        base, cases, store_dir=args.store_dir, without_url=args.without_url, with_url=args.with_url,
        authz_path=args.authz or base.authz_path or "", repeats=args.repeats,
        questions_sha256=hashlib.sha256(args.questions.read_bytes()).hexdigest(),
    )
    args.out.write_text(json.dumps(run.to_json(), indent=2) + "\n")
    print(f"wrote {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
