from __future__ import annotations

import hashlib
import json
import os

from mnemiq.contract import EvaluationCase


def case_id(question: str, sql: str, source_id: str) -> str:
    """One id for a correction and the eval case kept with it, so a case can be graded without its own correction."""
    return "fb-" + hashlib.sha256(f"{source_id}\x00{question}\x00{sql}".encode()).hexdigest()[:12]


def capture_fix(question: str, sql: str, source_id: str, golden_path: str) -> str:
    """Keeps a fixed failure as an eval case, which `mnemiq eval --golden` asks again: this function writes that and
    nothing else. The correction itself is kept by `feedback.corrections`. Idempotent on the derived id."""
    cid = case_id(question, sql, source_id)
    golden = []
    if os.path.exists(golden_path):
        with open(golden_path, encoding="utf-8") as fh:
            golden = json.load(fh)
    if not any(row.get("id") == cid for row in golden):
        case = EvaluationCase(id=cid, question=question, gold_sql=sql, answerable=True, db_id=source_id, tags=["feedback"])
        os.makedirs(os.path.dirname(golden_path) or ".", exist_ok=True)
        with open(golden_path, "w", encoding="utf-8") as fh:
            json.dump([*golden, case.model_dump(by_alias=True)], fh, indent=2, ensure_ascii=False)
    return cid
