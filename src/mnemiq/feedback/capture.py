from __future__ import annotations

import hashlib
import json
import os

from mnemiq.contract import EvaluationCase
from mnemiq.feedback.corrections import one_at_a_time, write_whole


def case_id(question: str, sql: str, source_id: str) -> str:
    """One id for a correction and the eval case kept with it, so a case can be graded without its own correction."""
    return "fb-" + hashlib.sha256(f"{source_id}\x00{question}\x00{sql}".encode()).hexdigest()[:12]


def capture_fix(case_id: str, question: str, gold_sql: str, source_id: str, golden_path: str, *,
                like: str | None = None) -> None:
    """Keeps a fixed failure as an eval case in the file at `golden_path`, once: this function writes that and nothing
    else. `gold_sql` is run as it is when the case is graded, so it is the statement that was checked. The correction
    itself is kept by `feedback.corrections`, in the file `like`, which a new file is made no more open than."""
    with one_at_a_time(golden_path):  # its own turn: another deployment may keep its cases there
        golden = []
        if os.path.exists(golden_path):
            with open(golden_path, encoding="utf-8") as fh:
                golden = json.load(fh)
            if not isinstance(golden, list):
                raise ValueError("it holds no list of cases")
        if any(isinstance(row, dict) and row.get("id") == case_id for row in golden):
            return
        case = EvaluationCase(id=case_id, question=question, gold_sql=gold_sql, answerable=True, db_id=source_id,
                              tags=["feedback"])
        write_whole(golden_path, [*golden, case.model_dump(by_alias=True)], like=like)
