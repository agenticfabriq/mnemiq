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
    else. `gold_sql` is run as it is when the case is graded, so it is `Checked.gold`, never what was typed nor the plan
    with the engine's row limit. The correction itself is kept by `feedback.corrections`, in the file `like`, which a new
    file is made no more open than."""
    golden_path = os.path.realpath(golden_path)  # once: a link can be pointed elsewhere meanwhile
    with one_at_a_time(golden_path, like=like):  # its own turn: another deployment may keep its cases there
        golden = []
        if os.path.exists(golden_path):
            with open(golden_path, encoding="utf-8") as fh:
                golden = json.load(fh)
            if not isinstance(golden, list):
                raise ValueError("it holds no list of cases")
        mine = next((row for row in golden if isinstance(row, dict) and row.get("id") == case_id), None)
        if mine is None:
            case = EvaluationCase(id=case_id, question=question, gold_sql=gold_sql, answerable=True, db_id=source_id,
                                  tags=["feedback"])
            golden.append(case.model_dump(by_alias=True))
        elif mine.get("gold_sql") == gold_sql:
            return
        else:  # the same SQL, checked again and read another way
            mine["gold_sql"] = gold_sql
        write_whole(golden_path, golden, like=like)
