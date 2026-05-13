"""Management Task evaluation: score 3 answer variants on 4-criteria rubric."""

from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from alive_progress import alive_bar

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from prompt_templates.agriculture_eval_score import Score, get_prompt_eng  # noqa: E402

from .common import (  # noqa: E402
    VARIANT_COLS,
    VARIANT_Q_MAP,
    build_judge_handler,
    extract_answer_from_response,
    load_csv,
    parse_json_cell,
    row_cell_empty,
    save_csv_atomic,
)

TZ = ZoneInfo("Asia/Ho_Chi_Minh")
OUTPUT_COL = "management_task"

MGMT_WEIGHTS = {
    "accuracy": 2,
    "relevance": 1,
    "completeness": 1,
    "parsimony": 1,
}
MGMT_DENOM = 5  # normalized weighted average denominator: 2+1+1+1


def _compute_mgmt_avg(scores: dict) -> float:
    weighted_sum = sum(MGMT_WEIGHTS.get(k, 0) * v for k, v in scores.items())
    return weighted_sum / MGMT_DENOM


def _score_variant(
    judge,
    question: str,
    model_response_str: str,
    gold_answer: str,
    dry_run: bool = False,
) -> dict:
    """Score one variant; return dict with accuracy/relevance/completeness/parsimony/avg."""
    if not model_response_str.strip():
        return {"error": "empty_response"}

    model_answer_text = extract_answer_from_response(model_response_str)

    if dry_run:
        return {
            "accuracy": 0,
            "relevance": 0,
            "completeness": 0,
            "parsimony": 0,
            "avg": 0,
            "_dry_run": True,
        }

    prompt_data = get_prompt_eng(
        question=question,
        label=model_answer_text,
        model_answer=gold_answer,
    )
    try:
        res = judge.generate_response(prompt_data["message"])
        print("========================")
        print(res)
        print(res.get("response", {}))
        print("========================")
        parsed = parse_json_cell(res.get("response", {}) or "")
        if not isinstance(parsed, dict):
            return {"error": f"bad_response: {res.get('response', '')[:120]}"}
        scores = {
            k: parsed.get(k, 0)
            for k in ("accuracy", "relevance", "completeness", "parsimony")
        }
        scores["avg"] = _compute_mgmt_avg(scores)
        return scores
    except Exception as exc:  # noqa: BLE001
        print("2")
        print(f"error: {exc} - {str(exc)}")
        # return {"error": str(exc)}
        return {
            "accuracy": 0,
            "relevance": 0,
            "completeness": 0,
            "parsimony": 0,
            "avg": 0,
            "error": str(exc),
        }


def run_management_task(
    provider: str,
    model_name: str,
    csv_path: Path,
    config_path: Path,
    limit: int | None = None,
    idx_prefix: str | None = None,
    rerun_all: bool = False,
    dry_run: bool = False,
    save_every: int = 10,
) -> None:
    """Fill `management_task` column; rerun_all re-scores all target rows."""
    df = load_csv(csv_path, extra_cols=[OUTPUT_COL])

    if rerun_all:
        mask = df["idx"].notna()
    else:
        mask = df.apply(lambda r: row_cell_empty(r, OUTPUT_COL), axis=1)
    if idx_prefix:
        mask &= df["idx"].str.startswith(idx_prefix)

    todo_idx = df.index[mask].tolist()
    total = len(todo_idx)

    if total == 0:
        print("[management] No new rows to process.")
        return

    if rerun_all:
        print(f"[management] Found {total} row(s) to re-score.")
    else:
        print(f"[management] Found {total} new row(s).")
    if dry_run:
        print("[management] DRY RUN – no model calls, no saves.")

    judge = None if dry_run else build_judge_handler(
        provider, model_name, config_path=config_path,
        structured_output=Score,
    )

    cap = min(total, limit) if limit is not None else total
    target = todo_idx[:cap]
    processed = 0
    global_step = 0

    with alive_bar(
        len(target), title="Eval management", bar="smooth", spinner="waves"
    ) as bar:
        for df_idx in target:
            row = df.loc[df_idx]
            gold_answer = str(row.get("answer", "") or "")
            result: dict = {}

            for col in VARIANT_COLS:
                q_col = VARIANT_Q_MAP[col]
                question = str(row.get(q_col, "") or "")
                response_str = str(row.get(col, "") or "")

                if not response_str.strip():
                    result[col] = None
                    continue

                result[col] = _score_variant(
                    judge, question, response_str, gold_answer, dry_run
                )

            if not dry_run:
                df.at[df_idx, OUTPUT_COL] = json.dumps(
                    result, ensure_ascii=False
                )
                processed += 1
                if processed % save_every == 0:
                    save_csv_atomic(df, csv_path)
            else:
                processed += 1

            global_step += 1
            bar.text = (
                f"Time: {datetime.now(TZ).strftime('%B %d, %Y - %H:%M:%S')} |"
                f" Step {global_step}"
            )
            bar()

    if not dry_run and processed % save_every != 0:
        save_csv_atomic(df, csv_path)

    print(f"[management] Done. Processed {processed} row(s).")
