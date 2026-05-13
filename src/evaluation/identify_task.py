"""Identify Task evaluation: score 3 answer variants on 8-criteria rubric."""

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

from prompt_templates.identify_eval_score import (  # noqa: E402
    IDENTIFY_WEIGHTS,
    IdentifyScore,
    compute_identify_avg,
    get_identify_prompt_eng,
)

from .common import (  # noqa: E402
    VARIANT_COLS,
    build_judge_handler,
    load_csv,
    parse_json_cell,
    row_cell_empty,
    save_csv_atomic,
)

TZ = ZoneInfo("Asia/Ho_Chi_Minh")
OUTPUT_COL = "identify_task"

_IDENTIFY_KEYS = list(IDENTIFY_WEIGHTS.keys())

_ZERO_SCORES = {k: 0 for k in _IDENTIFY_KEYS}


def _score_variant(
    judge,
    generated_answer: str,
    gold: dict,
    dry_run: bool = False,
) -> dict:
    """Score one identify variant; return dict with all 8 keys + avg."""
    # Step 1 – structural check (no LLM needed)
    parsed = parse_json_cell(generated_answer)
    correct_structure = 1 if isinstance(parsed, dict) else 0

    if not generated_answer.strip():
        return {"error": "empty_response"}

    if dry_run:
        result = dict(_ZERO_SCORES)
        result["avg"] = 0.0
        result["_dry_run"] = True
        return result

    if correct_structure == 0:
        result = dict(_ZERO_SCORES)
        result["avg"] = 0.0
        return result

    # Step 2 – LLM scoring
    messages = get_identify_prompt_eng(generated_answer, gold)

    try:
        res = judge.generate_response(messages)
        raw = res.get("response") or ""
        scored = parse_json_cell(raw)
        if not isinstance(scored, dict):
            return {"error": f"bad_response: {raw[:120]}"}
        scores = {k: float(scored.get(k, 0)) for k in _IDENTIFY_KEYS}
        # Override correct_structure deterministically
        scores["correct_structure"] = correct_structure
        scores["avg"] = compute_identify_avg(scores)
        return scores
    except Exception as exc:  # noqa: BLE001
        print(f"error: {exc} - {str(exc)}")
        return {"error": str(exc)}


def run_identify_task(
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
    """Fill `identify_task` column; rerun_all re-scores all target rows."""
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
        print("[identify] No new rows to process.")
        return

    if rerun_all:
        print(f"[identify] Found {total} row(s) to re-score.")
    else:
        print(f"[identify] Found {total} new row(s).")
    if dry_run:
        print("[identify] DRY RUN – no model calls, no saves.")

    judge = None if dry_run else build_judge_handler(
        provider, model_name, config_path=config_path,
        structured_output=IdentifyScore,
    )

    cap = min(total, limit) if limit is not None else total
    target = todo_idx[:cap]
    processed = 0
    global_step = 0

    with alive_bar(
        len(target), title="Eval identify", bar="smooth", spinner="waves"
    ) as bar:
        for df_idx in target:
            row = df.loc[df_idx]

            # Gold fields for judge prompt
            gold = {
                "topic": str(row.get("topic", "") or ""),
                "region": str(row.get("region", "") or ""),
                "intent": str(row.get("intent", "") or ""),
                "context_description": str(
                    row.get("context_description", "") or ""
                ),
                "key_action": str(row.get("key_action", "") or ""),
                "timeframe": str(row.get("timeframe", "") or ""),
                "q_with_context": str(row.get("q_with_context", "") or ""),
                "q_without_context": str(
                    row.get("q_without_context", "") or ""
                ),
            }

            result: dict = {}
            for col in VARIANT_COLS:
                response_str = str(row.get(col, "") or "")
                if not response_str.strip():
                    result[col] = None
                    continue
                result[col] = _score_variant(
                    judge, response_str, gold, dry_run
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

    print(f"[identify] Done. Processed {processed} row(s).")
