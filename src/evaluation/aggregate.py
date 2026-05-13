"""Aggregate evaluation scores per model (by idx prefix) and display scorecard."""

# flake8: noqa: E501
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from prompt_templates.identify_eval_score import IDENTIFY_WEIGHTS  # noqa: E402

from .common import (  # noqa: E402
    _DEFAULT_SUMMARY,
    VARIANT_COLS,
    extract_model_from_idx,
    load_csv,
    parse_json_cell,
)

_MGMT_KEYS = ["accuracy", "relevance", "completeness", "parsimony", "avg"]
_IDENT_KEYS = list(IDENTIFY_WEIGHTS.keys()) + ["avg"]

# ── scorecard constants ────────────────────────────────────────────────────────

_WIDTH = 78
_BAR_WIDTH = 28
_LABEL_W = 17
_MGMT_MAX = 4.0
_IDENT_MAX = 1.0

_MGMT_CRITERIA: list[tuple[str, str, float]] = [
    ("Accuracy",       "accuracy",     4.0),
    ("Relevance",      "relevance",    4.0),
    ("Completeness",   "completeness", 4.0),
    ("Parsimony",      "parsimony",    4.0),
    ("Avg (weighted)", "avg",          4.0),
]

_IDENT_CRITERIA: list[tuple[str, str, float]] = [
    ("Correct struct", "correct_structure", 1.0),
    ("Intent",         "acc_intent",        1.0),
    ("Region",         "acc_region",        1.0),
    ("Season",         "acc_season",        1.0),
    ("Problem",        "acc_problem",       1.0),
    ("Plant name",     "acc_plant_name",    1.0),
    ("Key action",     "acc_key_action",    1.0),
    ("Time frame",     "acc_time_frame",    1.0),
    ("Avg (weighted)", "avg",               1.0),
]

_VARIANT_SHORT = {
    "context__q_with_context":      "ctx + q_with_ctx",
    "nocontext__q_with_context":    "noctx + q_with_ctx",
    "nocontext__q_without_context": "noctx + q_without_ctx",
}

# ── scorecard helpers ──────────────────────────────────────────────────────────


def _bar(value: float | None, max_val: float, width: int = _BAR_WIDTH) -> str:
    if value is None:
        return "░" * width
    ratio = max(0.0, min(1.0, value / max_val))
    filled = round(ratio * width)
    return "█" * filled + "░" * (width - filled)


def _fmt(value: float | None, max_val: float) -> str:
    if value is None:
        return "N/A"
    if max_val <= 1.0:
        return f"{value:.2f}/{max_val:.1f}"
    if max_val <= 4.0:
        return f"{value:.1f}/{max_val:.0f}"
    return f"{value:.1f}/{max_val:.0f}"


def _divider(char: str = "=") -> None:
    print(char * _WIDTH)


def _print_model_section(model: str, tasks: dict) -> None:
    """Print full scorecard section for one model."""
    _divider("=")
    print(f"  MODEL: {model}")
    _divider("=")

    for task_name, task_label, criteria in [
        ("management_task", "Management Task  (accuracy 0-4 | avg 0-4)", _MGMT_CRITERIA),
        ("identify_task",   "Identify Task    (all metrics 0-1)",          _IDENT_CRITERIA),
    ]:
        task_data = tasks.get(task_name, {})
        print(f"\n  ┌─ {task_label}")
        print(f"  │")

        for variant in VARIANT_COLS:
            vdata = task_data.get(variant) or {}
            variant_label = _VARIANT_SHORT.get(variant, variant)

            print(f"  ├── [{variant_label}]")
            for label, key, max_val in criteria:
                val = vdata.get(key)
                bar = _bar(val, max_val)
                fmt = _fmt(val, max_val)
                prefix = "  │   └─ " if key == "avg" else "  │   ├─ "
                print(f"{prefix}{label:<{_LABEL_W}} {bar}  {fmt}")
            print("  │")

        print()


def _print_overall(summary: dict) -> None:
    _divider("=")
    print("  OVERALL RANKING  (mean avg across all 3 variants, sorted best → worst)")
    _divider("-")

    col_w = 18
    bar_pad = " " * _BAR_WIDTH
    print(
        f"  {'Model':<{col_w}}  {'Mgmt avg':>9}  {bar_pad}"
        f"  {'Ident avg':>9}  {bar_pad}"
    )
    _divider("-")

    rows: list[tuple[str, float | None, float | None]] = []
    for model, tasks in summary.items():
        def _mean_avgs(task_key: str) -> float | None:
            vals: list[float] = []
            for v in tasks.get(task_key, {}).values():
                if not isinstance(v, dict):
                    continue
                score = _safe_float(v.get("avg"))
                if score is not None:
                    vals.append(score)
            return sum(vals) / len(vals) if vals else None

        rows.append((model, _mean_avgs("management_task"), _mean_avgs("identify_task")))

    rows.sort(key=lambda r: (r[1] or -1, r[2] or -1), reverse=True)

    for rank, (model, mgmt, ident) in enumerate(rows, 1):
        mgmt_str = f"{mgmt:.2f}/{_MGMT_MAX:.0f}" if mgmt is not None else "N/A"
        ident_str = f"{ident:.3f}/{_IDENT_MAX:.1f}" if ident is not None else "N/A"
        print(
            f"  {rank}. {model:<{col_w - 3}}  {mgmt_str:>9}  {_bar(mgmt, _MGMT_MAX)}"
            f"  {ident_str:>9}  {_bar(ident, _IDENT_MAX)}"
        )

    _divider("=")
    print()


def print_scorecard(summary: dict) -> None:
    """Print FINAL SCORECARD – one section per model, then overall ranking."""
    if not summary:
        print("\n(No evaluation data to display.)\n")
        return

    print()
    _divider("=")
    print("  FINAL SCORECARD")
    _divider("=")
    print()

    for model, tasks in summary.items():
        _print_model_section(model, tasks)

    _print_overall(summary)


# ── aggregation ───────────────────────────────────────────────────────────────


def _safe_float(val) -> float | None:
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


def _mean(values: list[float]) -> float | None:
    valid = [v for v in values if v is not None]
    return sum(valid) / len(valid) if valid else None


def aggregate_by_model(
    csv_path: Path,
    summary_path: Path = _DEFAULT_SUMMARY,
) -> dict:
    """
    Read management_task + identify_task columns, group rows by model name
    (extracted from idx), compute per-variant per-criterion means.

    Returns summary dict and writes to summary_path.
    """
    df = load_csv(csv_path, extra_cols=["management_task", "identify_task"])

    # accumulators: model → task → variant → criterion → [values]
    acc: dict = defaultdict(
        lambda: {
            "management_task": defaultdict(lambda: defaultdict(list)),
            "identify_task": defaultdict(lambda: defaultdict(list)),
        }
    )

    for _, row in df.iterrows():
        idx = str(row.get("idx", "") or "")
        if not idx:
            continue
        model = extract_model_from_idx(idx)

        # --- management ---
        mgmt_cell = parse_json_cell(str(row.get("management_task", "") or ""))
        if isinstance(mgmt_cell, dict):
            for variant in VARIANT_COLS:
                v_data = mgmt_cell.get(variant)
                if not isinstance(v_data, dict) or "error" in v_data:
                    continue
                for k in _MGMT_KEYS:
                    val = _safe_float(v_data.get(k))
                    if val is not None:
                        acc[model]["management_task"][variant][k].append(val)

        # --- identify ---
        ident_cell = parse_json_cell(str(row.get("identify_task", "") or ""))
        if isinstance(ident_cell, dict):
            for variant in VARIANT_COLS:
                v_data = ident_cell.get(variant)
                if not isinstance(v_data, dict) or "error" in v_data:
                    continue
                for k in _IDENT_KEYS:
                    val = _safe_float(v_data.get(k))
                    if val is not None:
                        acc[model]["identify_task"][variant][k].append(val)

    # compute means
    summary: dict = {}
    for model, tasks in acc.items():
        summary[model] = {}
        for task_name, variants in tasks.items():
            summary[model][task_name] = {}
            for variant, criteria in variants.items():
                summary[model][task_name][variant] = {
                    k: _mean(vals) for k, vals in criteria.items()
                }

    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(
        f"[aggregate] Summary written to {summary_path} "
        f"({len(summary)} model(s))."
    )
    print_scorecard(summary)
    return summary
