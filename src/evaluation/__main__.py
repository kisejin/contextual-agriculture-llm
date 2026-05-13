"""CLI for evaluation pipeline.

Subcommands:
  management   – fill management_task column
  identify     – fill identify_task column
  all          – run both sequentially
  aggregate    – compute per-model averages and write evaluation_summary.json

Examples:
  # Pass CSV directly (all rows):
  python -m src.evaluation all \\
      --data_path data/final_qa_5region_vn.csv \\
      --model "Qwen/Qwen3-VL-2B-Instruct"

  # Pass JSONL (only rows matching that model's idx prefix):
  python -m src.evaluation all \\
      --data_path data/single_turn_sonnet4_6.jsonl \\
      --model "Qwen/Qwen3-VL-2B-Instruct"

  # Aggregate and show scorecard:
  python -m src.evaluation aggregate \\
      --data_path data/final_qa_5region_vn.csv
"""

import argparse
import re
import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.evaluation.aggregate import aggregate_by_model, print_scorecard  # noqa: E402
from src.evaluation.common import (  # noqa: E402
    _DEFAULT_CONFIG,
    _DEFAULT_CSV,
    _DEFAULT_SUMMARY,
)
from src.evaluation.identify_task import run_identify_task  # noqa: E402
from src.evaluation.management_task import run_management_task  # noqa: E402


def _derive_idx_prefix(data_path: str) -> str:
    stem = Path(data_path).stem
    m = re.match(r"single_turn_(.+)", stem)
    model_name = m.group(1) if m else stem
    return f"{model_name}_idx_"


def _resolve_csv(args) -> Path:
    if args.csv_path:
        return Path(args.csv_path)
    dp = getattr(args, "data_path", None)
    if dp:
        p = Path(dp)
        # CSV passed directly as data_path
        if p.suffix.lower() == ".csv":
            return p
        # JSONL → sibling CSV
        return p.resolve().parent / "final_qa_5region_vn.csv"
    return _DEFAULT_CSV


def _resolve_idx_prefix(args) -> str | None:
    if args.idx_prefix:
        return args.idx_prefix
    dp = getattr(args, "data_path", None)
    if dp and Path(dp).suffix.lower() != ".csv":
        return _derive_idx_prefix(dp)
    return None  # CSV path → process all rows


def _add_shared_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--provider",
        default="vllm",
        choices=["openai", "azure", "vllm", "hf"],
        help="Model provider (default: vllm).",
    )
    parser.add_argument(
        "--model",
        default="Qwen/Qwen3-VL-2B-Instruct",
        help="Model name (default: Qwen/Qwen3-VL-2B-Instruct).",
    )
    parser.add_argument(
        "--csv_path",
        default=None,
        help=f"Path to CSV (default: {_DEFAULT_CSV}).",
    )
    parser.add_argument(
        "--data_path",
        default=None,
        help=(
            "Path to either: (a) a CSV file – used directly as the target "
            "CSV, processes all rows; or (b) a JSONL file – auto-derives "
            "csv_path (sibling final_qa_5region_vn.csv) and idx_prefix. "
            "Examples: data/final_qa_5region_vn.csv  OR  "
            "data/single_turn_sonnet4_6.jsonl"
        ),
    )
    parser.add_argument(
        "--config_path",
        default=str(_DEFAULT_CONFIG),
        help=f"Config yaml (default: {_DEFAULT_CONFIG}).",
    )
    parser.add_argument("--idx_prefix", default=None)
    parser.add_argument(
        "--data_size",
        type=int,
        default=-1,
        help="Number of rows to process. -1 means all (default: -1).",
    )
    parser.add_argument(
        "--save_every",
        type=int,
        default=10,
        help="Checkpoint-save every N rows (default: 10).",
    )
    parser.add_argument(
        "--dry_run",
        action="store_true",
        help="Build prompts only; no model calls, no saves.",
    )
    parser.add_argument(
        "--rerun_all",
        action="store_true",
        help="Recompute scores for all target rows, even if score columns already filled.",
    )


def _resolve_limit(args) -> int | None:
    n = getattr(args, "data_size", -1)
    return None if n is None or n < 0 else n


def _cmd_management(args) -> None:
    run_management_task(
        provider=args.provider,
        model_name=args.model,
        csv_path=_resolve_csv(args),
        config_path=Path(args.config_path),
        limit=_resolve_limit(args),
        idx_prefix=_resolve_idx_prefix(args),
        rerun_all=args.rerun_all,
        dry_run=args.dry_run,
        save_every=args.save_every,
    )


def _cmd_identify(args) -> None:
    run_identify_task(
        provider=args.provider,
        model_name=args.model,
        csv_path=_resolve_csv(args),
        config_path=Path(args.config_path),
        limit=_resolve_limit(args),
        idx_prefix=_resolve_idx_prefix(args),
        rerun_all=args.rerun_all,
        dry_run=args.dry_run,
        save_every=args.save_every,
    )


def _cmd_all(args) -> None:
    _cmd_management(args)
    _cmd_identify(args)
    _cmd_aggregate(args)


def _cmd_aggregate(args) -> None:
    aggregate_by_model(
        csv_path=_resolve_csv(args),
        summary_path=Path(
            getattr(args, "summary_path", None) or _DEFAULT_SUMMARY
        ),
    )


def _cmd_scorecard(args) -> None:
    import json
    summary_path = Path(
        getattr(args, "summary_path", None) or _DEFAULT_SUMMARY
    )
    if not summary_path.exists():
        print(f"Summary file not found: {summary_path}")
        print("Run `aggregate` first to generate it.")
        return
    with open(summary_path, encoding="utf-8") as f:
        summary = json.load(f)
    print_scorecard(summary)


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="python -m src.evaluation",
        description="Evaluation pipeline for Management and Identify tasks.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # ── management ─────────────────────────────────────────────────────────────
    p_mgmt = sub.add_parser("management", help="Score management_task column.")
    _add_shared_args(p_mgmt)
    p_mgmt.set_defaults(func=_cmd_management)

    # ── identify ───────────────────────────────────────────────────────────────
    p_ident = sub.add_parser("identify", help="Score identify_task column.")
    _add_shared_args(p_ident)
    p_ident.set_defaults(func=_cmd_identify)

    # ── all ────────────────────────────────────────────────────────────────────
    p_all = sub.add_parser("all", help="Run management then identify.")
    _add_shared_args(p_all)
    p_all.set_defaults(func=_cmd_all)

    # ── aggregate ──────────────────────────────────────────────────────────────
    p_agg = sub.add_parser(
        "aggregate", help="Compute per-model averages."
    )
    p_agg.add_argument("--csv_path", default=None)
    p_agg.add_argument("--data_path", default=None)

    p_agg.add_argument("--idx_prefix", default=None)
    p_agg.add_argument("--model", default=None, help="Ignored for aggregation; accepted for CLI consistency.")
    p_agg.add_argument(
        "--summary_path",
        default=str(_DEFAULT_SUMMARY),
        help=f"Output JSON (default: {_DEFAULT_SUMMARY}).",
    )
    p_agg.set_defaults(func=_cmd_aggregate)

    # ── scorecard ──────────────────────────────────────────────────────────────
    p_sc = sub.add_parser(
        "scorecard",
        help="Print FINAL SCORECARD from existing summary JSON.",
    )
    p_sc.add_argument(
        "--summary_path",
        default=str(_DEFAULT_SUMMARY),
        help=f"Summary JSON (default: {_DEFAULT_SUMMARY}).",
    )
    p_sc.set_defaults(func=_cmd_scorecard)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
