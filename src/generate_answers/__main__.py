import argparse
from pathlib import Path

from .generate import (
    _DEFAULT_CONFIG,
    _DEFAULT_CSV,
    PROMPT_APPROACHES,
    derive_idx_prefix_from_data_path,
    generate_answers,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Fill context__q_with_context / nocontext__q_with_context / "
            "nocontext__q_without_context columns for new rows only in "
            "final_qa_5region_vn.csv."
        )
    )
    parser.add_argument(
        "--provider",
        required=True,
        choices=["openai", "azure", "vllm", "hf"],
        help="Model provider.",
    )
    parser.add_argument(
        "--model",
        required=True,
        help="Model name or path, e.g. gpt-4.1 or Qwen/Qwen3-VL-2B-Instruct.",
    )
    parser.add_argument(
        "--csv_path",
        default=None,
        help=f"Path to CSV file (default: {_DEFAULT_CSV}).",
    )
    parser.add_argument(
        "--data_path",
        default=None,
        help=(
            "Path to source JSONL (single_turn_<model>.jsonl). "
            "If provided: auto-set idx_prefix from model name and "
            "default csv_path to sibling final_qa_5region_vn.csv."
        ),
    )
    parser.add_argument(
        "--config_path",
        default=str(_DEFAULT_CONFIG),
        help=f"Path to config.yaml (default: {_DEFAULT_CONFIG}).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Max new rows to process (useful for testing).",
    )
    parser.add_argument(
        "--idx_prefix",
        default=None,
        help=(
            "Only process rows whose idx starts with this string, "
            "e.g. sonnet4_6_idx_."
        ),
    )
    parser.add_argument(
        "--prompt_approach",
        default="baseline",
        choices=PROMPT_APPROACHES,
        help=(
            "Prompt strategy to use for generation. "
            "'baseline' (default) uses the original two prompts and writes to "
            "the original column names. All other approaches write to prefixed "
            "columns, e.g. 'cot' writes to cot__context__q_with_context etc. "
            f"Available: {', '.join(PROMPT_APPROACHES)}."
        ),
    )
    parser.add_argument(
        "--dry_run",
        action="store_true",
        help="Print prompts without calling the model or modifying the CSV.",
    )
    parser.add_argument(
        "--save_every",
        type=int,
        default=10,
        help="Checkpoint-save the CSV every N rows (default: 10).",
    )
    parser.add_argument(
        "--rerun_all",
        action="store_true",
        help=(
            "Overwrite ALL rows (or all rows matching --idx_prefix), "
            "even if the output columns already contain values. "
            "By default only empty rows are processed."
        ),
    )

    args = parser.parse_args()
    csv_path = args.csv_path
    idx_prefix = args.idx_prefix
    if args.data_path:
        inferred_prefix = derive_idx_prefix_from_data_path(args.data_path)
        idx_prefix = idx_prefix or inferred_prefix
        csv_path = csv_path or str(
            (Path(args.data_path).resolve().parent / "final_qa_5region_vn.csv")
        )
    else:
        csv_path = csv_path or str(_DEFAULT_CSV)

    generate_answers(
        provider=args.provider,
        model_name=args.model,
        csv_path=csv_path,
        config_path=args.config_path,
        limit=args.limit,
        idx_prefix=idx_prefix,
        dry_run=args.dry_run,
        save_every=args.save_every,
        prompt_approach=args.prompt_approach,
        rerun_all=args.rerun_all,
    )


if __name__ == "__main__":
    main()
