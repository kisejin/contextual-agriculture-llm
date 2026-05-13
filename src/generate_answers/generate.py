"""
Generate three answer variants per row in final_qa_5region_vn.csv.

Output columns:
    context__q_with_context      – SYS_PROMPT_WITH_CONTEXT + q_with_context
    nocontext__q_with_context    – SYS_PROMPT_NO_CONTEXT   + q_with_context
    nocontext__q_without_context – SYS_PROMPT_NO_CONTEXT   + q_without_context

Only rows where ALL THREE columns are empty are processed (new-rows-only strategy).
"""

from __future__ import annotations

import csv
import re
import sys
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd
from alive_progress import alive_bar
from dotenv import load_dotenv

# project root on sys.path so prompt_templates / src can be imported
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from prompt_templates.single_turn_template import (  # noqa: E402
    SINGLE_TURN_PROMPT_VARIANTS,
    SYS_PROMPT_SINGLE_TURN_NO_CONTEXT,
    SYS_PROMPT_SINGLE_TURN_WITH_CONTEXT,
    SingleTurnStructuredOutput,
)

PROMPT_APPROACHES = sorted({k[0] for k in SINGLE_TURN_PROMPT_VARIANTS})
from src.utils import HFModelHandler, OpenAIModelHandler, load_config  # noqa: E402

load_dotenv()

_BASE_OUTPUT_COLS = [
    "context__q_with_context",
    "nocontext__q_with_context",
    "nocontext__q_without_context",
]

# Keep for backward-compat imports that reference OUTPUT_COLS directly.
OUTPUT_COLS = _BASE_OUTPUT_COLS


def output_cols_for_approach(approach: str) -> list[str]:
    """Return the three CSV column names for a given prompt approach.

    ``baseline`` preserves the original column names; all other approaches
    are prefixed so results from different runs coexist in the same CSV.
    """
    return list(_BASE_OUTPUT_COLS)

_DEFAULT_CSV = _PROJECT_ROOT / "data" / "final_qa_5region_vn.csv"
_DEFAULT_CONFIG = _PROJECT_ROOT / "config" / "config.yaml"
TZ = ZoneInfo("Asia/Ho_Chi_Minh")


def derive_idx_prefix_from_data_path(data_path: str | Path) -> str:
    """Extract idx prefix from single_turn_<model>.jsonl path."""
    stem = Path(data_path).stem
    match = re.match(r"single_turn_(.+)", stem)
    model_name = match.group(1) if match else stem
    return f"{model_name}_idx_"


# ── model handler factory (mirrors notebook load_model_handler) ────────────────

def build_model_handler(
    provider: str,
    model_name: str,
    config_path: str | Path = _DEFAULT_CONFIG,
    structured_output: Any = SingleTurnStructuredOutput,
) -> "OpenAIModelHandler | HFModelHandler":
    configs = load_config(str(config_path))

    if provider in ("openai", "azure", "vllm"):
        model_configs = dict(configs.get("openai_model_configs", {}))
        model_configs.pop("logprobs", None)
        model_configs.pop("top_logprobs", None)
        return OpenAIModelHandler(
            model_name=model_name,
            provider_name=provider,
            model_configs=model_configs,
            structured_output=structured_output,
            structured_output_kwargs={
                "method": "json_schema",
                "strict": True,
            },
        )
    elif provider == "hf":
        model_configs = configs.get("hf_model_configs", {})
        return HFModelHandler(
            model_name=model_name,
            model_configs=model_configs,
        )
    else:
        raise ValueError(f"Unsupported provider: {provider!r}")


# ── prompt builders ────────────────────────────────────────────────────────────

def _make_message(system_prompt: str, user_text: str) -> list[dict]:
    return [
        {"role": "system", "content": system_prompt},
        {
            "role": "user",
            "content": [{"type": "text", "text": user_text}],
        },
    ]


def build_messages_for_row(
    row: pd.Series,
    approach: str = "baseline",
) -> dict[str, list[dict]]:
    """Return the three prompt variants for a single CSV row.

    Args:
        row:      A row from the CSV DataFrame.
        approach: Prompt approach key (one of ``PROMPT_APPROACHES``).
                  Defaults to ``"baseline"`` which uses the two original prompts.
    """
    context_desc = str(row.get("context_description", "") or "")
    q_with = str(row.get("q_with_context", "") or "")
    q_without = str(row.get("q_without_context", "") or "")

    sys_with_ctx = SINGLE_TURN_PROMPT_VARIANTS[(approach, True)].format(
        context=context_desc
    )
    sys_no_ctx = SINGLE_TURN_PROMPT_VARIANTS[(approach, False)]
    cols = list(_BASE_OUTPUT_COLS)

    return {
        cols[0]: _make_message(sys_with_ctx, q_with),
        cols[1]: _make_message(sys_no_ctx, q_with),
        cols[2]: _make_message(sys_no_ctx, q_without),
    }


# ── CSV helpers ────────────────────────────────────────────────────────────────

def _load_csv(csv_path: Path, output_cols: list[str] | None = None) -> pd.DataFrame:
    df = pd.read_csv(csv_path, dtype=str).fillna("")
    for col in (output_cols or _BASE_OUTPUT_COLS):
        if col not in df.columns:
            df[col] = ""
    return df


def _save_csv_atomic(df: pd.DataFrame, csv_path: Path) -> None:
    """Write to a temp file in same dir, then replace target atomically."""
    tmp = tempfile.NamedTemporaryFile(
        mode="w",
        delete=False,
        dir=csv_path.parent,
        suffix=".tmp",
        encoding="utf-8",
    )
    try:
        df.to_csv(tmp, index=False, quoting=csv.QUOTE_MINIMAL)
        tmp.close()
        Path(tmp.name).replace(csv_path)
    except Exception:
        tmp.close()
        Path(tmp.name).unlink(missing_ok=True)
        raise


def _row_needs_generation(row: pd.Series, output_cols: list[str] | None = None) -> bool:
    """True when all three output columns for the chosen approach are empty."""
    return all(
        str(row.get(col, "")).strip() == "" for col in (output_cols or _BASE_OUTPUT_COLS)
    )


# ── core pipeline ──────────────────────────────────────────────────────────────

def generate_answers(
    provider: str,
    model_name: str,
    csv_path: str | Path = _DEFAULT_CSV,
    config_path: str | Path = _DEFAULT_CONFIG,
    limit: int | None = None,
    idx_prefix: str | None = None,
    dry_run: bool = False,
    save_every: int = 10,
    prompt_approach: str = "baseline",
    rerun_all: bool = False,
) -> None:
    """Fill the three output columns for new rows only (or all rows with rerun_all).

    Args:
        provider:        Model provider – ``openai`` | ``azure`` | ``vllm`` | ``hf``.
        model_name:      Model name / path.
        csv_path:        Path to ``final_qa_5region_vn.csv``.
        config_path:     Path to ``config/config.yaml`` for generation hyper-params.
        limit:           Stop after processing this many rows (useful for testing).
        idx_prefix:      Only process rows whose ``idx`` starts with this prefix.
        dry_run:         Build prompts and print them but do NOT call the model or save.
        save_every:      Checkpoint-save the CSV every N processed rows.
        prompt_approach: Which prompt strategy to use (see ``PROMPT_APPROACHES``).
                         Defaults to ``"baseline"`` (original two prompts, original
                         column names).  Other values prefix column names, e.g.
                         ``"cot"`` writes to ``cot__context__q_with_context`` etc.
        rerun_all:       When True, overwrite ALL rows (ignoring existing values).
                         Default False processes only rows where all output columns
                         are empty.
    """
    if prompt_approach not in PROMPT_APPROACHES:
        raise ValueError(
            f"Unknown prompt_approach {prompt_approach!r}. "
            f"Choose from: {PROMPT_APPROACHES}"
        )

    out_cols = output_cols_for_approach(prompt_approach)

    csv_path = Path(csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV not found: {csv_path}")

    df = _load_csv(csv_path, output_cols=out_cols)

    # build row mask
    if rerun_all:
        mask = df["idx"].notna() & (df["idx"].astype(str).str.strip() != "")
    else:
        mask = df.apply(lambda row: _row_needs_generation(row, out_cols), axis=1)
    if idx_prefix:
        mask &= df["idx"].str.startswith(idx_prefix)

    todo_idx = df.index[mask].tolist()
    total = len(todo_idx)

    if total == 0:
        print("No rows to process.")
        return

    if rerun_all:
        print(f"Found {total} row(s) to re-generate (rerun_all).")
    else:
        print(f"Found {total} new row(s) to process.")
    if dry_run:
        print("[DRY RUN] Building prompts only – no model calls, no saves.")

    handler = None
    if not dry_run:
        handler = build_model_handler(provider, model_name, config_path)

    cap = min(total, limit) if limit is not None else total
    target_indices = todo_idx[:cap]
    processed = 0
    epoch = 0
    global_step = 0
    with alive_bar(
        len(target_indices),
        title="Generating answers",
        bar="smooth",
        spinner="waves",
    ) as bar:
        for df_idx in target_indices:
            row = df.loc[df_idx]
            messages_map = build_messages_for_row(row, approach=prompt_approach)

            if dry_run:
                print(f"\n--- idx: {row['idx']} ---")
                for col, msgs in messages_map.items():
                    snippet = msgs[1]["content"][0]["text"][:80]
                    print(f"  [{col}] user: {snippet}…")
                processed += 1
                global_step += 1
                bar.text = (
                    f"Time: {datetime.now(TZ).strftime('%B %d, %Y - %H:%M:%S')} |"
                    f"Step {global_step}"
                )
                bar()
                continue

            results: dict[str, str] = {}
            for col, msgs in messages_map.items():
                try:
                    res = handler.generate_response(msgs)  # type: ignore[union-attr]
                    results[col] = res.get("response") or res.get("error") or ""
                except Exception as exc:  # noqa: BLE001
                    results[col] = f"ERROR: {exc}"

            for col, val in results.items():
                df.at[df_idx, col] = val

            processed += 1
            global_step += 1
            print(
                f"[{processed}/{cap}] idx={row['idx']} "
                f"region_id={row.get('region_id', '')} done."
            )

            if processed % save_every == 0:
                _save_csv_atomic(df, csv_path)
                print(f"  → checkpoint saved ({processed} rows).")

            bar.text = (
                f"Time: {datetime.now(TZ).strftime('%B %d, %Y - %H:%M:%S')} |"
                f"Epoch {epoch} | Step {global_step}"
            )
            bar()

    if not dry_run and processed % save_every != 0:
        _save_csv_atomic(df, csv_path)

    print(f"\nDone. Processed {processed} row(s). CSV: {csv_path}")
