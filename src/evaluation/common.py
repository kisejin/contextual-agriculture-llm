"""Shared utilities for evaluation pipeline."""

from __future__ import annotations

import csv
import json
import re
import sys
import tempfile
from pathlib import Path
from typing import Any

import pandas as pd
from dotenv import load_dotenv

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.utils import OpenAIModelHandler, load_config  # noqa: E402

load_dotenv()

_DEFAULT_CSV = _PROJECT_ROOT / "data" / "final_qa_5region_vn.csv"
_DEFAULT_CONFIG = _PROJECT_ROOT / "config" / "config.yaml"
_DEFAULT_SUMMARY = _PROJECT_ROOT / "data" / "evaluation_summary.json"

VARIANT_COLS = [
    "context__q_with_context",
    "nocontext__q_with_context",
    "nocontext__q_without_context",
]

VARIANT_Q_MAP = {
    "context__q_with_context": "q_with_context",
    "nocontext__q_with_context": "q_with_context",
    "nocontext__q_without_context": "q_without_context",
}


# ── model handler ─────────────────────────────────────────────────────────────

def build_judge_handler(
    provider: str,
    model_name: str,
    structured_output: Any = None,
    config_path: str | Path = _DEFAULT_CONFIG,
) -> OpenAIModelHandler:
    configs = load_config(str(config_path))
    model_configs = dict(configs.get("openai_model_configs", {}))
    model_configs.pop("logprobs", None)
    model_configs.pop("top_logprobs", None)
    # Disable chain-of-thought thinking for the judge to avoid exhausting the
    # model's completion-token budget before it can emit the JSON answer.
    # `extra_body` is forwarded as-is by LangChain's ChatOpenAI to the HTTP
    # request body, so this works for vLLM-served Qwen3/DeepSeek thinking
    # models.  Non-thinking backends simply ignore the unknown field.
    model_configs.setdefault("model_kwargs", {})
    model_configs["model_kwargs"].setdefault("extra_body", {})
    model_configs["model_kwargs"]["extra_body"].setdefault(
        "chat_template_kwargs", {"enable_thinking": False}
    )
    kwargs: dict[str, Any] = {}
    if structured_output is not None:
        kwargs["structured_output"] = structured_output
        kwargs["structured_output_kwargs"] = {
            "method": "json_schema",
            "strict": False,  # strict=True rejects responses with think tokens
        }
    return OpenAIModelHandler(
        model_name=model_name,
        provider_name=provider,
        model_configs=model_configs,
        **kwargs,
    )


# ── CSV helpers ────────────────────────────────────────────────────────────────

def load_csv(csv_path: Path, extra_cols: list[str]) -> pd.DataFrame:
    df = pd.read_csv(csv_path, dtype=str).fillna("")
    for col in extra_cols:
        if col not in df.columns:
            df[col] = ""
    return df


def save_csv_atomic(df: pd.DataFrame, csv_path: Path) -> None:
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


# ── helpers ────────────────────────────────────────────────────────────────────

def extract_model_from_idx(idx: str) -> str:
    """'sonnet4_6_idx_1' → 'sonnet4_6'."""
    return idx.rsplit("_idx_", 1)[0]


def _clean_llm_text(text: str) -> str:
    """Strip common LLM wrapping: think tags, markdown fences."""
    # remove <think>...</think> blocks (Qwen3 chain-of-thought)
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    # strip markdown code fences: ```json ... ``` or ``` ... ```
    text = re.sub(r"```(?:json)?\s*", "", text)
    return text.strip()


_LANGCHAIN_ERROR_PREFIXES = (
    "Could not parse response content",
    "Failed to parse",
    "Error code:",
)


def parse_json_cell(cell: str) -> Any:
    """Parse a JSON string from LLM output; robust to fences, think tags, prose wrapping."""
    if not cell or not cell.strip():
        return None

    # Guard: LangChain structured-output errors (e.g. token-limit hit) are
    # returned as plain strings instead of raising exceptions.
    print('1')
    if any(cell.lstrip().startswith(p) for p in _LANGCHAIN_ERROR_PREFIXES):
        print(f"parse_json_cell: skipping LLM/LangChain error string → {cell[:120]!r}")
        return None

    # 1. try parsing inner `content` field (structured-output wrapper)
    try:
        res = json.loads(cell)
        if isinstance(res, dict) and "content" in res:
            res = json.loads(res["content"])
        return res
    except Exception as e1:
        print(f"parse_json_cell attempt 1: {e1}")
        pass

    # 2. strip LLM wrapping noise then retry
    cleaned = _clean_llm_text(cell)
    try:
        return json.loads(cleaned)
    except Exception as e2:
        print(f"parse_json_cell attempt 2: {e2}")
        pass

    # 3. extract first {...} or [...] block from anywhere in the text
    for pattern in (r"\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}", r"\[[^\[\]]*\]"):
        m = re.search(pattern, cleaned, re.DOTALL)
        if m:
            try:
                return json.loads(m.group())
            except Exception:
                pass

    print(f"parse_json_cell: could not parse → {cell[:120]!r}")
    return None


def extract_answer_from_response(response_str: str) -> str:
    """Pull `answer` text from structured-output JSON response string."""
    obj = parse_json_cell(response_str)
    if isinstance(obj, dict):
        return obj.get("answer", "") or ""
    return response_str or ""


def row_cell_empty(row: pd.Series, col: str) -> bool:
    return str(row.get(col, "")).strip() == ""
