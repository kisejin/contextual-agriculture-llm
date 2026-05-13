import csv
import json
import re
from pathlib import Path

import pandas as pd

COLUMNS = [
    "idx",
    "topic",
    "region_id",
    "region",
    "intent",
    "context_description",
    "q_with_context",
    "q_without_context",
    "answer",
    "key_action",
    "timeframe",
    "model_answer",
    "metric",
]


def _extract_model_name(data_path: Path) -> str:
    stem = data_path.stem  # e.g. single_turn_sonnet4_6
    m = re.match(r"single_turn_(.+)", stem)
    return m.group(1) if m else stem


def _flatten_row(row_obj: dict, model_name: str, row_num: int) -> list[dict]:
    meta = row_obj.get("metadata", {})
    topic = meta.get("topic", "")
    idx = f"{model_name}_idx_{row_num}"
    records = []
    for qa in row_obj.get("qa_pairs", []):
        q_with = qa.get("q_with_context", {})
        q_without = qa.get("q_without_context", {})
        ans = qa.get("answer", {})
        records.append(
            {
                "idx": idx,
                "topic": topic,
                "region_id": qa.get("id", ""),
                "region": qa.get("region", ""),
                "intent": qa.get("intent", ""),
                "context_description": q_with.get("context_description", ""),
                "q_with_context": q_with.get("question", ""),
                "q_without_context": q_without.get("question", ""),
                "answer": ans.get("text", ""),
                "key_action": ans.get("key_action", ""),
                "timeframe": ans.get("timeframe", ""),
                "model_answer": "",
                "metric": "",
            }
        )
    return records


def formalize_jsonl(data_path: str | Path, csv_path: str | Path | None = None) -> None:
    data_path = Path(data_path)
    if csv_path is None:
        csv_path = data_path.parent / "final_qa_5region_vn.csv"
    csv_path = Path(csv_path)

    model_name = _extract_model_name(data_path)

    existing_idx: set[str] = set()
    if csv_path.exists():
        existing_df = pd.read_csv(csv_path, dtype=str).fillna("")
        existing_idx = set(existing_df["idx"].tolist())

    new_records: list[dict] = []
    skipped = 0
    with open(data_path, encoding="utf-8") as f:
        for row_num, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            row_obj = json.loads(line)
            idx = f"{model_name}_idx_{row_num}"
            if idx in existing_idx:
                skipped += 1
                continue
            new_records.extend(_flatten_row(row_obj, model_name, row_num))

    if not new_records:
        print(f"Nothing new to add. Skipped {skipped} existing row(s).")
        return

    new_df = pd.DataFrame(new_records, columns=COLUMNS)

    if not csv_path.exists():
        new_df.to_csv(csv_path, index=False, encoding="utf-8", quoting=csv.QUOTE_MINIMAL)
        print(f"Created {csv_path} with {len(new_records)} rows.")
    else:
        new_df.to_csv(
            csv_path,
            mode="a",
            header=False,
            index=False,
            encoding="utf-8",
            quoting=csv.QUOTE_MINIMAL,
        )
        print(
            f"Appended {len(new_records)} new QA rows to {csv_path}. "
            f"Skipped {skipped} existing JSONL row(s)."
        )
