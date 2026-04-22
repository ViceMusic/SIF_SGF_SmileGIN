from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd


CONFIG = {
    "threshold": {
        "SIF": 270,
        "SGF": 250,
    },
    "max_minutes": 700,
    "blocked_sources": {"nnnn"},
}


@dataclass(slots=True)
class FilteredSmilesRecord:
    sample_id: Any
    smiles: str
    label: int
    raw_minutes: float


def get_threshold(task_name: str) -> int:
    task_key = task_name.upper()
    if task_key not in CONFIG["threshold"]:
        raise ValueError(f"Unsupported task: {task_name}")
    return int(CONFIG["threshold"][task_key])


def get_label_column(task_name: str) -> str:
    task_key = task_name.upper()
    return f"{task_key}_minutes"


def load_filtered_smiles(
    csv_path: str | Path,
    task_name: str,
) -> list[FilteredSmilesRecord]:
    csv_path = Path(csv_path)
    task_key = task_name.upper()
    threshold = get_threshold(task_key)
    label_column = get_label_column(task_key)

    df = pd.read_csv(csv_path)
    records: list[FilteredSmilesRecord] = []

    for _, row in df.iterrows():
        label_value = row.get(label_column)
        if pd.isna(label_value) or label_value == -1:
            continue
        if float(label_value) > float(CONFIG["max_minutes"]):
            continue
        if row.get("source_name") in CONFIG["blocked_sources"]:
            continue

        records.append(
            FilteredSmilesRecord(
                sample_id=row.get("id"),
                smiles=str(row["SMILES"]),
                label=int(float(label_value) >= threshold),
                raw_minutes=float(label_value),
            )
        )

    positive_count = sum(record.label for record in records)
    negative_count = len(records) - positive_count
    print(
        f"[{task_key}] {csv_path.name} -> threshold={threshold}, "
        f"samples={len(records)}, pos={positive_count}, neg={negative_count}"
    )
    return records
