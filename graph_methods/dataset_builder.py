from __future__ import annotations

import torch

from feature_methods.smiles_features import SmileFeatureExtractor
from graph_methods.smiles_graph import smiles_to_graph_data
from util.methods import load_filtered_smiles


def build_dataset_from_csv(
    csv_path: str | Path,
    task_name: str,
    *,
    feature_extractor: SmileFeatureExtractor | None = None,
) -> list:
    records = load_filtered_smiles(csv_path, task_name)
    dataset = []

    for record in records:
        try:
            data = smiles_to_graph_data(record.smiles)
            data.y = torch.tensor([record.label], dtype=torch.float)
            data.sample_id = record.sample_id
            data.smiles = record.smiles
            if feature_extractor is not None:
                data.feat = feature_extractor.encode(record.smiles).unsqueeze(0)
            dataset.append(data)
        except Exception as exc:
            print(f"Skip sample {record.sample_id}: {exc}")
    return dataset


def load_datasets_from_paths(
    dataset_paths: dict[str, str],
    *,
    feature_extractor: SmileFeatureExtractor | None = None,
) -> dict[str, list]:
    datasets: dict[str, list] = {}
    task_mapping = {
        "train_sif": "SIF",
        "test_sif": "SIF",
        "train_sgf": "SGF",
        "test_sgf": "SGF",
    }

    missing_keys = [key for key in task_mapping if key not in dataset_paths]
    if missing_keys:
        raise ValueError(f"Missing dataset paths: {', '.join(missing_keys)}")

    for key, task_name in task_mapping.items():
        datasets[key] = build_dataset_from_csv(
            dataset_paths[key],
            task_name,
            feature_extractor=feature_extractor,
        )
    return datasets
