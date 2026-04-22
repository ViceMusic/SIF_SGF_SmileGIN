from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, average_precision_score, f1_score, precision_score, recall_score
from torch_geometric.loader import DataLoader

from feature_methods.smiles_features import FeatureSpec, SmileFeatureExtractor
from graph_methods.dataset_builder import load_datasets_from_paths
from graph_methods.smiles_graph import NODE_FEATURE_DIM
from model import SmileGIN, SmileGINConcat


DEFAULT_TRAINING_CONFIG = {
    "epochs": 50,
    "batch_size": 32,
    "learning_rate": 1e-3,
    "weight_decay": 1e-4,
    "hidden_dim": 128,
    "num_layers": 3,
    "dropout": 0.5,
}


@dataclass(slots=True)
class RunMetrics:
    acc: float
    f1: float
    prec: float
    rec: float
    auprc: float


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _build_model(model_type: str, *, feat_dim: int | None, device: torch.device, config: dict) -> torch.nn.Module:
    if model_type == "SmileGIN":
        return SmileGIN(
            in_dim=NODE_FEATURE_DIM,
            hidden_dim=config["hidden_dim"],
            num_layers=config["num_layers"],
            dropout=config["dropout"],
        ).to(device)
    if model_type == "SmileGIN_concat":
        if feat_dim is None:
            raise ValueError("SmileGIN_concat requires a feature extractor.")
        return SmileGINConcat(
            in_dim=NODE_FEATURE_DIM,
            feat_dim=feat_dim,
            hidden_dim=config["hidden_dim"],
            num_layers=config["num_layers"],
            dropout=config["dropout"],
        ).to(device)
    raise ValueError(f"Unsupported model_type: {model_type}")


def _evaluate(model: torch.nn.Module, loader: DataLoader, device: torch.device, uses_feat: bool) -> RunMetrics:
    model.eval()
    predictions = []
    labels = []
    probabilities = []

    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            logits = (
                model(batch.x, batch.edge_index, batch.batch, batch.feat)
                if uses_feat
                else model(batch.x, batch.edge_index, batch.batch)
            )
            probs = torch.sigmoid(logits.view(-1))
            preds = (probs > 0.5).float()
            predictions.extend(preds.cpu().numpy())
            labels.extend(batch.y.cpu().numpy())
            probabilities.extend(probs.cpu().numpy())

    return RunMetrics(
        acc=float(accuracy_score(labels, predictions)),
        f1=float(f1_score(labels, predictions, zero_division=0)),
        prec=float(precision_score(labels, predictions, zero_division=0)),
        rec=float(recall_score(labels, predictions, zero_division=0)),
        auprc=float(average_precision_score(labels, probabilities)),
    )


def _train_once(
    train_dataset: list,
    test_dataset: list,
    *,
    model_type: str,
    feat_dim: int | None,
    seed: int,
    config: dict,
    device: torch.device,
) -> RunMetrics:
    _set_seed(seed)
    uses_feat = model_type == "SmileGIN_concat"
    model = _build_model(model_type, feat_dim=feat_dim, device=device, config=config)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config["learning_rate"],
        weight_decay=config["weight_decay"],
    )
    criterion = torch.nn.BCEWithLogitsLoss()
    train_loader = DataLoader(train_dataset, batch_size=config["batch_size"], shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=config["batch_size"], shuffle=False)

    for _ in range(config["epochs"]):
        model.train()
        for batch in train_loader:
            batch = batch.to(device)
            optimizer.zero_grad()
            logits = (
                model(batch.x, batch.edge_index, batch.batch, batch.feat)
                if uses_feat
                else model(batch.x, batch.edge_index, batch.batch)
            )
            loss = criterion(logits.view(-1), batch.y)
            loss.backward()
            optimizer.step()

    return _evaluate(model, test_loader, device, uses_feat)


def _summarize(metrics: list[RunMetrics]) -> dict[str, dict[str, float]]:
    result: dict[str, dict[str, float]] = {}
    for key in ("acc", "f1", "prec", "rec", "auprc"):
        values = [getattr(metric, key) for metric in metrics]
        result[key] = {
            "mean": float(np.mean(values)),
            "std": float(np.std(values)),
        }
    return result


def run_training_experiment(
    *,
    dataset_paths: dict[str, str | Path],
    model_type: str,
    runs: int,
    output_json: str | Path,
    feature_spec: FeatureSpec | None = None,
    training_config: dict | None = None,
) -> dict:
    config = {**DEFAULT_TRAINING_CONFIG, **(training_config or {})}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    feature_extractor = SmileFeatureExtractor(feature_spec) if feature_spec is not None else None
    normalized_paths = {key: str(Path(path)) for key, path in dataset_paths.items()}
    datasets = load_datasets_from_paths(
        normalized_paths,
        feature_extractor=feature_extractor,
    )

    feat_dim = feature_extractor.feature_dim if feature_extractor is not None else None
    task_results: dict[str, dict] = {}
    for task in ("sif", "sgf"):
        metrics = []
        for seed in range(runs):
            metrics.append(
                _train_once(
                    datasets[f"train_{task}"],
                    datasets[f"test_{task}"],
                    model_type=model_type,
                    feat_dim=feat_dim,
                    seed=seed,
                    config=config,
                    device=device,
                )
            )
        task_results[task.upper()] = {
            "runs": [asdict(metric) for metric in metrics],
            "summary": _summarize(metrics),
        }

    payload = {
        "model_type": model_type,
        "feature_spec": None if feature_spec is None else {"name": feature_spec.name, "kwargs": feature_spec.kwargs},
        "dataset_paths": normalized_paths,
        "training_config": config,
        "results": task_results,
    }

    output_json = Path(output_json)
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Results saved to {output_json}")
    return payload
