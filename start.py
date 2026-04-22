from __future__ import annotations

from pathlib import Path

from feature_methods import FeatureSpec
from tools import run_training_experiment


CONFIG = {
    "dataset_paths": {
        "train_sif": Path("data") / "train_sif.csv",
        "test_sif": Path("data") / "test_sif.csv",
        "train_sgf": Path("data") / "train_sgf.csv",
        "test_sgf": Path("data") / "test_sgf.csv",
    },
    "model_type": "SmileGIN",
    "feature_spec": FeatureSpec(
        name="Avalon+MolFormer",
        kwargs={"avalon_bits": 512, "molformer_bits": 768},
    ),
    "runs": 5,
    "output_json": Path("outputs") / "results.json",
}


def main() -> None:
    feature_spec = CONFIG["feature_spec"] if CONFIG["model_type"] == "SmileGIN_concat" else None
    run_training_experiment(
        dataset_paths=CONFIG["dataset_paths"],
        model_type=CONFIG["model_type"],
        runs=CONFIG["runs"],
        output_json=CONFIG["output_json"],
        feature_spec=feature_spec,
    )


if __name__ == "__main__":
    main()
