from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch

from feature_extraction.featurizer import PeptideFeaturizer


@dataclass(slots=True)
class FeatureSpec:
    name: str
    kwargs: dict[str, Any] = field(default_factory=dict)


class SmileFeatureExtractor:
    def __init__(self, spec: FeatureSpec):
        self.spec = spec
        self.featurizer = PeptideFeaturizer(**spec.kwargs)
        self.feature_dim = self.featurizer.n_features

    def encode(self, smiles: str) -> torch.Tensor:
        features, success = self.featurizer.featurize(smiles)
        if not success or features is None:
            raise ValueError(f"Feature extraction failed for SMILES: {smiles}")
        return torch.tensor(features, dtype=torch.float)
