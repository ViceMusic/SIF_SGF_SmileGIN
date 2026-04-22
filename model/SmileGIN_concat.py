from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import BatchNorm, GINConv, global_mean_pool


class SmileGINConcat(nn.Module):
    def __init__(
        self,
        in_dim: int,
        feat_dim: int,
        hidden_dim: int = 128,
        num_layers: int = 3,
        dropout: float = 0.5,
    ):
        super().__init__()
        self.convs = nn.ModuleList()
        self.batch_norms = nn.ModuleList()

        input_dim = in_dim
        for _ in range(num_layers):
            block = nn.Sequential(
                nn.Linear(input_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim),
            )
            self.convs.append(GINConv(block))
            self.batch_norms.append(BatchNorm(hidden_dim))
            input_dim = hidden_dim

        self.feature_encoder = nn.Sequential(
            nn.Linear(feat_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x, edge_index, batch, feat):
        for conv, batch_norm in zip(self.convs, self.batch_norms):
            x = conv(x, edge_index)
            x = batch_norm(x)
            x = F.relu(x)

        pooled_graph = global_mean_pool(x, batch)
        if feat.dim() == 1:
            feat = feat.unsqueeze(0)
        encoded_feat = self.feature_encoder(feat)
        fused = torch.cat([pooled_graph, encoded_feat], dim=1)
        return self.classifier(fused)
