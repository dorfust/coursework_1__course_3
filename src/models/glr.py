from __future__ import annotations

import torch
from torch import nn


class DenseGraphConvolution(nn.Module):
    def __init__(self, input_dim: int, output_dim: int):
        super().__init__()
        self.linear = nn.Linear(input_dim, output_dim)

    def forward(self, features: torch.Tensor, adj_norm: torch.Tensor) -> torch.Tensor:
        return self.linear(adj_norm @ features)


class GCNFeatureExtractor(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, num_layers: int, dropout: float):
        super().__init__()
        if num_layers < 1:
            raise ValueError("num_layers must be >= 1")
        layers: list[DenseGraphConvolution] = []
        dims = [input_dim] + [hidden_dim] * num_layers
        for idx in range(num_layers):
            layers.append(DenseGraphConvolution(dims[idx], dims[idx + 1]))
        self.layers = nn.ModuleList(layers)
        self.activation = nn.ReLU()
        self.dropout = nn.Dropout(dropout)

    def forward(self, features: torch.Tensor, adj_norm: torch.Tensor) -> torch.Tensor:
        x = features
        for layer in self.layers:
            x = layer(x, adj_norm)
            x = self.activation(x)
            x = self.dropout(x)
        return x


class GLRModel(nn.Module):
    """Two-branch GCN regressor for communication distance to a destination."""

    def __init__(
        self,
        node_feature_dim: int,
        high_order_feature_dim: int = 1,
        hidden_dim: int = 64,
        gcn_layers: int = 2,
        dropout: float = 0.15,
    ):
        super().__init__()
        self.low_order_gcn = GCNFeatureExtractor(
            input_dim=node_feature_dim,
            hidden_dim=hidden_dim,
            num_layers=gcn_layers,
            dropout=dropout,
        )
        self.high_order_gcn = GCNFeatureExtractor(
            input_dim=high_order_feature_dim,
            hidden_dim=hidden_dim,
            num_layers=gcn_layers,
            dropout=dropout,
        )
        self.predictor = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, max(1, hidden_dim // 2)),
            nn.ReLU(),
            nn.Linear(max(1, hidden_dim // 2), 1),
        )

    def forward(
        self,
        node_features: torch.Tensor,
        high_order_features: torch.Tensor,
        adj_norm: torch.Tensor,
    ) -> torch.Tensor:
        low = self.low_order_gcn(node_features, adj_norm)
        high = self.high_order_gcn(high_order_features, adj_norm)
        combined = torch.cat([low, high], dim=-1)
        # Distances are non-negative. Softplus is smoother than ReLU for MSE.
        return torch.nn.functional.softplus(self.predictor(combined).squeeze(-1))
