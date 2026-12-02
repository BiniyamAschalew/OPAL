"""Two-domain OPAL network.

The source and target graphs share the feature projection and the classifier.
Each domain has its own realized graph filter, which is the only component that
the operator-alignment loss updates.

Forward pass for domain d:

    H_d   = ReLU(X_d W)                  shared feature projection
    H_d^+ = R_d H_d                      domain-specific realized filter
    Z_d   = H_d^+ W_out                  shared classifier
    out_d = R_out Z_d                    shared output filter on the logits

Dropout is applied before and after each linear map.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from opal.filters import MonomialFilter


class OPALNetwork(nn.Module):
    def __init__(
        self,
        input_dim: int,
        num_classes: int,
        hidden_dim: int = 128,
        dropout: float = 0.5,
        max_order: int = 15,
    ) -> None:
        super().__init__()
        self.feature_projection = nn.Linear(input_dim, hidden_dim)
        self.classifier = nn.Linear(hidden_dim, num_classes)
        self.source_filter = MonomialFilter(max_order)
        self.target_filter = MonomialFilter(max_order)
        self.output_filter = MonomialFilter(max_order)
        self.dropout = float(dropout)

    def domain_filter(self, source: bool) -> MonomialFilter:
        """Return the realized filter of the source (True) or target (False) graph."""
        return self.source_filter if source else self.target_filter

    def hidden_features(self, x: torch.Tensor) -> torch.Tensor:
        """Shared pre-propagation features H = ReLU(X W)."""
        return F.relu(self.feature_projection(x))

    def forward(self, data, source: bool = True) -> torch.Tensor:
        """Return node logits for the source (True) or target (False) graph."""
        x = F.dropout(data.x, p=self.dropout, training=self.training)
        x = self.hidden_features(x)
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.domain_filter(source)(x, data.edge_index)
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.classifier(x)
        x = F.dropout(x, p=self.dropout, training=self.training)
        return self.output_filter(x, data.edge_index)
