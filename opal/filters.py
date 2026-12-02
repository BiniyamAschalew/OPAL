"""Learnable monomial graph filters.

A filter of maximum order K maps node features X to

    R X = sum_{k=0}^{K} a_k S^k X,

where S is the symmetrically normalized adjacency matrix and a_0, ..., a_K are
learnable coefficients. The filter is evaluated by repeated sparse message
passing, so S^k is never formed explicitly.
"""

from __future__ import annotations

import torch
from torch import nn
from torch_geometric.nn.conv import MessagePassing
from torch_geometric.utils import get_laplacian


def normalized_adjacency(
    edge_index: torch.Tensor,
    num_nodes: int,
    dtype: torch.dtype | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the sparse operator S = D^{-1/2} A D^{-1/2}.

    S is computed as I - L_sym, where L_sym is the symmetric normalized
    Laplacian returned by PyG. The returned weights include zero-valued
    self-loop entries for nodes with incident edges.
    """
    edge_index, laplacian_weight = get_laplacian(
        edge_index, normalization="sym", dtype=dtype, num_nodes=num_nodes
    )
    weight = laplacian_weight.clone()
    weight.masked_fill_(~torch.isfinite(weight), 0.0)
    is_self_loop = edge_index[0] == edge_index[1]
    weight[is_self_loop] -= 1.0
    return edge_index, -weight


class MonomialFilter(MessagePassing):
    """Polynomial graph filter sum_k a_k S^k with learnable coefficients a_k.

    The coefficients are initialized to the identity filter (a_0 = 1, all
    others 0), so training starts from no propagation.
    """

    def __init__(self, max_order: int):
        super().__init__(aggr="add")
        if max_order < 0:
            raise ValueError("max_order must be nonnegative")
        self.max_order = int(max_order)
        self.coefficients = nn.Parameter(torch.empty(self.max_order + 1))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        with torch.no_grad():
            self.coefficients.zero_()
            self.coefficients[0] = 1.0

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        coefficients = self.coefficients.to(dtype=x.dtype, device=x.device)
        edge_index, edge_weight = normalized_adjacency(
            edge_index, x.size(self.node_dim), dtype=x.dtype
        )
        output = coefficients[0] * x
        propagated = x  # holds S^k x
        for order in range(1, self.max_order + 1):
            propagated = self.propagate(edge_index, x=propagated, norm=edge_weight)
            output = output + coefficients[order] * propagated
        return output

    def message(self, x_j: torch.Tensor, norm: torch.Tensor) -> torch.Tensor:
        return norm.view(-1, 1) * x_j

    def extra_repr(self) -> str:
        return f"max_order={self.max_order}"
