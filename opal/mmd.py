"""Sampled maximum mean discrepancy (MMD) with a multi-bandwidth RBF kernel.

The kernel is a sum of five RBF kernels exp(-||x - y||^2 / b_j) whose
bandwidths b_j are 2^-2, ..., 2^2 times the mean pairwise squared distance of
the pooled samples. The estimate is the (biased) squared MMD.
"""

from __future__ import annotations

import torch


def multi_bandwidth_rbf_kernel(
    source: torch.Tensor,
    target: torch.Tensor,
    bandwidth_multiplier: float = 2.0,
    num_kernels: int = 5,
) -> torch.Tensor:
    """Kernel matrix of the pooled samples [source; target] under the summed RBF kernel."""
    pooled = torch.cat([source, target], dim=0)
    pooled = torch.nan_to_num(pooled, nan=0.0, posinf=0.0, neginf=0.0)
    num_samples = pooled.size(0)
    squared_distances = torch.cdist(pooled, pooled, p=2).pow(2)

    # Replace non-finite distances by the largest finite one.
    finite = torch.isfinite(squared_distances)
    if finite.any():
        largest = squared_distances[finite].max()
        if largest.item() > 0:
            squared_distances = torch.where(finite, squared_distances, largest)
    else:
        squared_distances = torch.zeros_like(squared_distances)

    # Base bandwidth: mean squared distance over distinct pairs.
    bandwidth = (squared_distances.sum() + 1e-6) / (num_samples**2 - num_samples)
    bandwidth = torch.nan_to_num(bandwidth, nan=1.0, posinf=1.0, neginf=1.0)
    if bandwidth.item() <= 0:
        bandwidth = torch.ones_like(bandwidth)
    bandwidth = bandwidth / bandwidth_multiplier ** (num_kernels // 2)

    return sum(
        torch.exp(-squared_distances / (bandwidth * bandwidth_multiplier**j))
        for j in range(num_kernels)
    )


def squared_mmd(source: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Biased squared-MMD estimate between two equally sized sample sets."""
    if source.size(0) == 0 or target.size(0) == 0:
        return source.new_tensor(0.0)
    kernel = multi_bandwidth_rbf_kernel(source, target)
    n = min(source.size(0), target.size(0))
    k_ss = kernel[:n, :n]
    k_tt = kernel[n:, n:]
    k_st = kernel[:n, n:]
    k_ts = kernel[n:, :n]
    return torch.mean(k_ss + k_tt - k_st - k_ts)


def sampled_mmd(
    source: torch.Tensor,
    target: torch.Tensor,
    num_samples: int,
    repetitions: int,
) -> torch.Tensor:
    """Average squared MMD over `repetitions` random subsets of `num_samples` rows.

    Rows are drawn uniformly with replacement from each input.
    """
    if (
        source.size(0) == 0
        or target.size(0) == 0
        or num_samples <= 0
        or repetitions <= 0
    ):
        return source.new_tensor(0.0)
    num_samples = min(int(num_samples), source.size(0), target.size(0))
    source_rows = torch.randint(
        source.size(0), (repetitions, num_samples), device=source.device
    )
    target_rows = torch.randint(
        target.size(0), (repetitions, num_samples), device=target.device
    )
    total = source.new_tensor(0.0)
    for r in range(repetitions):
        total = total + squared_mmd(source[source_rows[r]], target[target_rows[r]])
    return total / repetitions
