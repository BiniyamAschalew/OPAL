"""Seeding, target validation/test split, and evaluation metrics."""

from __future__ import annotations

import random

import numpy as np
import torch


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def target_validation_split(
    labels: torch.Tensor,
    validation_fraction: float = 0.2,
    split_seed: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Stratified split of target nodes into validation and test masks.

    Each class contributes round(validation_fraction * size) nodes (at least one,
    and never all of them) to validation. The split depends only on
    `split_seed`, so it is shared by all methods and runs.
    """
    if not 0.0 < validation_fraction < 1.0:
        raise ValueError("validation_fraction must be in (0, 1)")
    labels_cpu = labels.detach().cpu().reshape(-1)
    validation = torch.zeros(labels_cpu.numel(), dtype=torch.bool)
    rng = np.random.default_rng(split_seed)
    for c in torch.unique(labels_cpu, sorted=True).tolist():
        nodes = torch.where(labels_cpu == c)[0].numpy()
        rng.shuffle(nodes)
        if len(nodes) == 1:
            count = 0
        else:
            count = min(len(nodes) - 1, max(1, round(len(nodes) * validation_fraction)))
        validation[torch.as_tensor(nodes[:count], dtype=torch.long)] = True
    if not validation.any():
        raise ValueError("target validation split is empty")
    return validation.to(labels.device), (~validation).to(labels.device)


def classification_metrics(logits: torch.Tensor, labels: torch.Tensor) -> dict[str, float]:
    """Micro- and macro-averaged F1 of argmax predictions."""
    predictions = logits.detach().argmax(dim=1).cpu().numpy()
    labels = labels.detach().cpu().numpy()
    true_pos = false_pos = false_neg = 0
    per_class_f1 = []
    for c in np.union1d(labels, predictions):
        tp = np.sum((labels == c) & (predictions == c))
        fp = np.sum((labels != c) & (predictions == c))
        fn = np.sum((labels == c) & (predictions != c))
        denominator = 2 * tp + fp + fn
        per_class_f1.append(0.0 if denominator == 0 else 2 * tp / denominator)
        true_pos, false_pos, false_neg = true_pos + tp, false_pos + fp, false_neg + fn
    denominator = 2 * true_pos + false_pos + false_neg
    return {
        "micro_f1": 0.0 if denominator == 0 else float(2 * true_pos / denominator),
        "macro_f1": float(np.mean(per_class_f1)) if per_class_f1 else 0.0,
    }
