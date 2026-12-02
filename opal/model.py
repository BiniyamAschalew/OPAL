"""OPAL training objective.

The full objective (Eq. 9 of the paper) is

    L = L_CE + lambda_opal * (L_op + L_res) + lambda_feat * L_feat + lambda_ent * L_ent

* L_CE   source cross-entropy.
* L_op   operator loss: for each class c, the discrepancy between the source and
         target filters' responses to probes drawn from a shared
         class-conditional feature law.
* L_res  residual loss: for each class and domain, the discrepancy between a
         filter's responses to the probes and to the observed hidden features,
         averaged over the two domains.
* L_feat MMD between source and target hidden features before propagation.
* L_ent  class-prior-normalized entropy of the target predictions.

Hidden features and target class weights are detached inside L_op and L_res,
so the operator-alignment branch updates only the two realized filters.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
import torch.nn.functional as F
from torch import nn

from opal.mmd import sampled_mmd
from opal.network import OPALNetwork


@dataclass
class OPALConfig:
    """Model and objective hyperparameters (defaults: Citationv1 -> ACMv9)."""

    hidden_dim: int = 128
    dropout: float = 0.5
    max_order: int = 15  # K, maximum propagation order of each filter
    lambda_opal: float = 0.05
    lambda_feature: float = 0.25
    lambda_entropy: float = 0.01
    feature_samples: int = 256  # rows per MMD estimate in L_feat
    feature_repetitions: int = 2  # MMD estimates averaged in L_feat
    response_budget: int = 256  # B, response rows per MMD estimate in L_op / L_res
    estimate_budget: int = 6  # M, class-conditional estimates per training step
    max_repetitions: int = 5  # r_max, repetitions per class-conditional term

    def to_dict(self) -> dict:
        return asdict(self)


class OPAL(nn.Module):
    """OPAL network together with its training objective."""

    def __init__(self, input_dim: int, num_classes: int, config: OPALConfig) -> None:
        super().__init__()
        for name in (
            "feature_samples",
            "feature_repetitions",
            "response_budget",
            "estimate_budget",
            "max_repetitions",
        ):
            if getattr(config, name) <= 0:
                raise ValueError(f"{name} must be positive")
        if config.estimate_budget < num_classes:
            raise ValueError("estimate_budget must be at least the number of classes")
        self.config = config
        self.num_classes = int(num_classes)
        self.network = OPALNetwork(
            input_dim=input_dim,
            num_classes=num_classes,
            hidden_dim=config.hidden_dim,
            dropout=config.dropout,
            max_order=config.max_order,
        )

    def forward(self, data, source: bool = True) -> torch.Tensor:
        return self.network(data, source)

    # ------------------------------------------------------------------ probes

    @staticmethod
    def _sample_rows(weights: torch.Tensor, num_rows: int) -> torch.Tensor:
        """Draw row indices with replacement, with probability proportional to `weights`."""
        weights = weights.detach().flatten().clamp_min(0)
        if weights.numel() == 0 or not torch.isfinite(weights).all():
            raise ValueError("sampling weights must be nonempty and finite")
        total = weights.sum()
        if total.item() <= 0:
            raise ValueError("sampling weights must have positive mass")
        return torch.multinomial(weights / total, num_rows, replacement=True)

    @classmethod
    def _class_conditional_probe(
        cls,
        source_hidden: torch.Tensor,
        target_hidden: torch.Tensor,
        source_weights: torch.Tensor,
        target_weights: torch.Tensor,
        num_rows: int,
    ) -> torch.Tensor:
        """Sample `num_rows` i.i.d. rows from the pooled law (p_s^c + p_t^c) / 2.

        p_d^c is the empirical law of domain d's hidden features, weighted by
        the class-c weights of its nodes.
        """
        source_rows = cls._sample_rows(source_weights, num_rows)
        target_rows = cls._sample_rows(target_weights, num_rows)
        from_source = torch.rand((num_rows, 1), device=source_hidden.device) < 0.5
        return torch.where(
            from_source, source_hidden[source_rows], target_hidden[target_rows]
        )

    def _repetitions_per_class(self) -> int:
        """r = max(1, min(r_max, floor(M / C)))."""
        budgeted = self.config.estimate_budget // self.num_classes
        return max(1, min(self.config.max_repetitions, budgeted))

    # ------------------------------------------------------------------ losses

    def operator_alignment_losses(
        self,
        source_hidden: torch.Tensor,
        target_hidden: torch.Tensor,
        source_data,
        target_data,
        source_class_weights: torch.Tensor,
        target_class_weights: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (L_op, L_res), each averaged over classes with mass in both domains."""
        source_hidden = source_hidden.detach()
        target_hidden = target_hidden.detach()
        source_class_weights = source_class_weights.detach()
        target_class_weights = target_class_weights.detach()
        source_filter = self.network.source_filter
        target_filter = self.network.target_filter

        # Filter responses to the observed (detached) hidden features.
        source_data_response = source_filter(source_hidden, source_data.edge_index)
        target_data_response = target_filter(target_hidden, target_data.edge_index)

        repetitions = self._repetitions_per_class()
        budget = self.config.response_budget
        num_response_rows = budget * repetitions

        operator_losses, residual_losses = [], []
        for c in range(self.num_classes):
            source_weights = source_class_weights[:, c].flatten()
            target_weights = target_class_weights[:, c].flatten()
            if source_weights.sum().item() <= 0 or target_weights.sum().item() <= 0:
                continue  # class is not active in both domains

            # Domain-sized probes from the shared class-conditional law.
            source_probe = self._class_conditional_probe(
                source_hidden, target_hidden, source_weights, target_weights,
                num_rows=source_hidden.size(0),
            )
            target_probe = self._class_conditional_probe(
                source_hidden, target_hidden, source_weights, target_weights,
                num_rows=target_hidden.size(0),
            )
            source_probe_response = source_filter(source_probe, source_data.edge_index)
            target_probe_response = target_filter(target_probe, target_data.edge_index)

            # Class-weighted response rows; the same rows are used for the
            # probe and data responses of each domain.
            source_rows = self._sample_rows(source_weights, num_response_rows)
            target_rows = self._sample_rows(target_weights, num_response_rows)
            source_probe_rows = source_probe_response[source_rows]
            target_probe_rows = target_probe_response[target_rows]
            source_data_rows = source_data_response[source_rows]
            target_data_rows = target_data_response[target_rows]

            operator_losses.append(
                sampled_mmd(source_probe_rows, target_probe_rows, budget, repetitions)
            )
            source_residual = sampled_mmd(
                source_data_rows, source_probe_rows, budget, repetitions
            )
            target_residual = sampled_mmd(
                target_data_rows, target_probe_rows, budget, repetitions
            )
            residual_losses.append(0.5 * (source_residual + target_residual))

        if not operator_losses:
            raise RuntimeError("no class has positive mass in both domains")
        return torch.stack(operator_losses).mean(), torch.stack(residual_losses).mean()

    @staticmethod
    def target_entropy_loss(target_logits: torch.Tensor) -> torch.Tensor:
        """Prediction entropy, with each class term divided by its predicted prior."""
        probabilities = F.softmax(target_logits, dim=1)
        log_probabilities = F.log_softmax(target_logits, dim=1)
        class_mass = probabilities.sum(dim=0)
        class_prior = class_mass / class_mass.sum()
        return -torch.sum(probabilities * log_probabilities / class_prior, dim=1).mean()

    def objective(self, source_data, target_data) -> tuple[torch.Tensor, dict]:
        """Return the total training loss and its individual components."""
        cfg = self.config
        source_logits = self(source_data, source=True)
        target_logits = self(target_data, source=False)
        source_hidden = self.network.hidden_features(source_data.x)
        target_hidden = self.network.hidden_features(target_data.x)

        # Class weights: one-hot source labels and detached target probabilities.
        source_class_weights = F.one_hot(
            source_data.y.long(), num_classes=self.num_classes
        ).to(source_hidden.dtype)
        target_class_weights = F.softmax(target_logits.detach(), dim=1)

        operator_loss, residual_loss = self.operator_alignment_losses(
            source_hidden, target_hidden, source_data, target_data,
            source_class_weights, target_class_weights,
        )
        components = {
            "source_ce": F.nll_loss(F.log_softmax(source_logits, dim=1), source_data.y),
            "operator": operator_loss,
            "residual": residual_loss,
            "feature_alignment": sampled_mmd(
                source_hidden, target_hidden,
                cfg.feature_samples, cfg.feature_repetitions,
            ),
            "target_entropy": self.target_entropy_loss(target_logits),
        }
        opal_loss = components["operator"] + components["residual"]
        loss = (
            components["source_ce"]
            + cfg.lambda_opal * opal_loss
            + cfg.lambda_feature * components["feature_alignment"]
            + cfg.lambda_entropy * components["target_entropy"]
        )
        return loss, components
