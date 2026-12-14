"""The historical Dedicated multi-backbone wrapper and a validated factory."""
from __future__ import annotations

import torch
import torch.nn as nn

from .backbones import build_backbone
from .config import ModelConfig
from .dedicated import ARACDNet, ARACDResidualModule, MotivationModule


class DedicatedARACDBackboneWrapper(nn.Module):
    """Backbone + dedicated ARACD residual and affective guess/slip heads."""

    def __init__(
        self,
        backbone: nn.Module,
        knowledge_n: int,
        item_n: int,
        user_n: int,
        affect_latent_dim: int,
        attention_dim: int,
        student_item_rank: int,
        student_item_rank_scale: float,
        guess_cap: float,
        slip_cap: float,
        affect_dropout: float,
        concept_query_mode: str,
        concept_query_student_scale: float,
        concept_query_context_scale: float,
        concept_attention_temperature: float,
    ):
        super().__init__()
        self.backbone = backbone
        self.residual = ARACDResidualModule(
            knowledge_n,
            item_n,
            user_n,
            attention_dim=attention_dim,
            student_item_rank=student_item_rank,
            student_item_rank_scale=student_item_rank_scale,
            concept_query_mode=concept_query_mode,
            concept_query_student_scale=concept_query_student_scale,
            concept_query_context_scale=concept_query_context_scale,
            concept_attention_temperature=concept_attention_temperature,
        )
        self.motivation = MotivationModule(user_n, knowledge_n, latent_dim=affect_latent_dim, dropout=affect_dropout)
        self.guess_head = nn.Linear(affect_latent_dim, 1)
        self.slip_head = nn.Linear(affect_latent_dim, 1)
        self.guess_cap = float(guess_cap)
        self.slip_cap = float(slip_cap)

    def forward(self, stu_id, item_id, kn_emb, return_aux=False):
        y_logit, features = self.backbone.forward_logit(stu_id, item_id, kn_emb, return_features=True)
        residual, residual_aux = self.residual(stu_id, item_id, kn_emb, return_aux=True)
        y_logit = y_logit + residual
        base_prob = torch.clamp(torch.sigmoid(y_logit), 1e-6, 1.0 - 1e-6)

        affect = self.motivation(stu_id.view(-1), features["k_difficulty"])
        guess = torch.sigmoid(self.guess_head(affect)).squeeze(-1) * self.guess_cap
        slip = torch.sigmoid(self.slip_head(affect)).squeeze(-1) * self.slip_cap
        pred = torch.clamp((1.0 - slip) * base_prob + guess * (1.0 - base_prob), 1e-6, 1.0 - 1e-6)
        if not return_aux:
            return pred

        aux = dict(features)
        aux.update(residual_aux)
        aux.update(
            {
                "Y_logit": y_logit,
                "Y_": base_prob,
                "affect": affect,
                "guess": guess,
                "slip": slip,
                "ability_residual": residual,
            }
        )
        return pred, aux

    def apply_clipper(self):
        if hasattr(self.backbone, "apply_clipper"):
            self.backbone.apply_clipper()


ABLATIONS = {
    "full": (1., 1., 1., 1., 1.),
    "only_student_item": (1., 1., 0., 0., 1.),
    "only_concept": (0., 0., 1., 1., 0.),
    "no_residual": (0., 0., 0., 0., 0.),
    "backbone_only": (0., 0., 0., 0., 0.),
}


def build_model(config: ModelConfig, knowledge_n: int, item_n: int, user_n: int, item_q: torch.Tensor) -> nn.Module:
    """Select an explicit historical construction path; never silently swap it."""
    config.validate()
    for count in (knowledge_n, item_n, user_n):
        if type(count) is not int or count <= 0:
            raise ValueError("Model dimensions must be positive integers")
    if item_q.shape != (item_n, knowledge_n):
        raise ValueError("Q-matrix shape must match item/concept counts")
    common = {
        name: getattr(config, name)
        for name in (
            "affect_latent_dim", "attention_dim", "student_item_rank", "student_item_rank_scale",
            "guess_cap", "slip_cap", "affect_dropout", "concept_query_mode",
            "concept_query_student_scale", "concept_query_context_scale", "concept_attention_temperature",
        )
    }
    if config.implementation == "native":
        if config.ablation in {"only_concept", "no_residual", "backbone_only"}:
            common["student_item_rank"] = 0
        return ARACDNet(
            knowledge_n, item_n, user_n, **common,
            use_ability_residual=config.ablation not in {"no_residual", "backbone_only"},
            use_guess_slip=config.ablation != "backbone_only",
            residual_block_mask=ABLATIONS[config.ablation],
        )
    if config.ablation != "full":
        raise ValueError("Historical wrapper is full-model only; use native NCDM for the four ablations")
    backbone = build_backbone(config.backbone, knowledge_n, item_n, user_n, item_q)
    return DedicatedARACDBackboneWrapper(backbone, knowledge_n, item_n, user_n, **common)