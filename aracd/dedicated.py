"""Dedicated ARACD model definitions extracted from the author's original code.

The five classes retain the historical numerical implementation and state-dict
names. The public CLI adds validation in config/data.py rather than changing this
model. See docs/IMPLEMENTATION.md for source-versus-paper differences.
"""
from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class NoneNegClipper:
    """Keep NCDM prediction layers non-negative."""

    def __call__(self, module: nn.Module):
        if hasattr(module, "weight") and module.weight is not None:
            module.weight.data.clamp_(0)


class MotivationModule(nn.Module):
    """Affective representation module used by ARACD."""

    def __init__(self, student_n: int, knowledge_dim: int, latent_dim: int = 4, dropout: float = 0.0):
        super().__init__()
        self.student_affect = nn.Embedding(student_n, knowledge_dim)
        self.fuse = nn.Linear(2 * knowledge_dim, latent_dim)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        # No M-gate in this variant: guess/slip are driven only by affect.

    def forward(self, stu_id: torch.Tensor, k_difficulty_sigmoid: torch.Tensor) -> torch.Tensor:
        stu_affect = torch.sigmoid(self.student_affect(stu_id))
        affect = torch.sigmoid(self.fuse(torch.cat([stu_affect, k_difficulty_sigmoid], dim=1)))
        affect = self.dropout(affect)
        return affect

    @staticmethod
    def contrastive_loss(affect: torch.Tensor, label: torch.Tensor, t: float = 0.1) -> torch.Tensor:
        bsz = affect.shape[0]
        if bsz < 2:
            return torch.tensor(0.0, device=affect.device)

        sim = F.cosine_similarity(affect.unsqueeze(1), affect.unsqueeze(0), dim=2)
        sim = torch.exp(sim / t)

        label = label.view(-1, 1)
        mask_pos = label.eq(label.t()).float()
        mask_self = 1.0 - torch.eye(bsz, device=affect.device)
        sim = sim * mask_self

        positives = sim * mask_pos
        denom = sim.sum(dim=1, keepdim=True).clamp_min(1e-12)
        ratio = positives / denom
        ratio = ratio + (1.0 - mask_pos) + (1.0 - mask_self)
        loss = -torch.log(ratio.clamp_min(1e-12))
        nz = torch.count_nonzero(loss).clamp(min=1)
        return loss.sum() / nz

    @staticmethod
    def response_prototype_loss(
        affect: torch.Tensor,
        label: torch.Tensor,
        correct_proto: torch.Tensor,
        incorrect_proto: torch.Tensor,
    ) -> torch.Tensor:
        label = label.float().view(-1, 1)
        correct_proto = correct_proto.to(device=affect.device, dtype=affect.dtype).view(1, -1)
        incorrect_proto = incorrect_proto.to(device=affect.device, dtype=affect.dtype).view(1, -1)
        target = label * correct_proto + (1.0 - label) * incorrect_proto
        return F.mse_loss(affect, target)


class NCDMBackbone(nn.Module):
    """Standard NCDM backbone outputting base logit/probability."""

    def __init__(self, knowledge_n: int, exer_n: int, student_n: int):
        super().__init__()
        self.knowledge_dim = knowledge_n
        self.student_emb = nn.Embedding(student_n, knowledge_n)
        self.k_difficulty = nn.Embedding(exer_n, knowledge_n)
        self.e_difficulty = nn.Embedding(exer_n, 1)
        self.prednet_full1 = nn.Linear(knowledge_n, 512)
        self.prednet_full2 = nn.Linear(512, 256)
        self.prednet_full3 = nn.Linear(256, 1)
        self.drop_1 = nn.Dropout(0.5)
        self.drop_2 = nn.Dropout(0.5)

    def forward_logit(self, stu_id: torch.Tensor, item_id: torch.Tensor, kn_emb: torch.Tensor, return_features: bool = False):
        stat_emb = torch.sigmoid(self.student_emb(stu_id))
        k_diff = torch.sigmoid(self.k_difficulty(item_id))
        e_diff = torch.sigmoid(self.e_difficulty(item_id))

        x = e_diff * (stat_emb - k_diff) * kn_emb
        x = self.drop_1(torch.sigmoid(self.prednet_full1(x)))
        x = self.drop_2(torch.sigmoid(self.prednet_full2(x)))
        y_logit = self.prednet_full3(x).view(-1)

        if return_features:
            return y_logit, {"stat_emb": stat_emb, "k_difficulty": k_diff, "e_difficulty": e_diff}
        return y_logit


class ARACDResidualModule(nn.Module):
    """Three-layer ability residual: global, concept(attentive), personalized."""

    def __init__(
        self,
        knowledge_n: int,
        exer_n: int,
        student_n: int,
        attention_dim: int = 16,
        student_item_rank: int = 8,
        student_item_rank_scale: float = 1.5,
        concept_query_mode: str = "student_item",
        concept_query_student_scale: float = 1.0,
        concept_query_context_scale: float = 0.0,
        concept_attention_temperature: float = 1.0,
    ):
        super().__init__()
        valid_query_modes = {"student_item", "item", "item_student", "item_context", "item_student_context"}
        if concept_query_mode not in valid_query_modes:
            raise ValueError(f"concept_query_mode must be one of {sorted(valid_query_modes)}")
        if concept_attention_temperature <= 0:
            raise ValueError("concept_attention_temperature must be positive")
        self.knowledge_dim = knowledge_n
        self.student_item_rank = student_item_rank
        self.student_item_rank_scale = student_item_rank_scale
        self.concept_query_mode = concept_query_mode
        self.concept_query_student_scale = float(concept_query_student_scale)
        self.concept_query_context_scale = float(concept_query_context_scale)
        self.concept_attention_temperature = float(concept_attention_temperature)
        self.layer_scale = nn.Parameter(torch.ones(3))

        # layer-1: global residual
        self.e_bias = nn.Embedding(exer_n, 1)
        self.s_bias = nn.Embedding(student_n, 1)
        nn.init.zeros_(self.e_bias.weight)
        nn.init.zeros_(self.s_bias.weight)

        # layer-2: concept residual with attention
        self.kc_bias = nn.Parameter(torch.zeros(knowledge_n))
        self.student_kc_bias = nn.Embedding(student_n, knowledge_n)
        nn.init.zeros_(self.student_kc_bias.weight)

        self.concept_key = nn.Embedding(knowledge_n, attention_dim)
        self.student_query = nn.Embedding(student_n, attention_dim)
        self.item_query = nn.Embedding(exer_n, attention_dim)
        self.query_norm = nn.LayerNorm(attention_dim)
        nn.init.xavier_normal_(self.concept_key.weight)
        nn.init.xavier_normal_(self.student_query.weight)
        nn.init.xavier_normal_(self.item_query.weight)

        # layer-3: personalized interaction residual
        if student_item_rank > 0:
            self.student_item_left = nn.Embedding(student_n, student_item_rank)
            self.student_item_right = nn.Embedding(exer_n, student_item_rank)
            nn.init.xavier_normal_(self.student_item_left.weight)
            nn.init.zeros_(self.student_item_right.weight)

    def forward(
        self,
        stu_id: torch.Tensor,
        item_id: torch.Tensor,
        kn_emb: torch.Tensor,
        return_aux: bool = False,
        block_mask: Optional[Tuple[float, float, float, float, float]] = None,
    ):
        if block_mask is None:
            mask = torch.ones(5, device=kn_emb.device, dtype=kn_emb.dtype)
        else:
            mask = torch.as_tensor(block_mask, device=kn_emb.device, dtype=kn_emb.dtype)

        # layer-1 global
        r_item_global = self.e_bias(item_id).view(-1)
        r_student_global = self.s_bias(stu_id).view(-1)
        r_global = mask[0] * r_item_global + mask[1] * r_student_global

        # layer-2 concept (attentive)
        student_concept_value = self.student_kc_bias(stu_id)
        item_query = self.item_query(item_id)
        student_query = self.student_query(stu_id)
        if self.concept_query_mode == "student_item":
            q_input = student_query + item_query
        elif self.concept_query_mode == "item":
            q_input = item_query
        elif self.concept_query_mode == "item_student":
            q_input = item_query + self.concept_query_student_scale * student_query
        else:
            concept_count = kn_emb.sum(dim=1, keepdim=True).clamp_min(1.0)
            concept_context = (kn_emb @ self.concept_key.weight) / concept_count
            q_input = item_query + self.concept_query_context_scale * concept_context
            if self.concept_query_mode == "item_student_context":
                q_input = q_input + self.concept_query_student_scale * student_query
        q = torch.tanh(q_input)
        q = self.query_norm(q)
        scores = (q @ self.concept_key.weight.t()) / math.sqrt(float(self.concept_key.embedding_dim))
        scores = scores / self.concept_attention_temperature
        scores = scores.masked_fill(kn_emb <= 0, -1e9)
        alpha = torch.softmax(scores, dim=1)
        r_concept_shared = (alpha * self.kc_bias.unsqueeze(0)).sum(dim=1)
        r_student_concept = (alpha * student_concept_value).sum(dim=1)
        r_concept = mask[2] * r_concept_shared + mask[3] * r_student_concept

        # layer-3 personalized
        r_personal = torch.zeros_like(r_global)
        if self.student_item_rank > 0:
            fit = (self.student_item_left(stu_id) * self.student_item_right(item_id)).sum(dim=1)
            fit = fit / math.sqrt(float(self.student_item_rank))
            r_personal = mask[4] * self.student_item_rank_scale * fit

        scale = self.layer_scale
        residual = scale[0] * r_global + scale[1] * r_concept + scale[2] * r_personal

        if return_aux:
            return residual, {
                "residual_global": r_global,
                "residual_item_global": r_item_global,
                "residual_student_global": r_student_global,
                "residual_concept": r_concept,
                "residual_concept_shared": r_concept_shared,
                "residual_student_concept": r_student_concept,
                "residual_personal": r_personal,
                "residual_layer_scale": scale,
                "residual_block_mask": mask,
                "concept_query_student_scale": torch.as_tensor(self.concept_query_student_scale, device=kn_emb.device, dtype=kn_emb.dtype),
                "concept_query_context_scale": torch.as_tensor(self.concept_query_context_scale, device=kn_emb.device, dtype=kn_emb.dtype),
                "concept_attention_temperature": torch.as_tensor(self.concept_attention_temperature, device=kn_emb.device, dtype=kn_emb.dtype),
                "attention_alpha": alpha,
            }
        return residual


class ARACDNet(nn.Module):
    """Main ARACD model with NCDM backbone and no decorrelation module."""

    def __init__(
        self,
        knowledge_n: int,
        exer_n: int,
        student_n: int,
        affect_latent_dim: int = 4,
        attention_dim: int = 16,
        student_item_rank: int = 8,
        student_item_rank_scale: float = 1.5,
        guess_cap: float = 0.4,
        slip_cap: float = 0.4,
        affect_dropout: float = 0.0,
        use_ability_residual: bool = True,
        use_guess_slip: bool = True,
        residual_block_mask: Optional[Tuple[float, float, float, float, float]] = None,
        residual_dropout: float = 0.0,
        residual_logit_bound: float = 0.0,
        base_logit_bound: float = 0.0,
        residual_route: str = "base",
        residual_to_gs_alpha: float = 0.0,
        concept_query_mode: str = "student_item",
        concept_query_student_scale: float = 1.0,
        concept_query_context_scale: float = 0.0,
        concept_attention_temperature: float = 1.0,
    ):
        super().__init__()
        self.use_ability_residual = use_ability_residual
        self.use_guess_slip = use_guess_slip
        if residual_dropout < 0 or residual_dropout >= 1:
            raise ValueError("residual_dropout must be in [0, 1)")
        self.residual_dropout = residual_dropout
        if residual_logit_bound < 0:
            raise ValueError("residual_logit_bound must be non-negative")
        self.residual_logit_bound = residual_logit_bound
        if base_logit_bound < 0:
            raise ValueError("base_logit_bound must be non-negative")
        self.base_logit_bound = base_logit_bound
        if residual_route not in {"base", "gs"}:
            raise ValueError("residual_route must be either 'base' or 'gs'")
        self.residual_route = residual_route
        if residual_to_gs_alpha < 0:
            raise ValueError("residual_to_gs_alpha must be non-negative")
        self.residual_to_gs_alpha = residual_to_gs_alpha
        if residual_block_mask is not None and len(residual_block_mask) != 5:
            raise ValueError("residual_block_mask must contain five values: item, student, concept, student-concept, student-item")
        self.residual_block_mask = residual_block_mask
        self.backbone = NCDMBackbone(knowledge_n, exer_n, student_n)
        self.residual = ARACDResidualModule(
            knowledge_n, exer_n, student_n,
            attention_dim=attention_dim,
            student_item_rank=student_item_rank,
            student_item_rank_scale=student_item_rank_scale,
            concept_query_mode=concept_query_mode,
            concept_query_student_scale=concept_query_student_scale,
            concept_query_context_scale=concept_query_context_scale,
            concept_attention_temperature=concept_attention_temperature,
        )
        self.motivation = MotivationModule(student_n, knowledge_n, latent_dim=affect_latent_dim, dropout=affect_dropout)
        self.guess_head = nn.Linear(affect_latent_dim, 1)
        self.slip_head = nn.Linear(affect_latent_dim, 1)
        self.guess_cap = guess_cap
        self.slip_cap = slip_cap

    def forward(self, stu_id: torch.Tensor, item_id: torch.Tensor, kn_emb: torch.Tensor, return_aux: bool = False):
        y_logit, features = self.backbone.forward_logit(stu_id, item_id, kn_emb, return_features=True)
        if self.use_ability_residual:
            r_ability, r_aux = self.residual(stu_id, item_id, kn_emb, return_aux=True, block_mask=self.residual_block_mask)
            if self.training and self.residual_dropout > 0:
                keep_prob = 1.0 - self.residual_dropout
                keep_mask = torch.empty_like(r_ability).bernoulli_(keep_prob).div(keep_prob)
                r_ability = r_ability * keep_mask
            if self.residual_logit_bound > 0:
                bound = float(self.residual_logit_bound)
                r_ability = bound * torch.tanh(r_ability / bound)
        else:
            r_ability = torch.zeros_like(y_logit)
            zero_residual = torch.zeros_like(y_logit)
            r_aux = {
                "residual_global": zero_residual,
                "residual_item_global": zero_residual,
                "residual_student_global": zero_residual,
                "residual_concept": zero_residual,
                "residual_concept_shared": zero_residual,
                "residual_student_concept": zero_residual,
                "residual_personal": zero_residual,
                "residual_layer_scale": torch.zeros_like(self.residual.layer_scale),
                "residual_block_mask": torch.zeros(5, device=y_logit.device, dtype=y_logit.dtype),
                "attention_alpha": torch.zeros_like(kn_emb),
            }
        if self.residual_route == "base":
            y_logit = y_logit + r_ability
        if self.base_logit_bound > 0:
            bound = float(self.base_logit_bound)
            y_logit = bound * torch.tanh(y_logit / bound)
        base_prob = torch.clamp(torch.sigmoid(y_logit), 1e-6, 1 - 1e-6)

        affect = self.motivation(stu_id, features["k_difficulty"])
        if self.use_guess_slip:
            guess_raw = torch.sigmoid(self.guess_head(affect)).squeeze(-1) * self.guess_cap
            slip_raw = torch.sigmoid(self.slip_head(affect)).squeeze(-1) * self.slip_cap
            if self.residual_route == "gs" and self.use_ability_residual and self.residual_to_gs_alpha > 0:
                smooth_abs_residual = torch.sqrt(r_ability.pow(2) + 1e-6)
                residual_pos = 0.5 * (r_ability + smooth_abs_residual)
                residual_neg = 0.5 * (-r_ability + smooth_abs_residual)
                residual_to_guess = self.residual_to_gs_alpha * residual_pos * (1.0 - base_prob)
                residual_to_slip = self.residual_to_gs_alpha * residual_neg * base_prob
                guess = torch.clamp(guess_raw + residual_to_guess, 0.0, self.guess_cap)
                slip = torch.clamp(slip_raw + residual_to_slip, 0.0, self.slip_cap)
            else:
                residual_to_guess = torch.zeros_like(base_prob)
                residual_to_slip = torch.zeros_like(base_prob)
                guess = guess_raw
                slip = slip_raw
            pred = torch.clamp((1.0 - slip) * base_prob + guess * (1.0 - base_prob), 1e-6, 1 - 1e-6)
        else:
            guess_raw = torch.zeros_like(base_prob)
            slip_raw = torch.zeros_like(base_prob)
            residual_to_guess = torch.zeros_like(base_prob)
            residual_to_slip = torch.zeros_like(base_prob)
            guess = torch.zeros_like(base_prob)
            slip = torch.zeros_like(base_prob)
            pred = base_prob

        if not return_aux:
            return pred

        aux = {
            "Y_logit": y_logit,
            "Y_": base_prob,
            "affect": affect,
            "guess": guess,
            "slip": slip,
            "guess_raw": guess_raw,
            "slip_raw": slip_raw,
            "residual_to_guess": residual_to_guess,
            "residual_to_slip": residual_to_slip,
            **features,
            **r_aux,
            "ability_residual": r_ability,
        }
        return pred, aux

    def apply_clipper(self):
        clipper = NoneNegClipper()
        self.backbone.prednet_full1.apply(clipper)
        self.backbone.prednet_full2.apply(clipper)
        self.backbone.prednet_full3.apply(clipper)