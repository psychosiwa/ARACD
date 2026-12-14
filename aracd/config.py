"""Explicit, serializable configuration without machine-specific defaults."""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, fields
from pathlib import Path


@dataclass
class ModelConfig:
    backbone: str = "NCDM"
    implementation: str = "native"
    ablation: str = "full"
    affect_latent_dim: int = 4
    attention_dim: int = 16
    student_item_rank: int = 1024
    student_item_rank_scale: float = 1.5
    guess_cap: float = 0.4
    slip_cap: float = 0.4
    affect_dropout: float = 0.0
    concept_query_mode: str = "student_item"
    concept_query_student_scale: float = 1.0
    concept_query_context_scale: float = 0.0
    concept_attention_temperature: float = 1.0

    def validate(self):
        if self.backbone not in {"DINA", "IRT", "MIRT", "NCDM", "RCD", "SCD", "RCD_LITE", "SCD_LITE"}:
            raise ValueError("Unknown backbone")
        if self.implementation not in {"native", "wrapper"}:
            raise ValueError("implementation must be native or wrapper")
        if self.implementation == "native" and self.backbone != "NCDM":
            raise ValueError("native is the original NCDM ARACDNet; other backbones require wrapper")
        if self.ablation not in {"full", "only_student_item", "only_concept", "no_residual", "backbone_only"}:
            raise ValueError("Unknown ablation")
        positive_int("affect_latent_dim", self.affect_latent_dim)
        positive_int("attention_dim", self.attention_dim)
        nonnegative_int("student_item_rank", self.student_item_rank)
        for name in ("student_item_rank_scale", "guess_cap", "slip_cap", "affect_dropout", "concept_query_student_scale", "concept_query_context_scale", "concept_attention_temperature"):
            finite_number(name, getattr(self, name))
        if self.student_item_rank_scale < 0:
            raise ValueError("student_item_rank_scale must be nonnegative")
        if not (0 <= self.guess_cap <= 1 and 0 <= self.slip_cap <= 1):
            raise ValueError("guess_cap/slip_cap must be in [0,1]")
        if not 0 <= self.affect_dropout < 1:
            raise ValueError("affect_dropout must be in [0,1)")
        if self.concept_attention_temperature <= 0:
            raise ValueError("concept_attention_temperature must be positive")
        if self.concept_query_mode not in {"student_item", "item", "item_student", "item_context", "item_student_context"}:
            raise ValueError("Invalid concept_query_mode")


@dataclass
class TrainConfig:
    mode: str = "supervised"
    epochs: int = 35
    patience: int = 5
    batch_size: int = 512
    learning_rate: float = 5e-4
    weight_decay: float = 0.0
    affect_weight: float = 1.0
    contrastive_weight: float = 1.0
    contrastive_temperature: float = 0.1
    contrastive_max_samples: int = 256
    grad_clip: float = 0.0
    seed: int = 0
    device: str = "auto"
    num_threads: int = 1
    deterministic: bool = False

    def validate(self):
        if self.mode not in {"supervised", "contrastive", "response_only"}:
            raise ValueError("mode must be supervised, contrastive or response_only")
        for name in ("epochs", "batch_size", "num_threads"):
            positive_int(name, getattr(self, name))
        for name in ("patience", "seed"):
            nonnegative_int(name, getattr(self, name))
        positive_int("contrastive_max_samples", self.contrastive_max_samples)
        if self.contrastive_max_samples < 2:
            raise ValueError("contrastive_max_samples must be at least 2")
        for name in ("learning_rate", "weight_decay", "affect_weight", "contrastive_weight", "contrastive_temperature", "grad_clip"):
            value = getattr(self, name)
            finite_number(name, value)
            if value < 0:
                raise ValueError(f"{name} must be nonnegative")
        if self.learning_rate <= 0:
            raise ValueError("learning_rate must be positive")
        # The preserved legacy loss explicitly exponentiates similarities in fp32.
        if self.contrastive_temperature < 0.02:
            raise ValueError("contrastive_temperature must be >=0.02 for the preserved fp32 loss")
        if self.device not in {"auto", "cpu", "cuda"}:
            raise ValueError("device must be auto, cpu or cuda")
        if type(self.deterministic) is not bool:
            raise ValueError("deterministic must be boolean")


@dataclass
class ExperimentConfig:
    model: ModelConfig
    training: TrainConfig

    def validate(self):
        self.model.validate()
        self.training.validate()
        if self.model.ablation == "backbone_only" and self.training.mode != "response_only":
            raise ValueError("backbone_only requires response_only training")

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, values: dict):
        if not isinstance(values, dict) or set(values) != {"model", "training"}:
            raise ValueError("Config requires exactly model and training sections")
        parts = []
        for name, config_type in (("model", ModelConfig), ("training", TrainConfig)):
            raw = values[name]
            allowed = {f.name for f in fields(config_type)}
            if not isinstance(raw, dict) or set(raw) - allowed:
                raise ValueError(f"Unknown fields in {name} configuration")
            parts.append(config_type(**raw))
        result = cls(*parts)
        result.validate()
        return result

    @classmethod
    def load(cls, path: str | Path):
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def finite_number(name, value):
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")


def positive_int(name, value):
    if type(value) is not int or value <= 0:
        raise ValueError(f"{name} must be a positive integer")


def nonnegative_int(name, value):
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer")