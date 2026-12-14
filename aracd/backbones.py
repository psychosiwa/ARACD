"""Standalone cognitive-diagnosis backbones extracted from user-owned sources.

Provenance: the helpers and DINA/IRT/MIRT/RCD/SCD classes come from the
legacy multibackbone runner; NCDMNet comes from the legacy NCDM module.
Class docstrings, parameter names, initialization, and method bodies are
retained verbatim, including historical compatibility wording. No legacy
runner or unrelated plugin is imported.

RCD/RCD_LITE and SCD/SCD_LITE are local lightweight approximations, NOT
official repository implementations. DINA is the legacy differentiable
variant, not the classical discrete estimator. MIRT uses the legacy
Q-constrained sigmoid mastery/difficulty-gap parameterization, not a claim
of canonical MIRT equivalence. Original class names retain state compatibility.
NCDM always selects the original standalone NCDMNet for wrapper composition,
not the ARACD native backbone; wrapper/native selection belongs to the caller.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


__all__ = [
    "_prob_to_logit",
    "NoneNegClipper",
    "DINABackbone",
    "IRTBackbone",
    "MIRTBackbone",
    "RCDBackbone",
    "SCDBackbone",
    "NCDMNet",
    "BACKBONE_REGISTRY",
    "build_backbone",
]


def _prob_to_logit(prob: torch.Tensor) -> torch.Tensor:
    prob = torch.clamp(prob, 1e-6, 1.0 - 1e-6)
    return torch.log(prob / (1.0 - prob))


class NoneNegClipper:
    def __call__(self, module):
        if hasattr(module, "weight"):
            module.weight.data.clamp_(0.0)


class DINABackbone(nn.Module):
    """Differentiable DINA backbone with learnable mastery, guess, and slip."""

    def __init__(self, knowledge_n: int, exer_n: int, student_n: int, item_q: torch.Tensor):
        super().__init__()
        self.knowledge_dim = knowledge_n
        self.exer_n = exer_n
        self.emb_num = student_n
        self.student_mastery = nn.Embedding(student_n, knowledge_n)
        self.guess = nn.Embedding(exer_n, 1)
        self.slip = nn.Embedding(exer_n, 1)
        self.e_difficulty = nn.Embedding(exer_n, 1)
        self.register_buffer("item_q", item_q.float())
        nn.init.xavier_normal_(self.student_mastery.weight)
        nn.init.constant_(self.guess.weight, -1.3862944)
        nn.init.constant_(self.slip.weight, -1.3862944)
        nn.init.zeros_(self.e_difficulty.weight)

    def _features(self, stu_id, input_exercise):
        stu_id = stu_id.view(-1)
        input_exercise = input_exercise.view(-1)
        stat_emb = torch.sigmoid(self.student_mastery(stu_id))
        item_q = self.item_q[input_exercise]
        return {
            "stat_emb": stat_emb,
            "k_difficulty": item_q,
            "e_difficulty": torch.sigmoid(self.e_difficulty(input_exercise)),
        }

    def forward_logit(self, stu_id, input_exercise, input_knowledge_point, return_features=False):
        features = self._features(stu_id, input_exercise)
        mastery = features["stat_emb"].clamp(1e-5, 1.0 - 1e-5)
        required = input_knowledge_point.float()
        eta = torch.exp((required * torch.log(mastery)).sum(dim=1))
        guess = torch.sigmoid(self.guess(input_exercise.view(-1))).view(-1)
        slip = torch.sigmoid(self.slip(input_exercise.view(-1))).view(-1)
        prob = eta * (1.0 - slip) + (1.0 - eta) * guess
        y_logit = _prob_to_logit(prob)
        if return_features:
            return y_logit, features
        return y_logit

    def forward(self, stu_id, input_exercise, input_knowledge_point, return_aux=False):
        y_logit, features = self.forward_logit(stu_id, input_exercise, input_knowledge_point, True)
        y_pred = torch.clamp(torch.sigmoid(y_logit), 1e-6, 1.0 - 1e-6)
        if return_aux:
            aux = dict(features)
            aux["Y_logit"] = y_logit
            aux["Y_"] = y_pred
            return y_pred, aux
        return y_pred

    def apply_clipper(self):
        return None


class IRTBackbone(nn.Module):
    """Two-parameter IRT backbone with MAP-compatible feature adapters."""

    def __init__(self, knowledge_n: int, exer_n: int, student_n: int):
        super().__init__()
        self.knowledge_dim = knowledge_n
        self.theta = nn.Embedding(student_n, 1)
        self.beta = nn.Embedding(exer_n, 1)
        self.disc = nn.Embedding(exer_n, 1)
        self.student_state = nn.Embedding(student_n, knowledge_n)
        self.item_kdiff = nn.Embedding(exer_n, knowledge_n)
        nn.init.zeros_(self.theta.weight)
        nn.init.zeros_(self.beta.weight)
        nn.init.xavier_normal_(self.student_state.weight)
        nn.init.xavier_normal_(self.item_kdiff.weight)

    def forward_logit(self, stu_id, input_exercise, input_knowledge_point, return_features=False):
        stu_id = stu_id.view(-1)
        input_exercise = input_exercise.view(-1)
        theta = self.theta(stu_id).view(-1)
        beta = self.beta(input_exercise).view(-1)
        disc = F.softplus(self.disc(input_exercise).view(-1)) + 1e-3
        y_logit = disc * (theta - beta)
        if return_features:
            return y_logit, {
                "stat_emb": torch.sigmoid(self.student_state(stu_id)),
                "k_difficulty": torch.sigmoid(self.item_kdiff(input_exercise)),
                "e_difficulty": torch.sigmoid(self.disc(input_exercise)),
            }
        return y_logit

    def forward(self, stu_id, input_exercise, input_knowledge_point, return_aux=False):
        y_logit, features = self.forward_logit(stu_id, input_exercise, input_knowledge_point, True)
        y_pred = torch.clamp(torch.sigmoid(y_logit), 1e-6, 1.0 - 1e-6)
        if return_aux:
            aux = dict(features)
            aux["Y_logit"] = y_logit
            aux["Y_"] = y_pred
            return y_pred, aux
        return y_pred

    def apply_clipper(self):
        return None


class MIRTBackbone(nn.Module):
    """Q-matrix constrained multidimensional IRT backbone."""

    def __init__(self, knowledge_n: int, exer_n: int, student_n: int):
        super().__init__()
        self.knowledge_dim = knowledge_n
        self.student_emb = nn.Embedding(student_n, knowledge_n)
        self.k_difficulty = nn.Embedding(exer_n, knowledge_n)
        self.e_difficulty = nn.Embedding(exer_n, 1)
        self.item_bias = nn.Embedding(exer_n, 1)
        nn.init.xavier_normal_(self.student_emb.weight)
        nn.init.xavier_normal_(self.k_difficulty.weight)
        nn.init.zeros_(self.item_bias.weight)

    def forward_logit(self, stu_id, input_exercise, input_knowledge_point, return_features=False):
        stu_id = stu_id.view(-1)
        input_exercise = input_exercise.view(-1)
        features = {
            "stat_emb": torch.sigmoid(self.student_emb(stu_id)),
            "k_difficulty": torch.sigmoid(self.k_difficulty(input_exercise)),
            "e_difficulty": torch.sigmoid(self.e_difficulty(input_exercise)),
        }
        k_count = input_knowledge_point.sum(dim=1).clamp_min(1.0)
        mastery_gap = (features["stat_emb"] - features["k_difficulty"]) * input_knowledge_point
        y_logit = features["e_difficulty"].view(-1) * mastery_gap.sum(dim=1) / torch.sqrt(k_count)
        y_logit = y_logit + self.item_bias(input_exercise).view(-1)
        if return_features:
            return y_logit, features
        return y_logit

    def forward(self, stu_id, input_exercise, input_knowledge_point, return_aux=False):
        y_logit, features = self.forward_logit(stu_id, input_exercise, input_knowledge_point, True)
        y_pred = torch.clamp(torch.sigmoid(y_logit), 1e-6, 1.0 - 1e-6)
        if return_aux:
            aux = dict(features)
            aux["Y_logit"] = y_logit
            aux["Y_"] = y_pred
            return y_pred, aux
        return y_pred

    def apply_clipper(self):
        return None


# RCD / RCD_LITE: local lightweight approximation, not the official RCD model.
class RCDBackbone(nn.Module):
    """RCD-style relation-map diagnosis backbone without DGL dependency."""

    def __init__(self, knowledge_n: int, exer_n: int, student_n: int, item_q: torch.Tensor):
        super().__init__()
        self.knowledge_dim = knowledge_n
        self.exer_n = exer_n
        self.emb_num = student_n
        self.student_emb = nn.Embedding(student_n, knowledge_n)
        self.exercise_emb = nn.Embedding(exer_n, knowledge_n)
        self.knowledge_emb = nn.Embedding(knowledge_n, knowledge_n)
        self.prednet_full1 = nn.Linear(2 * knowledge_n, knowledge_n, bias=False)
        self.prednet_full2 = nn.Linear(2 * knowledge_n, knowledge_n, bias=False)
        self.prednet_full3 = nn.Linear(knowledge_n, 1)
        self.register_buffer("item_q", item_q.float())
        for name, param in self.named_parameters():
            if "weight" in name and param.dim() >= 2:
                nn.init.xavier_normal_(param)

    def _relation_enhance(self, input_exercise):
        q = self.item_q[input_exercise.view(-1)]
        k_count = q.sum(dim=1, keepdim=True).clamp_min(1.0)
        concept_bank = self.knowledge_emb.weight
        concept_context = q @ concept_bank / k_count
        exercise = self.exercise_emb(input_exercise.view(-1)) + concept_context
        return q, concept_context, exercise

    def forward_logit(self, stu_id, input_exercise, input_knowledge_point, return_features=False):
        stu_id = stu_id.view(-1)
        q, concept_context, exercise = self._relation_enhance(input_exercise)
        student = self.student_emb(stu_id)
        concept_bank = self.knowledge_emb.weight
        batch_size = student.shape[0]
        stu_vector = student.unsqueeze(1).expand(batch_size, self.knowledge_dim, self.knowledge_dim)
        exer_vector = exercise.unsqueeze(1).expand(batch_size, self.knowledge_dim, self.knowledge_dim)
        kn_vector = concept_bank.unsqueeze(0).expand(batch_size, self.knowledge_dim, self.knowledge_dim)
        preference = torch.sigmoid(self.prednet_full1(torch.cat((stu_vector, kn_vector), dim=2)))
        diff = torch.sigmoid(self.prednet_full2(torch.cat((exer_vector, kn_vector), dim=2)))
        concept_prob = torch.sigmoid(self.prednet_full3(preference - diff)).squeeze(-1)
        k_count = input_knowledge_point.sum(dim=1).clamp_min(1.0)
        prob = (concept_prob * input_knowledge_point).sum(dim=1) / k_count
        y_logit = _prob_to_logit(prob)
        if return_features:
            return y_logit, {
                "stat_emb": torch.sigmoid(student),
                "k_difficulty": torch.sigmoid(concept_context),
                "e_difficulty": torch.sigmoid(exercise.mean(dim=1, keepdim=True)),
            }
        return y_logit

    def forward(self, stu_id, input_exercise, input_knowledge_point, return_aux=False):
        y_logit, features = self.forward_logit(stu_id, input_exercise, input_knowledge_point, True)
        y_pred = torch.clamp(torch.sigmoid(y_logit), 1e-6, 1.0 - 1e-6)
        if return_aux:
            aux = dict(features)
            aux["Y_logit"] = y_logit
            aux["Y_"] = y_pred
            return y_pred, aux
        return y_pred

    def apply_clipper(self):
        clipper = NoneNegClipper()
        self.prednet_full1.apply(clipper)
        self.prednet_full2.apply(clipper)
        self.prednet_full3.apply(clipper)


# SCD / SCD_LITE: local lightweight approximation, not the official SCD model.
class SCDBackbone(nn.Module):
    """SCD-style graph contrastive diagnosis backbone without DGL dependency."""

    def __init__(self, knowledge_n: int, exer_n: int, student_n: int, item_q: torch.Tensor, dropout=0.2):
        super().__init__()
        self.knowledge_dim = knowledge_n
        self.exer_n = exer_n
        self.emb_num = student_n
        self.dropout = nn.Dropout(dropout)
        self.student_emb = nn.Embedding(student_n, knowledge_n)
        self.exercise_emb = nn.Embedding(exer_n, knowledge_n)
        self.knowledge_emb = nn.Embedding(knowledge_n, knowledge_n)
        self.student_gate = nn.Linear(2 * knowledge_n, knowledge_n)
        self.exercise_gate = nn.Linear(2 * knowledge_n, knowledge_n)
        self.prednet_full1 = nn.Linear(knowledge_n, knowledge_n, bias=False)
        self.prednet_full2 = nn.Linear(knowledge_n, knowledge_n, bias=False)
        self.prednet_full3 = nn.Linear(knowledge_n, knowledge_n)
        self.register_buffer("item_q", item_q.float())
        for name, param in self.named_parameters():
            if "weight" in name and param.dim() >= 2:
                nn.init.xavier_normal_(param)

    @staticmethod
    def contrastive_loss(h1: torch.Tensor, h2: torch.Tensor, temperature=0.5):
        if h1.shape[0] > 256:
            h1 = h1[:256]
            h2 = h2[:256]
        if h1.shape[0] < 2:
            return h1.new_tensor(0.0)
        z1 = F.normalize(h1, dim=1)
        z2 = F.normalize(h2, dim=1)
        sim = torch.exp(F.cosine_similarity(z1.unsqueeze(1), z2.unsqueeze(0), dim=2) / temperature)
        pos = torch.diag(sim)
        denom = sim.sum(dim=1).clamp_min(1e-12)
        return (-torch.log(pos / denom)).mean()

    def _features(self, stu_id, input_exercise):
        stu_id = stu_id.view(-1)
        input_exercise = input_exercise.view(-1)
        q = self.item_q[input_exercise]
        k_count = q.sum(dim=1, keepdim=True).clamp_min(1.0)
        concept_context = q @ self.knowledge_emb.weight / k_count
        raw_student = self.student_emb(stu_id)
        raw_exercise = self.exercise_emb(input_exercise)
        student = raw_student + torch.tanh(self.student_gate(torch.cat([raw_student, concept_context], dim=1)))
        exercise = raw_exercise + torch.tanh(self.exercise_gate(torch.cat([raw_exercise, concept_context], dim=1)))
        return q, concept_context, student, exercise

    def forward_logit(self, stu_id, input_exercise, input_knowledge_point, return_features=False):
        q, concept_context, student, exercise = self._features(stu_id, input_exercise)
        preference = torch.sigmoid(self.prednet_full1(student))
        diff = torch.sigmoid(self.prednet_full2(exercise))
        concept_prob = torch.sigmoid(self.prednet_full3(preference - diff))
        k_count = input_knowledge_point.sum(dim=1).clamp_min(1.0)
        prob = (concept_prob * input_knowledge_point).sum(dim=1) / k_count
        y_logit = _prob_to_logit(prob)
        if return_features:
            features = {
                "stat_emb": torch.sigmoid(student),
                "k_difficulty": torch.sigmoid(concept_context),
                "e_difficulty": torch.sigmoid(exercise.mean(dim=1, keepdim=True)),
            }
            if self.training:
                s1 = self.dropout(student)
                s2 = self.dropout(student)
                e1 = self.dropout(exercise)
                e2 = self.dropout(exercise)
                features["scd_contrastive"] = 0.5 * (
                    self.contrastive_loss(s1, s2) + self.contrastive_loss(e1, e2)
                )
            return y_logit, features
        return y_logit

    def forward(self, stu_id, input_exercise, input_knowledge_point, return_aux=False):
        y_logit, features = self.forward_logit(stu_id, input_exercise, input_knowledge_point, True)
        y_pred = torch.clamp(torch.sigmoid(y_logit), 1e-6, 1.0 - 1e-6)
        if return_aux:
            aux = dict(features)
            aux["Y_logit"] = y_logit
            aux["Y_"] = y_pred
            return y_pred, aux
        return y_pred

    def apply_clipper(self):
        clipper = NoneNegClipper()
        self.prednet_full1.apply(clipper)
        self.prednet_full2.apply(clipper)
        self.prednet_full3.apply(clipper)


class NCDMNet(nn.Module):
    """Plain NCDM backbone: ability/difficulty interaction -> Y_.

    This class intentionally has no Motivation, Prompt, guess/slip correction,
    or student-item residuals. It can be trained or inspected as NCDM alone.
    """

    def __init__(self, knowledge_n, exer_n, student_n):
        super().__init__()
        self.knowledge_dim = knowledge_n
        self.exer_n = exer_n
        self.emb_num = student_n
        self.stu_dim = self.knowledge_dim
        self.prednet_input_len = self.knowledge_dim
        self.prednet_len1, self.prednet_len2 = 512, 256

        self.student_emb = nn.Embedding(self.emb_num, self.stu_dim)
        self.k_difficulty = nn.Embedding(self.exer_n, self.knowledge_dim)
        self.e_difficulty = nn.Embedding(self.exer_n, 1)
        self.prednet_full1 = nn.Linear(self.prednet_input_len, self.prednet_len1)
        self.drop_1 = nn.Dropout(p=0.5)
        self.prednet_full2 = nn.Linear(self.prednet_len1, self.prednet_len2)
        self.drop_2 = nn.Dropout(p=0.5)
        self.prednet_full3 = nn.Linear(self.prednet_len2, 1)

    def forward_features(self, stu_id, input_exercise):
        stu_id = stu_id.view(-1)
        input_exercise = input_exercise.view(-1)
        stat_emb = torch.sigmoid(self.student_emb(stu_id))
        k_difficulty = torch.sigmoid(self.k_difficulty(input_exercise))
        e_difficulty = torch.sigmoid(self.e_difficulty(input_exercise))
        return {
            'stat_emb': stat_emb,
            'k_difficulty': k_difficulty,
            'e_difficulty': e_difficulty,
        }

    def forward_logit(self, stu_id, input_exercise, input_knowledge_point,
                      return_features=False):
        features = self.forward_features(stu_id, input_exercise)
        input_x = (features['e_difficulty']
                   * (features['stat_emb'] - features['k_difficulty'])
                   * input_knowledge_point)
        input_x = self.drop_1(torch.sigmoid(self.prednet_full1(input_x)))
        input_x = self.drop_2(torch.sigmoid(self.prednet_full2(input_x)))
        y_logit = self.prednet_full3(input_x).view(-1)
        if return_features:
            return y_logit, features
        return y_logit

    def forward(self, stu_id, input_exercise, input_knowledge_point,
                return_aux=False):
        y_logit, features = self.forward_logit(
            stu_id, input_exercise, input_knowledge_point,
            return_features=True,
        )
        y_pred = torch.clamp(torch.sigmoid(y_logit), 1e-6, 1.0 - 1e-6)
        if return_aux:
            features = dict(features)
            features['Y_logit'] = y_logit
            features['Y_'] = y_pred
            return y_pred, features
        return y_pred

    def apply_clipper(self):
        clipper = NoneNegClipper()
        self.prednet_full1.apply(clipper)
        self.prednet_full2.apply(clipper)
        self.prednet_full3.apply(clipper)


BACKBONE_REGISTRY: dict[str, type[nn.Module]] = {
    "DINA": DINABackbone,
    "IRT": IRTBackbone,
    "MIRT": MIRTBackbone,
    "NCDM": NCDMNet,
    "RCD": RCDBackbone,
    "SCD": SCDBackbone,
    "RCD_LITE": RCDBackbone,
    "SCD_LITE": SCDBackbone,
}


def build_backbone(name, knowledge_n, item_n, user_n, item_q):
    """Build an unchanged legacy backbone after validating counts and Q shape.

    Names are case-insensitive. RCD_LITE/SCD_LITE are explicit aliases for
    the local RCD/SCD approximations. NCDM returns the standalone NCDMNet.
    The Q tensor must have shape (item_n, knowledge_n), even for backbones
    that do not store it. Its values and dtype are not changed here.
    """
    if not isinstance(name, str) or name.upper() not in BACKBONE_REGISTRY:
        choices = ", ".join(BACKBONE_REGISTRY)
        raise ValueError(f"Unknown backbone {name!r}; expected one of: {choices}")

    for count_name, count in (
        ("knowledge_n", knowledge_n),
        ("item_n", item_n),
        ("user_n", user_n),
    ):
        if isinstance(count, bool) or not isinstance(count, int) or count <= 0:
            raise ValueError(f"{count_name} must be a positive integer")

    if not isinstance(item_q, torch.Tensor) or item_q.shape != (item_n, knowledge_n):
        raise ValueError(f"item_q must be a tensor with shape ({item_n}, {knowledge_n})")

    key = name.upper()
    backbone_class = BACKBONE_REGISTRY[key]
    if key in ("DINA", "RCD", "SCD", "RCD_LITE", "SCD_LITE"):
        return backbone_class(knowledge_n, item_n, user_n, item_q)
    return backbone_class(knowledge_n, item_n, user_n)