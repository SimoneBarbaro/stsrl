"""Token transformer with a shared trunk, manager/worker policy heads and run-level utility heads.

Input layout: see `stsrl.az.schema`. Token 0 is always the RUN token.

Token embedding:  x = emb_type(type) + sum_c emb_cat(cat_c) + W_type(type) @ num, then LayerNorm
Trunk:            pre-LN transformer encoder with a key padding mask
Summary:          MLP([h_run, masked_mean(h_others)])
Action embedding: e_a = emb_kind(kind) + W_s h_src + W_t h_tgt + W_f feat + W_c summary
                  (a learned "none" vector replaces h_src / h_tgt when the index is -1)
Policy:           logit_a = MLP_head(e_a); head = manager or worker, chosen per sample by head_id
Value heads:      outcome (death floor 1..F + WIN), current-floor end HP bins, per-floor
                  expected HP (sigmoid), and an auxiliary soft-policy head (training only)
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
import torch.nn.functional as F
from torch import nn

from stsrl.az.schema import Schema
from stsrl.az.utility import utility

NEG_INF = -1e9


@dataclass(frozen=True)
class ModelConfig:
    d_model: int = 128
    n_layers: int = 4
    n_heads: int = 4
    d_ff: int = 256
    dropout: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)


MODEL_SIZES = {
    "S": ModelConfig(d_model=128, n_layers=4, n_heads=4, d_ff=256),
    "M": ModelConfig(d_model=192, n_layers=6, n_heads=6, d_ff=512),
    "L": ModelConfig(d_model=320, n_layers=8, n_heads=8, d_ff=896),
}


class TokenEmbedding(nn.Module):
    def __init__(self, schema: Schema, d: int):
        super().__init__()
        self.schema = schema
        self.type_emb = nn.Embedding(schema.n_token_types, d, padding_idx=0)
        self.cat_emb = nn.Embedding(schema.cat_vocab, d, padding_idx=0)
        # A per-type numeric projection. The outer product one_hot(type) x num gives a
        # [n_types * n_num] vector, and one Linear over it equals a separate projection
        # per type. This avoids data-dependent loops (CUDA-graph friendly), and the type
        # embedding already supplies the per-type bias.
        self.num_proj = nn.Linear(schema.n_token_types * schema.n_num, d, bias=False)
        self.norm = nn.LayerNorm(d)

    def forward(self, tok_type: torch.Tensor, tok_cat: torch.Tensor, tok_num: torch.Tensor) -> torch.Tensor:
        x = self.type_emb(tok_type) + self.cat_emb(tok_cat).sum(dim=2)
        dtype = self.num_proj.weight.dtype
        oh = F.one_hot(tok_type, self.schema.n_token_types).to(dtype)
        z = (oh.unsqueeze(-1) * tok_num.to(dtype).unsqueeze(-2)).flatten(-2)
        return self.norm(x + self.num_proj(z))


class PolicyHead(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))

    def forward(self, e: torch.Tensor) -> torch.Tensor:
        return self.mlp(e).squeeze(-1)


class StsAzNet(nn.Module):
    def __init__(self, schema: Schema, cfg: ModelConfig):
        super().__init__()
        self.schema = schema
        self.cfg = cfg
        d = cfg.d_model
        self.embed = TokenEmbedding(schema, d)
        layer = nn.TransformerEncoderLayer(
            d_model=d, nhead=cfg.n_heads, dim_feedforward=cfg.d_ff, dropout=cfg.dropout,
            activation="gelu", batch_first=True, norm_first=True,
        )
        self.trunk = nn.TransformerEncoder(layer, num_layers=cfg.n_layers, enable_nested_tensor=False)
        self.final_norm = nn.LayerNorm(d)
        self.summary = nn.Sequential(nn.Linear(2 * d, d), nn.GELU(), nn.Linear(d, d), nn.LayerNorm(d))

        # Action embedding
        self.kind_emb = nn.Embedding(schema.n_action_kinds, d, padding_idx=0)
        self.w_src = nn.Linear(d, d, bias=False)
        self.w_tgt = nn.Linear(d, d, bias=False)
        self.w_feat = nn.Linear(schema.n_act_feat, d)
        self.w_ctx = nn.Linear(d, d, bias=False)
        self.none_src = nn.Parameter(torch.zeros(d))
        self.none_tgt = nn.Parameter(torch.zeros(d))
        self.act_norm = nn.LayerNorm(d)

        # Policy heads: 0 = manager, 1 = worker. The soft-policy aux head is shared.
        self.policy_heads = nn.ModuleList([PolicyHead(d), PolicyHead(d)])
        self.soft_policy_head = PolicyHead(d)

        # Value heads, from the summary
        def mlp(out: int) -> nn.Module:
            return nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, out))

        self.outcome_head = mlp(schema.n_outcome)
        self.hp_now_head = mlp(schema.hp_bins)
        self.hp_floor_head = mlp(schema.num_floors)

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _gather_tokens(h: torch.Tensor, idx: torch.Tensor, none_vec: torch.Tensor) -> torch.Tensor:
        """h [B,T,d], idx [B,A] (-1 = none) -> [B,A,d]."""
        safe = idx.clamp(min=0)
        g = torch.gather(h, 1, safe.unsqueeze(-1).expand(-1, -1, h.shape[-1]))
        return torch.where((idx < 0).unsqueeze(-1), none_vec.to(h.dtype).expand_as(g), g)

    def encode(self, batch: dict) -> tuple[torch.Tensor, torch.Tensor]:
        tok_type = batch["tok_type"]
        pad = tok_type == 0
        x = self.embed(tok_type, batch["tok_cat"], batch["tok_num"])
        h = self.final_norm(self.trunk(x, src_key_padding_mask=pad))
        valid = (~pad).to(h.dtype).unsqueeze(-1)
        others = valid.clone()
        others[:, 0] = 0.0
        mean_others = (h * others).sum(1) / others.sum(1).clamp(min=1.0)
        summary = self.summary(torch.cat([h[:, 0], mean_others], dim=-1))
        return h, summary

    def action_embeddings(self, h: torch.Tensor, summary: torch.Tensor, batch: dict) -> torch.Tensor:
        e = (self.kind_emb(batch["act_kind"])
             + self.w_src(self._gather_tokens(h, batch["act_src"], self.none_src))
             + self.w_tgt(self._gather_tokens(h, batch["act_tgt"], self.none_tgt))
             + self.w_feat(batch["act_feat"].to(h.dtype))
             + self.w_ctx(summary).unsqueeze(1))
        return self.act_norm(e)

    # ------------------------------------------------------------------ forward
    def forward(self, batch: dict, with_soft_policy: bool = False) -> dict:
        h, summary = self.encode(batch)
        e = self.action_embeddings(h, summary, batch)
        act_mask = batch["act_kind"] != 0
        logits_m = self.policy_heads[0](e)
        logits_w = self.policy_heads[1](e)
        logits = torch.where((batch["head_id"] == 1).unsqueeze(-1), logits_w, logits_m)
        logits = logits.float().masked_fill(~act_mask, NEG_INF)
        out = {
            "policy_logits": logits,
            "outcome_logits": self.outcome_head(summary).float(),
            "hp_now_logits": self.hp_now_head(summary).float(),
            "hp_floor": torch.sigmoid(self.hp_floor_head(summary).float()),
        }
        if with_soft_policy:
            out["soft_policy_logits"] = self.soft_policy_head(e).float().masked_fill(~act_mask, NEG_INF)
        return out

    @torch.no_grad()
    def evaluate(self, batch: dict, utility_mode: str) -> dict:
        """Inference entry point for the search: policy logits plus the scalar utility per leaf.

        `batch["root_head"]` [B] gives each leaf's search-root level, which selects the
        utility formula in "split" mode.
        """
        out = self.forward(batch)
        out["utility"] = utility(out["outcome_logits"], out["hp_floor"], batch["floor"],
                                 batch["root_head"], utility_mode, self.schema.num_floors)
        return out


def build_model(schema: Schema, size: str | ModelConfig = "S") -> StsAzNet:
    cfg = MODEL_SIZES[size] if isinstance(size, str) else size
    return StsAzNet(schema, cfg)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ---------------------------------------------------------------------- losses

@dataclass(frozen=True)
class LossWeights:
    policy: float = 1.0
    soft_policy: float = 8.0      # KataGo uses a large weight because soft targets have low magnitude
    outcome: float = 1.0
    hp_now: float = 0.25
    hp_floor: float = 1.0


def az_loss(model: StsAzNet, batch: dict, targets: dict, w: LossWeights = LossWeights(),
            return_outputs: bool = False):
    """Training loss.

    targets:
      policy      float [B, A]  target distribution over the action list (zeros on padding)
      soft_policy float [B, A]
      has_policy  bool  [B]     only full-search positions carry policy targets
      outcome     float [B, n_outcome]  target distribution
      hp_now      int64 [B]     HP bin
      hp_floor    float [B, num_floors] target in [0, 1]
      hp_floor_mask bool [B, num_floors] floors that count (>= the current floor)
    """
    out = model(batch, with_soft_policy=True)
    has_pol = targets["has_policy"].float()
    denom = has_pol.sum().clamp(min=1.0)

    def soft_ce(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        logp = F.log_softmax(logits, dim=-1)
        return -(target * logp.masked_fill(target <= 0, 0.0)).sum(-1)

    l_pol = (soft_ce(out["policy_logits"], targets["policy"]) * has_pol).sum() / denom
    l_soft = (soft_ce(out["soft_policy_logits"], targets["soft_policy"]) * has_pol).sum() / denom
    l_out = soft_ce(out["outcome_logits"], targets["outcome"]).mean()
    l_hp_now = F.cross_entropy(out["hp_now_logits"], targets["hp_now"])
    m = targets["hp_floor_mask"].float()
    l_hp_floor = (((out["hp_floor"] - targets["hp_floor"]) ** 2) * m).sum() / m.sum().clamp(min=1.0)
    total = (w.policy * l_pol + w.soft_policy * l_soft + w.outcome * l_out
             + w.hp_now * l_hp_now + w.hp_floor * l_hp_floor)
    metrics = {
        "loss/total": total.detach(), "loss/policy": l_pol.detach(), "loss/soft_policy": l_soft.detach(),
        "loss/outcome": l_out.detach(), "loss/hp_now": l_hp_now.detach(), "loss/hp_floor": l_hp_floor.detach(),
    }
    return (total, metrics, out) if return_outputs else (total, metrics)
