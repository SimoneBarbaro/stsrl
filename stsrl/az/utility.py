"""Run-level utility (Amber Eye style) and training-target helpers.

Outcome classes: index f-1 = "run dies on floor f" (f = 1..num_floors), and index
num_floors = WIN (the Act 3 boss is beaten).

  F(s) = sum_f (f / (num_floors+1)) * P(die on f | s) + P(win | s)         in [0, 1]
         (num_floors+1 rather than Amber Eye's num_floors, so dying on the final boss
          floor scores strictly below a win)
  H(s) = ((floor(s) - 1) + sum_{f >= floor(s)} E[HP_f | s] / 255) / num_floors   in [0, 1]

E[HP_f]/255 is the per-floor HP head, a sigmoid in [0, 1]. HP_f is the HP at the end
of floor f, or 0 if the run is dead by then. Floors already passed count as 1 each.

Modes (all normalised to [0, 1]):
  "FH"    : U = (F + H) / 2                       (initial, dense signal)
  "split" : manager root: (P(win) + 0.25 H) / 1.25
            worker root:  (F + 0.5 H) / 1.5      (after the first model-size upgrade)

The utility is chosen by the *search root's* level (`root_head`) and applied to every
leaf of that search. That keeps backed-up values on one scale even when a search
crosses between combat and out-of-combat states.
"""

from __future__ import annotations

import numpy as np
import torch

from stsrl.az.schema import MANAGER, Schema

UTILITY_MODES = ("FH", "split")


def outcome_components(outcome_logits: torch.Tensor, num_floors: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (F, P(win)) from outcome logits of shape [B, num_floors + 1]."""
    p = torch.softmax(outcome_logits.float(), dim=-1)
    floor_weights = torch.arange(1, num_floors + 1, device=p.device, dtype=p.dtype) / (num_floors + 1)
    p_win = p[:, num_floors]
    f = (p[:, :num_floors] * floor_weights).sum(-1) + p_win
    return f, p_win


def hp_component(hp_floor_pred: torch.Tensor, floor: torch.Tensor, num_floors: int) -> torch.Tensor:
    """H from per-floor HP predictions [B, num_floors] in [0, 1] and the current floor [B] (1-based)."""
    floors = torch.arange(1, num_floors + 1, device=hp_floor_pred.device)
    remaining = (floors.unsqueeze(0) >= floor.unsqueeze(1)).to(hp_floor_pred.dtype)
    passed = (floor.to(hp_floor_pred.dtype) - 1.0).clamp(min=0.0, max=float(num_floors))
    return (passed + (hp_floor_pred.float() * remaining).sum(-1)) / num_floors


def utility(
    outcome_logits: torch.Tensor,
    hp_floor_pred: torch.Tensor,
    floor: torch.Tensor,
    root_head: torch.Tensor,
    mode: str,
    num_floors: int,
) -> torch.Tensor:
    """Normalised utility in [0, 1], shape [B]."""
    if mode not in UTILITY_MODES:
        raise ValueError(f"unknown utility mode {mode!r}; expected one of {UTILITY_MODES}")
    f, p_win = outcome_components(outcome_logits, num_floors)
    h = hp_component(hp_floor_pred, floor, num_floors)
    if mode == "FH":
        return (f + h) / 2.0
    manager_u = (p_win + 0.25 * h) / 1.25
    worker_u = (f + 0.5 * h) / 1.5
    return torch.where(root_head == MANAGER, manager_u, worker_u)


def terminal_utility(won: bool, death_floor: int, hp_by_floor: np.ndarray, floor: int,
                     root_head: int, mode: str, num_floors: int) -> float:
    """Exact utility of a finished run (search terminal nodes), on the same scale as `utility`.

    `hp_by_floor` [num_floors] holds HP/255 at the end of each floor, 0 after death.
    """
    outcome = np.zeros(num_floors + 1, dtype=np.float64)
    outcome[num_floors if won else death_floor - 1] = 1.0
    floor_weights = np.arange(1, num_floors + 1) / (num_floors + 1)
    f = float((outcome[:num_floors] * floor_weights).sum() + outcome[num_floors])
    p_win = float(outcome[num_floors])
    floors = np.arange(1, num_floors + 1)
    h = (max(floor - 1, 0) + float((hp_by_floor * (floors >= floor)).sum())) / num_floors
    if mode == "FH":
        return (f + h) / 2.0
    if root_head == MANAGER:
        return (p_win + 0.25 * h) / 1.25
    return (f + 0.5 * h) / 1.5


# ---------------------------------------------------------------- training targets


def observed_outcome_target(won: bool, death_floor: int, schema: Schema) -> np.ndarray:
    """One-hot outcome target for a finished run."""
    t = np.zeros(schema.n_outcome, dtype=np.float32)
    t[schema.num_floors if won else death_floor - 1] = 1.0
    return t


def hp_bin_target(hp: int, schema: Schema) -> int:
    return int(min(max(hp, 0), schema.hp_bins - 1))


def soft_policy_target(policy: np.ndarray, temperature_power: float = 0.25) -> np.ndarray:
    """KataGo-style soft policy target: pi^(1/4), renormalised over the support."""
    p = np.asarray(policy, dtype=np.float64)
    soft = np.where(p > 0, np.power(np.clip(p, 1e-12, None), temperature_power), 0.0)
    s = soft.sum()
    return (soft / s).astype(np.float32) if s > 0 else p.astype(np.float32)


def blend_value_targets(observed: np.ndarray, search_preds: np.ndarray, lam: float = 0.75,
                        observed_weight: float = 0.5) -> np.ndarray:
    """Blend observed outcome targets with an exponentially weighted average of future search predictions.

    observed     [N, K] observed target per position (same for every position of a run,
                 for the outcome head)
    search_preds [N, K] root search prediction at each position, in move order
    Returns [N, K]: observed_weight * observed + (1 - observed_weight) * EWA_t, where
    EWA_t = (1 - lam) * sum_{k>=0} lam^k * pred_{t+k}, and the tail mass beyond the last
    move falls on the observed target.
    """
    n = observed.shape[0]
    ewa = np.empty_like(search_preds, dtype=np.float64)
    acc = observed[-1].astype(np.float64)  # the tail beyond the last position: the observed outcome
    for t in range(n - 1, -1, -1):
        acc = (1.0 - lam) * search_preds[t] + lam * acc
        ewa[t] = acc
    return (observed_weight * observed + (1.0 - observed_weight) * ewa).astype(np.float32)
