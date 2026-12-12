"""Model-size upgrades (S -> M -> L) on a self-play plateau, with kickstarting.

Plateau rule (pre-registered in the plan): over the last `plateau_games` games, the self-play win
rate gained < `plateau_win_delta` and the mean death floor gained < `plateau_floor_delta`. An
upgrade only fires once the agent wins at least sometimes; a plateau with zero wins is the H1
"stop and diagnose" signal instead, and is only reported.

Upgrade: the current model becomes a frozen teacher; a fresh larger student pretrains on the
replay window for `upgrade_pretrain_steps` (the actor keeps playing with the teacher), then is
published together with the next search budget and, at the first upgrade, the "split" utility.
Kickstarting adds a distillation term toward the teacher until the student's task loss beats the
teacher's on the same batches (EMA), or `kickstart_max_steps` pass.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


class PlateauTracker:
    def __init__(self):
        self.points: list[tuple[int, float, float]] = []  # (games, win rate, mean floor)

    def record(self, games: int, win_rate: float, mean_floor: float, every: int) -> None:
        if not self.points or games - self.points[-1][0] >= every:
            self.points.append((games, win_rate, mean_floor))

    def check(self, games: int, window: int, win_delta: float, floor_delta: float, since_games: int) -> str | None:
        """Returns "upgrade", "h1_flat" or None."""
        if games - since_games < window or not self.points:
            return None
        past = [p for p in self.points if p[0] <= games - window and p[0] >= since_games]
        if not past:
            return None
        g0, w0, f0 = past[-1]
        _, w1, f1 = self.points[-1]
        if w1 - w0 < win_delta and f1 - f0 < floor_delta:
            return "upgrade" if w1 > 0.0 else "h1_flat"
        return None

    def state(self) -> list:
        return list(self.points)

    def load(self, pts: list) -> None:
        self.points = [tuple(p) for p in pts]


def kickstart_loss(student_out: dict, teacher_out: dict, act_mask: torch.Tensor) -> torch.Tensor:
    """Distillation toward the teacher: policy and outcome cross-entropy + per-floor HP MSE."""
    tp = torch.softmax(teacher_out["policy_logits"].float(), -1) * act_mask
    tp = tp / tp.sum(-1, keepdim=True).clamp(min=1e-12)
    slogp = F.log_softmax(student_out["policy_logits"].float(), -1).masked_fill(~act_mask, 0.0)
    l_pol = -(tp * slogp).sum(-1).mean()
    to = torch.softmax(teacher_out["outcome_logits"].float(), -1)
    l_out = -(to * F.log_softmax(student_out["outcome_logits"].float(), -1)).sum(-1).mean()
    l_hp = F.mse_loss(student_out["hp_floor"].float(), teacher_out["hp_floor"].float())
    return l_pol + l_out + l_hp
