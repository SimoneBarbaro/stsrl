"""Single-state Gumbel AlphaZero search for live play.

Drives the C++ `GumbelSearch` state machine with one model forward pass per pending leaf. Evaluation
settings (same as `stsrl.az.eval`): full budget, no Gumbel noise at the root.
"""

from __future__ import annotations

import random
import time
from pathlib import Path

import numpy as np
import torch

from stsrl import slaythespire as sts
from stsrl.az.batching import collate
from stsrl.az.model import build_model
from stsrl.az.schema import Schema


class LiveSearcher:
    def __init__(self, weights: str | Path, budget: int = 256, device: str | None = None, gumbel_m: int = 16,
                 c_scale: float = 0.1, q_range_floor: float = 0.03):
        self.schema = Schema.from_engine()
        w = torch.load(weights, map_location="cpu", weights_only=False)
        self.version = int(w.get("version", 0))
        self.model_size = w.get("model_size", "S")
        self.utility_mode = w.get("utility_mode", "FH")
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model = build_model(self.schema, self.model_size)
        self.model.load_state_dict(w["state_dict"])
        self.model.to(self.device).eval()
        self.budget = budget
        self.gumbel_m = gumbel_m
        self.c_scale = c_scale
        self.q_range_floor = q_range_floor
        self.rng = random.Random()
        self.stats = {"searches": 0, "evals": 0, "seconds": 0.0}

    def config(self, budget: int | None = None) -> "sts.az.SearchConfig":
        cfg = sts.az.SearchConfig()
        cfg.num_simulations = budget or self.budget
        cfg.gumbel_m = self.gumbel_m
        cfg.gumbel_scale = 0.0
        cfg.c_scale = self.c_scale
        cfg.q_range_floor = self.q_range_floor
        cfg.utility_mode = sts.az.UtilityMode.FH if self.utility_mode == "FH" else sts.az.UtilityMode.SPLIT
        return cfg

    @torch.inference_mode()
    def _evaluate(self, pending: dict):
        batch = collate([pending], self.schema, root_head=[pending["root_head"]], device=self.device)
        out = self.model.evaluate(batch, self.utility_mode)
        n = int(pending["act_kind"].shape[0])
        logits = out["policy_logits"][0, :n].float().cpu().numpy()
        utility = float(out["utility"][0].float().cpu())
        outcome = torch.softmax(out["outcome_logits"][0].float(), -1).cpu().numpy()
        hp_floor = out["hp_floor"][0].float().cpu().numpy()
        return logits, utility, outcome, hp_floor

    def search(self, state, budget: int | None = None) -> dict:
        """Search `state` (a `sts.az.RunState`); returns the C++ result dict plus the root action list."""
        t0 = time.time()
        gs = sts.az.GumbelSearch()
        gs.start(state, self.config(budget), self.rng.getrandbits(62))
        evals = 0
        while not gs.done():
            if not gs.needs_eval():
                continue
            logits, utility, outcome, hp_floor = self._evaluate(gs.pending())
            gs.provide_eval(logits, utility, outcome, hp_floor)
            evals += 1
        res = gs.result()
        res["root"] = gs.root_encoding()
        res["evals"] = evals
        res["seconds"] = time.time() - t0
        self.stats["searches"] += 1
        self.stats["evals"] += evals
        self.stats["seconds"] += res["seconds"]
        return res

    def prior(self, state) -> np.ndarray:
        """Policy prior over the root action list (no search)."""
        enc = sts.az.encode(state)
        logits, *_ = self._evaluate({**enc, "root_head": enc["head_id"]})
        e = np.exp(logits - logits.max())
        return e / e.sum()
