"""GPU inference server for the C++ self-play engine.

Loop: engine.wait_batch (GIL released while waiting) -> padded int16/float32 arrays -> model forward
on the GPU (fp16) -> engine.submit(logits, utility, outcome probs, per-floor HP).
"""

from __future__ import annotations

import threading
import time

import numpy as np
import torch

from stsrl.az.model import StsAzNet
from stsrl.az.schema import Schema

UTILITY_MODE_IDS = {"FH": 0, "split": 1}


class InferenceServer:
    def __init__(self, engine, model: StsAzNet, schema: Schema, device: str = "cuda",
                 max_batch: int = 4096, utility_mode: str = "FH", half: bool = True):
        self.engine = engine
        self.schema = schema
        self.device = torch.device(device)
        self.max_batch = max_batch
        self.utility_mode = utility_mode
        self.half = half and self.device.type == "cuda"
        self._lock = threading.Lock()
        self.model = self._prepare(model)
        self.stats = {"batches": 0, "states": 0, "gpu_s": 0.0, "wait_s": 0.0}

    def _prepare(self, model: StsAzNet) -> StsAzNet:
        model = model.to(self.device).eval()
        return model.half() if self.half else model

    def load_state_dict(self, state_dict: dict) -> None:
        """Hot-swap weights (e.g. a new learner checkpoint) between batches."""
        with self._lock:
            self.model.load_state_dict(state_dict)

    def replace_model(self, model: StsAzNet) -> None:
        """Swap in a model of a different size (model-size upgrade) between batches."""
        prepared = self._prepare(model)
        with self._lock:
            self.model = prepared

    def set_utility_mode(self, mode: str) -> None:
        self.utility_mode = mode
        from stsrl import slaythespire as sts
        self.engine.set_utility_mode(sts.az.UtilityMode.FH if mode == "FH" else sts.az.UtilityMode.SPLIT)

    def _to_device(self, b: dict) -> dict:
        dev = self.device
        fdtype = torch.float16 if self.half else torch.float32

        def t(x, dtype):
            return torch.from_numpy(x).to(dev, non_blocking=True).to(dtype)

        return {
            "tok_type": t(b["tok_type"], torch.long), "tok_cat": t(b["tok_cat"], torch.long),
            "tok_num": t(b["tok_num"], fdtype),
            "act_kind": t(b["act_kind"], torch.long), "act_src": t(b["act_src"], torch.long),
            "act_tgt": t(b["act_tgt"], torch.long), "act_feat": t(b["act_feat"], fdtype),
            "head_id": t(b["head_id"], torch.long), "root_head": t(b["root_head"], torch.long),
            "floor": t(b["floor"], torch.long),
        }

    @torch.inference_mode()
    def step(self, timeout_ms: int = 20) -> int:
        t0 = time.perf_counter()
        b = self.engine.wait_batch(self.max_batch, timeout_ms)
        t1 = time.perf_counter()
        self.stats["wait_s"] += t1 - t0
        if b is None:
            return 0
        with self._lock:
            batch = self._to_device(b)
            out = self.model.evaluate(batch, self.utility_mode)
            logits = out["policy_logits"].float().cpu().numpy()
            utility = out["utility"].float().cpu().numpy()
            outcome = torch.softmax(out["outcome_logits"].float(), -1).cpu().numpy()
            hp_floor = out["hp_floor"].float().cpu().numpy()
        self.engine.submit(b["id"], logits, utility, outcome, hp_floor)
        n = int(b["tok_type"].shape[0])
        self.stats["batches"] += 1
        self.stats["states"] += n
        self.stats["gpu_s"] += time.perf_counter() - t1
        return n

    def serve_forever(self, stop: threading.Event) -> None:
        while not stop.is_set():
            self.step()
