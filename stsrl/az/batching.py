"""Collate encoded states (from `slaythespire.az.encode`) into padded model batches."""

from __future__ import annotations

from typing import Sequence

import numpy as np
import torch

from stsrl.az.schema import Schema


def collate(encoded: Sequence[dict], schema: Schema, root_head: Sequence[int] | None = None,
            device: str | torch.device = "cpu") -> dict:
    """Pad a list of encoded states to [B, T, ...] / [B, A, ...] tensors.

    Padding: token type 0 and action kind 0 (the model masks both); act_src/act_tgt padded with -1.
    """
    b = len(encoded)
    t = max(1, max(int(e["tok_type"].shape[0]) for e in encoded))
    a = max(1, max(int(e["act_kind"].shape[0]) for e in encoded))
    tok_type = np.zeros((b, t), dtype=np.int64)
    tok_cat = np.zeros((b, t, schema.n_cat), dtype=np.int64)
    tok_num = np.zeros((b, t, schema.n_num), dtype=np.float32)
    act_kind = np.zeros((b, a), dtype=np.int64)
    act_src = np.full((b, a), -1, dtype=np.int64)
    act_tgt = np.full((b, a), -1, dtype=np.int64)
    act_feat = np.zeros((b, a, schema.n_act_feat), dtype=np.float32)
    head_id = np.zeros(b, dtype=np.int64)
    floor = np.ones(b, dtype=np.int64)
    for i, e in enumerate(encoded):
        nt, na = e["tok_type"].shape[0], e["act_kind"].shape[0]
        tok_type[i, :nt] = e["tok_type"]
        tok_cat[i, :nt] = e["tok_cat"]
        tok_num[i, :nt] = e["tok_num"]
        act_kind[i, :na] = e["act_kind"]
        act_src[i, :na] = e["act_src"]
        act_tgt[i, :na] = e["act_tgt"]
        act_feat[i, :na] = e["act_feat"]
        head_id[i] = e["head_id"]
        floor[i] = e["floor"]
    rh = np.asarray(root_head if root_head is not None else head_id, dtype=np.int64)
    out = {
        "tok_type": tok_type, "tok_cat": tok_cat, "tok_num": tok_num,
        "act_kind": act_kind, "act_src": act_src, "act_tgt": act_tgt, "act_feat": act_feat,
        "head_id": head_id, "root_head": rh, "floor": floor,
    }
    return {k: torch.from_numpy(v).to(device) for k, v in out.items()}
