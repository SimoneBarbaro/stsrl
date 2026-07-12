"""Efficient bulk save/load for `GameStateActionPair` lists.

The recorded-log JSONL format (`resources/imitation/battle_logs_A0.log`) is
extremely wasteful for data generated directly from the C++ sim: it re-derives
the same normalized observation via a JSON round-trip (dump → `init_from_json`
→ re-encode) that headless generation never needed to leave in the first
place, and the verbose CommunicationMod JSON schema is ~14KB per state. This
module stores the already-encoded arrays directly in a compressed `.npz`,
which is both far smaller and loads without touching the C++ sim at all.
"""
import logging
from pathlib import Path
from typing import List

import numpy as np

logger = logging.getLogger(__name__)


def save_pairs_npz(pairs: List, path: Path):
    """Save a list of `GameStateActionPair` to a compressed `.npz`."""
    if not pairs:
        raise ValueError("No pairs to save")
    states = np.stack([p.state for p in pairs]).astype(np.float32)
    masks = np.stack([p.mask for p in pairs]).astype(bool)
    actions = np.asarray([p.action for p in pairs], dtype=np.int64)
    value_targets = np.asarray([p.value_target for p in pairs], dtype=np.float32)
    # Seeds are full-range signed 64-bit values (the live-game recordings
    # include negative seeds), so a numeric sentinel like -1 is unsafe — use
    # an explicit presence mask instead of guessing an "impossible" value.
    has_seed = np.asarray([p.seed is not None for p in pairs], dtype=bool)
    seeds = np.asarray([0 if p.seed is None else p.seed for p in pairs], dtype=np.int64)

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, states=states, masks=masks, actions=actions,
                        value_targets=value_targets, seeds=seeds, has_seed=has_seed)
    logger.info(f"Saved {len(pairs)} pairs to {path} ({path.stat().st_size / 1e6:.1f} MB)")


def load_pairs_npz(path: Path) -> List:
    from stsrl.imitation.behavioral_cloning import GameStateActionPair

    with np.load(Path(path)) as data:
        # Materialize each array once: NpzFile.__getitem__ re-decompresses
        # the whole array from disk on every access, so indexing data["states"]
        # inside the loop would decompress a >1GB array per row.
        states = data["states"]
        masks = data["masks"]
        actions = data["actions"]
        value_targets = data["value_targets"]
        seeds = data["seeds"]
        has_seed = data["has_seed"]

    pairs = []
    for i in range(states.shape[0]):
        pairs.append(GameStateActionPair.from_arrays(
            state=states[i], mask=masks[i],
            action=int(actions[i]), value_target=float(value_targets[i]),
            seed=int(seeds[i]) if bool(has_seed[i]) else None,
        ))
    logger.info(f"Loaded {len(pairs)} pairs from {path}")
    return pairs
