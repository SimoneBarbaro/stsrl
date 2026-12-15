"""Run configuration and run-directory layout.

A run lives in one directory:

  config.json          RunConfig (written once by `run start`; `resume` reuses it)
  STOP                 present = stop requested (every process polls for it)
  games/shard_*.azr    append-only game-record shards written by the actor
  weights/latest.pt    newest model weights published by the learner (actor hot-swaps them)
  ckpt/learner_*.pt    full learner checkpoints (model, optimizer, counters, replay cursor, curriculum)
  curriculum.json      ascension mix chosen by the learner, applied by the actor
  state/*.json         heartbeats + latest metrics of each process (read by `run status`)
  tb/                  TensorBoard logs
  logs/*.log           process stdout/stderr
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path


@dataclass
class RunConfig:
    name: str = "a0"
    seed: int = 1
    model_size: str = "S"
    utility_mode: str = "FH"

    # actor / self-play
    threads: int = 22
    games_per_thread: int = 128
    full_sims: int = 64
    fast_sims: int = 16
    p_full: float = 0.25
    max_batch: int = 4096
    max_decisions_per_game: int = 20000
    shard_minutes: float = 10.0
    weights_poll_s: float = 30.0

    # learner
    batch_size: int = 1024
    lr: float = 1e-3
    weight_decay: float = 1e-4
    warmup_steps: int = 500
    grad_clip: float = 1.0
    replay_min_capacity: int = 2_000_000
    replay_max_capacity: int = 4_000_000   # bounded by RAM (~1.5 KB/position); plan said 10M
    replay_growth: float = 0.25            # capacity = clamp(growth * positions ever ingested)
    min_replay: int = 50_000
    max_reuse: float = 6.0                 # samples trained per position ingested (rate limit)
    lam: float = 0.75
    observed_weight: float = 0.5
    publish_every_steps: int = 200
    checkpoint_minutes: float = 10.0
    keep_checkpoints: int = 3
    ingest_threads: int = 4
    shard_keep_factor: float = 1.5        # delete shards beyond this x replay window (0 = keep all)

    # model-size upgrades (see stsrl/az/upgrade.py)
    size_schedule: list = field(default_factory=lambda: ["S", "M", "L"])
    budgets: list = field(default_factory=lambda: [[64, 16], [128, 24], [256, 32]])  # per size index
    plateau_games: int = 500_000
    plateau_win_delta: float = 0.01
    plateau_floor_delta: float = 0.5
    plateau_record_every: int = 25_000
    upgrade_pretrain_steps: int = 5000
    kickstart_max_steps: int = 50_000
    utility_after_upgrade: str = "split"

    # curriculum
    start_ascension: int = 0
    max_ascension: int = 20
    advance_win_rate: float = 0.60
    advance_window: int = 5000
    frontier_share: float = 0.70
    min_frontier: int = 0                 # raise the frontier to at least this on resume (manual advance)

    extra: dict = field(default_factory=dict)

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2, sort_keys=True)

    @classmethod
    def from_dict(cls, d: dict) -> "RunConfig":
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in known})

    def hash(self) -> str:
        return hashlib.sha1(self.to_json().encode()).hexdigest()[:12]


class RunDir:
    def __init__(self, path: str | os.PathLike):
        self.root = Path(path)
        self.config_path = self.root / "config.json"
        self.stop_path = self.root / "STOP"
        self.games = self.root / "games"
        self.weights = self.root / "weights"
        self.ckpt = self.root / "ckpt"
        self.state = self.root / "state"
        self.tb = self.root / "tb"
        self.logs = self.root / "logs"
        self.curriculum_path = self.root / "curriculum.json"
        self.pids_path = self.root / "pids.json"

    def create(self) -> None:
        for d in (self.root, self.games, self.weights, self.ckpt, self.state, self.tb, self.logs):
            d.mkdir(parents=True, exist_ok=True)

    def load_config(self) -> RunConfig:
        return RunConfig.from_dict(json.loads(self.config_path.read_text()))

    def save_config(self, cfg: RunConfig) -> None:
        atomic_write_text(self.config_path, cfg.to_json())

    def stop_requested(self) -> bool:
        return self.stop_path.exists()

    def write_state(self, name: str, data: dict) -> None:
        atomic_write_text(self.state / f"{name}.json", json.dumps(data, indent=2, default=float))

    def read_state(self, name: str) -> dict | None:
        p = self.state / f"{name}.json"
        try:
            return json.loads(p.read_text())
        except (OSError, ValueError):
            return None


def atomic_write_bytes(path: Path, data: bytes) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def atomic_write_text(path: Path, text: str) -> None:
    atomic_write_bytes(path, text.encode())


def atomic_torch_save(obj, path: Path) -> None:
    import torch
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        torch.save(obj, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
