"""Learner process: tails game shards into the C++ replay buffer, trains, publishes weights.

python -m stsrl.az.learner --run runs/az/<name>

Stop/resume: the learner exits (after a checkpoint) when the run's STOP file appears. On start it
loads the newest checkpoint, rebuilds the replay window from the shards before its cursor, and
continues tailing from the cursor. Nothing is lost except training steps after the last checkpoint.
"""

from __future__ import annotations

import argparse
import json
import queue
import random
import threading
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch

from stsrl import slaythespire as sts
from stsrl.az.config import RunConfig, RunDir, atomic_torch_save, atomic_write_text
from stsrl.az.model import LossWeights, az_loss, build_model, count_parameters
from stsrl.az.records import (
    ShardTailer,
    list_shards,
    parse_record,
    read_frames,
    shard_path,
)
from stsrl.az.schema import Schema
from stsrl.az.upgrade import PlateauTracker, kickstart_loss

LONG_KEYS = ("tok_type", "tok_cat", "act_kind", "act_src", "act_tgt", "head_id", "floor", "hp_now", "ascension")


def log(msg: str) -> None:
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


def batch_to_tensors(b: dict, num_floors: int, device: torch.device) -> tuple[dict, dict]:
    """Numpy replay batch -> (model inputs, loss targets) on `device`."""
    t = {}
    for k, v in b.items():
        x = torch.from_numpy(v).to(device)
        t[k] = x.long() if k in LONG_KEYS else x
    inputs = {k: t[k] for k in ("tok_type", "tok_cat", "tok_num", "act_kind", "act_src", "act_tgt", "act_feat",
                                "head_id", "floor")}
    inputs["root_head"] = t["head_id"]
    pol = t["policy"]
    soft = torch.where(pol > 0, pol.clamp(min=1e-12) ** 0.25, torch.zeros_like(pol))
    soft = soft / soft.sum(-1, keepdim=True).clamp(min=1e-12)
    floors = torch.arange(1, num_floors + 1, device=device)
    targets = {
        "policy": pol, "soft_policy": soft, "has_policy": pol.sum(-1) > 0.5,
        "outcome": t["outcome"], "hp_now": t["hp_now"], "hp_floor": t["hp_floor"],
        "hp_floor_mask": floors.unsqueeze(0) >= t["floor"].clamp(min=1).unsqueeze(1),
    }
    return inputs, targets


class Prefetcher:
    """Samples batches from the C++ buffer (GIL released) in a background thread."""

    def __init__(self, buffer, batch_size: int, seed: int, depth: int = 3):
        self.buffer, self.batch_size = buffer, batch_size
        self.q: queue.Queue = queue.Queue(maxsize=depth)
        self.rng = random.Random(seed)
        self.stop = threading.Event()
        self.th = threading.Thread(target=self._run, daemon=True)
        self.th.start()

    def _run(self) -> None:
        while not self.stop.is_set():
            b = self.buffer.sample(self.batch_size, self.rng.getrandbits(63))
            while not self.stop.is_set():
                try:
                    self.q.put(b, timeout=0.2)
                    break
                except queue.Full:
                    continue

    def get(self) -> dict:
        return self.q.get()

    def close(self) -> None:
        self.stop.set()


class GameStats:
    """Rolling statistics over ingested games (self-play monitoring + curriculum)."""

    def __init__(self, window: int = 5000):
        self.recent = deque(maxlen=window)          # (asc, won, final_floor)
        self.recent_search = deque(maxlen=1000)     # (q_gain_mgr_mean, q_gain_wkr_mean, searched, full)
        self.per_asc: dict[int, deque] = {}
        self.window = window
        self.total_games = 0
        self.total_wins = 0

    def add(self, s) -> None:
        self.recent.append((s.ascension, s.won, s.final_floor))
        self.per_asc.setdefault(s.ascension, deque(maxlen=self.window)).append(s.won)
        mgr = s.q_gain_manager / max(1, s.n_manager_searched)
        wkr = s.q_gain_worker / max(1, s.n_battle_searched)
        self.recent_search.append((mgr, wkr, s.n_searched, s.n_full, s.n_manager_searched, s.n_battle_searched))
        self.total_games += 1
        self.total_wins += int(s.won)

    def summary(self) -> dict:
        if not self.recent:
            return {}
        arr = np.array(self.recent, dtype=np.float64)
        floors = arr[:, 2]
        last1k = arr[-1000:]
        srch = np.array(self.recent_search, dtype=np.float64)
        out = {
            "selfplay/win_rate_5k": float(arr[:, 1].mean()),
            "selfplay/win_rate_1k": float(last1k[:, 1].mean()),
            "selfplay/mean_floor_5k": float(floors.mean()),
            "selfplay/mean_floor_1k": float(last1k[:, 2].mean()),
            "selfplay/death_act1": float(((floors <= 17) & (arr[:, 1] == 0)).mean()),
            "selfplay/death_act2": float(((floors > 17) & (floors <= 34) & (arr[:, 1] == 0)).mean()),
            "selfplay/death_act3": float(((floors > 34) & (arr[:, 1] == 0)).mean()),
            "selfplay/reached_act2": float((floors > 17).mean()),
            "selfplay/reached_act3": float((floors > 34).mean()),
            "search/q_gain_manager": float(srch[:, 0].mean()),
            "search/q_gain_worker": float(srch[:, 1].mean()),
            "search/searched_per_game": float(srch[:, 2].mean()),
            "search/manager_share": float(srch[:, 4].sum() / max(1.0, srch[:, 2].sum())),
        }
        for asc, d in self.per_asc.items():
            out[f"curriculum/win_rate_a{asc}"] = float(np.mean(d)) if d else 0.0
        return out

    def floor_histogram(self) -> np.ndarray:
        return np.array([f for (_, w, f) in self.recent if not w], dtype=np.float64)

    def state(self) -> dict:
        return {"recent": list(self.recent), "per_asc": {k: list(v) for k, v in self.per_asc.items()},
                "total_games": self.total_games, "total_wins": self.total_wins}

    def load(self, st: dict) -> None:
        self.recent.extend(tuple(x) for x in st.get("recent", []))
        for k, v in st.get("per_asc", {}).items():
            self.per_asc[int(k)] = deque(v, maxlen=self.window)
        self.total_games = st.get("total_games", 0)
        self.total_wins = st.get("total_wins", 0)


class Curriculum:
    def __init__(self, cfg: RunConfig):
        self.cfg = cfg
        self.frontier = cfg.start_ascension

    def mix(self) -> tuple[list[int], list[float]]:
        lower = list(range(self.cfg.start_ascension, self.frontier))
        if not lower:
            return [self.frontier], [1.0]
        rest = (1.0 - self.cfg.frontier_share) / len(lower)
        return lower + [self.frontier], [rest] * len(lower) + [self.cfg.frontier_share]

    def update(self, stats: GameStats) -> bool:
        d = stats.per_asc.get(self.frontier)
        if (self.frontier < self.cfg.max_ascension and d is not None and len(d) >= self.cfg.advance_window
                and float(np.mean(d)) >= self.cfg.advance_win_rate):
            self.frontier += 1
            return True
        return False


class Learner:
    def __init__(self, run: RunDir, cfg: RunConfig, device: str | None = None):
        self.run, self.cfg = run, cfg
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.schema = Schema.from_engine()
        torch.manual_seed(cfg.seed)
        self.size_idx = cfg.size_schedule.index(cfg.model_size) if cfg.model_size in cfg.size_schedule else 0
        self.utility_mode = cfg.utility_mode
        self.model = build_model(self.schema, self.current_size()).to(self.device)
        self.opt = self._make_opt(self.model)
        # model-size upgrade state
        self.teacher = None
        self.teacher_size = None
        self.pretrain_left = 0
        self.kick_steps = 0
        self.size_start_step = 0
        self.plateau = PlateauTracker()
        self.last_upgrade_games = 0
        self.last_advance_games = 0
        self.h1_flat = False
        self._ema = {"student": None, "teacher": None}
        rc = sts.az.ReplayConfig()
        rc.capacity = cfg.replay_min_capacity
        rc.lam = cfg.lam
        rc.observed_weight = cfg.observed_weight
        self.buffer = sts.az.ReplayBuffer(rc)
        self.tailer = ShardTailer(run.games)
        self.stats = GameStats(cfg.advance_window)
        self.curriculum = Curriculum(cfg)
        self.step = 0
        self.samples_trained = 0
        self.positions_ingested = 0
        self.games_ingested = 0
        self.shard_positions: dict[int, int] = {}
        self.loss_w = LossWeights()
        self.tb = None
        self._last_ckpt = time.time()
        self._metric_acc: dict[str, float] = {}
        self._metric_n = 0
        self._diag: dict[str, float] = {}

    def current_size(self) -> str:
        return self.cfg.size_schedule[self.size_idx]

    def budget(self) -> list[int]:
        return list(self.cfg.budgets[min(self.size_idx, len(self.cfg.budgets) - 1)])

    def _make_opt(self, model: torch.nn.Module) -> torch.optim.Optimizer:
        decay, no_decay = [], []
        for n, p in model.named_parameters():
            (no_decay if p.ndim < 2 or "emb" in n else decay).append(p)
        return torch.optim.AdamW([{"params": decay, "weight_decay": self.cfg.weight_decay},
                                  {"params": no_decay, "weight_decay": 0.0}], lr=self.cfg.lr)

    # ------------------------------------------------------------------ checkpoints
    def ckpt_files(self) -> list[Path]:
        return sorted(self.run.ckpt.glob("learner_*.pt"))

    def save_checkpoint(self) -> None:
        st = {
            "config_hash": self.cfg.hash(), "model_size": self.current_size(), "size_idx": self.size_idx,
            "utility_mode": self.utility_mode,
            "model": self.model.state_dict(), "opt": self.opt.state_dict(),
            "teacher": self.teacher.state_dict() if self.teacher is not None else None,
            "teacher_size": self.teacher_size, "pretrain_left": self.pretrain_left, "kick_steps": self.kick_steps,
            "size_start_step": self.size_start_step, "plateau": self.plateau.state(),
            "last_upgrade_games": self.last_upgrade_games,
            "last_advance_games": self.last_advance_games, "ema": self._ema,
            "step": self.step, "samples_trained": self.samples_trained,
            "positions_ingested": self.positions_ingested, "games_ingested": self.games_ingested,
            "cursor": list(self.tailer.cursor), "shard_positions": self.shard_positions,
            "stats": self.stats.state(), "frontier": self.curriculum.frontier,
            "torch_rng": torch.get_rng_state(), "time": time.time(),
        }
        path = self.run.ckpt / f"learner_{self.step:09d}.pt"
        atomic_torch_save(st, path)
        self.gc_shards()  # only after the checkpoint (with its cursor) is durable
        for old in self.ckpt_files()[:-self.cfg.keep_checkpoints]:
            old.unlink(missing_ok=True)
        self._last_ckpt = time.time()
        log(f"checkpoint {path.name}")

    def load_checkpoint(self) -> bool:
        files = self.ckpt_files()
        if not files:
            return False
        st = torch.load(files[-1], map_location=self.device, weights_only=False)
        if st["config_hash"] != self.cfg.hash():
            log(f"WARNING: config changed since the checkpoint ({st['config_hash']} -> {self.cfg.hash()})")
        self.size_idx = st.get("size_idx", self.size_idx)
        self.utility_mode = st.get("utility_mode", self.utility_mode)
        if st.get("model_size", self.current_size()) != self.current_size() or self.size_idx != 0:
            self.model = build_model(self.schema, st["model_size"]).to(self.device)
            self.opt = self._make_opt(self.model)
        self.model.load_state_dict(st["model"])
        self.opt.load_state_dict(st["opt"])
        if st.get("teacher") is not None:
            self.teacher_size = st["teacher_size"]
            self.teacher = build_model(self.schema, self.teacher_size).to(self.device).eval()
            self.teacher.load_state_dict(st["teacher"])
            self.teacher.requires_grad_(False)
        self.pretrain_left = st.get("pretrain_left", 0)
        self.kick_steps = st.get("kick_steps", 0)
        self.size_start_step = st.get("size_start_step", 0)
        self.plateau.load(st.get("plateau", []))
        self.last_upgrade_games = st.get("last_upgrade_games", 0)
        self.last_advance_games = st.get("last_advance_games", 0)
        self._ema = st.get("ema", self._ema)
        self.step, self.samples_trained = st["step"], st["samples_trained"]
        self.positions_ingested, self.games_ingested = st["positions_ingested"], st["games_ingested"]
        self.tailer.shard, self.tailer.offset = st["cursor"]
        self.shard_positions = {int(k): v for k, v in st["shard_positions"].items()}
        self.stats.load(st["stats"])
        self.curriculum.frontier = st["frontier"]
        if self.cfg.min_frontier > self.curriculum.frontier:
            log(f"curriculum: frontier raised by config from A{self.curriculum.frontier} to A{self.cfg.min_frontier}")
            self.curriculum.frontier = self.cfg.min_frontier
            self.last_advance_games = self.games_ingested
        torch.set_rng_state(st["torch_rng"].cpu())
        log(f"resumed from {files[-1].name}: step {self.step}, {self.games_ingested} games, cursor {st['cursor']}")
        return True

    def rebuild_replay(self) -> None:
        """Re-ingest the newest shards before the cursor, up to the replay capacity."""
        cap = self.capacity()
        self.buffer.set_capacity(cap)
        cur_shard, cur_off = self.tailer.cursor
        chosen, total = [], 0
        for s in sorted((s for s in list_shards(self.run.games) if s <= cur_shard), reverse=True):
            chosen.append(s)
            total += self.shard_positions.get(s, 0)
            if total >= cap:
                break
        t0 = time.time()
        for s in reversed(chosen):
            frames, _, _ = read_frames(shard_path(self.run.games, s))
            if s == cur_shard:
                frames = [f for f in frames if f.end_offset <= cur_off]
            for i in range(0, len(frames), 2000):
                self.buffer.add_records([f.payload for f in frames[i:i + 2000]], self.cfg.ingest_threads)
        log(f"replay rebuilt: {self.buffer.size():,} positions from {len(chosen)} shards in {time.time() - t0:.0f}s")

    def gc_shards(self) -> None:
        """Delete shards older than `shard_keep_factor` x the replay window (0 = keep everything)."""
        if self.cfg.shard_keep_factor <= 0:
            return
        keep = self.cfg.shard_keep_factor * self.capacity()
        cur_shard = self.tailer.shard
        total = 0
        for s in sorted((s for s in list_shards(self.run.games) if s < cur_shard), reverse=True):
            if total >= keep:
                shard_path(self.run.games, s).unlink(missing_ok=True)
                self.shard_positions.pop(s, None)
                log(f"deleted old shard {s}")
            else:
                total += self.shard_positions.get(s, 0)

    def capacity(self) -> int:
        c = int(self.cfg.replay_growth * self.positions_ingested)
        return max(self.cfg.replay_min_capacity, min(self.cfg.replay_max_capacity, c))

    def publish_weights(self) -> None:
        if self.pretrain_left > 0:
            return  # the actor keeps playing with the teacher until the student has pretrained
        atomic_torch_save({"version": self.step, "model_size": self.current_size(),
                           "utility_mode": self.utility_mode, "budget": self.budget(),
                           "state_dict": {k: v.detach().cpu() for k, v in self.model.state_dict().items()}},
                          self.run.weights / "latest.pt")

    def write_curriculum(self) -> None:
        asc, w = self.curriculum.mix()
        atomic_write_text(self.run.curriculum_path, json.dumps(
            {"frontier": self.curriculum.frontier, "ascensions": asc, "weights": w, "step": self.step}))

    # ------------------------------------------------------------------ ingest
    def ingest(self, max_frames: int = 20000) -> int:
        frames = self.tailer.poll(max_frames)
        if not frames:
            return 0
        shard = self.tailer.shard
        payloads = [f.payload for f in frames]
        added = self.buffer.add_records(payloads, self.cfg.ingest_threads)
        for p in payloads:
            try:
                self.stats.add(parse_record(p))
            except Exception:  # noqa: BLE001 - a bad record is already counted by the buffer
                continue
        # Attribute positions to the shard the tail is on (approximate across a shard boundary).
        self.shard_positions[shard] = self.shard_positions.get(shard, 0) + added
        self.positions_ingested += added
        self.games_ingested += len(frames)
        self.buffer.set_capacity(self.capacity())
        if self.curriculum.update(self.stats):
            log(f"curriculum: frontier advanced to A{self.curriculum.frontier}")
            self.last_advance_games = self.games_ingested   # the win rate drops by design: restart the plateau window
            self.write_curriculum()
        self.check_upgrade()
        return added

    # ------------------------------------------------------------------ model-size upgrades
    def check_upgrade(self) -> None:
        s = self.stats.summary()
        if not s or len(self.stats.recent) < self.stats.window:
            return
        self.plateau.record(self.games_ingested, s["selfplay/win_rate_5k"], s["selfplay/mean_floor_5k"],
                            self.cfg.plateau_record_every)
        if self.teacher is not None or self.size_idx >= len(self.cfg.size_schedule) - 1:
            return
        verdict = self.plateau.check(self.games_ingested, self.cfg.plateau_games, self.cfg.plateau_win_delta,
                                     self.cfg.plateau_floor_delta,
                                     max(self.last_upgrade_games, self.last_advance_games))
        if verdict == "upgrade":
            self.start_upgrade()
        elif verdict == "h1_flat" and not self.h1_flat:
            log(f"WARNING (H1): no wins and no progress over the last {self.cfg.plateau_games:,} games; "
                "inspect traces/targets (no automatic action)")
        self.h1_flat = verdict == "h1_flat"

    def start_upgrade(self) -> None:
        self.teacher, self.teacher_size = self.model.eval(), self.current_size()
        self.teacher.requires_grad_(False)
        self.size_idx += 1
        self.model = build_model(self.schema, self.current_size()).to(self.device)
        self.opt = self._make_opt(self.model)
        self.size_start_step = self.step
        self.pretrain_left = self.cfg.upgrade_pretrain_steps
        self.kick_steps = 0
        self._ema = {"student": None, "teacher": None}
        self.last_upgrade_games = self.games_ingested
        log(f"UPGRADE {self.teacher_size} -> {self.current_size()} ({count_parameters(self.model) / 1e6:.2f}M params): "
            f"pretraining {self.pretrain_left} steps with kickstarting")

    def finish_pretrain(self) -> None:
        if self.size_idx == 1 and self.cfg.utility_after_upgrade:
            self.utility_mode = self.cfg.utility_after_upgrade
        log(f"student {self.current_size()} published: budget {self.budget()}, utility {self.utility_mode}")
        self.publish_weights()
        self.save_checkpoint()

    def end_kickstart(self, why: str) -> None:
        log(f"kickstarting ended after {self.kick_steps} steps ({why}); teacher {self.teacher_size} dropped")
        self.teacher, self.teacher_size = None, None

    # ------------------------------------------------------------------ training
    def lr_at(self, step: int) -> float:
        return self.cfg.lr * min(1.0, (step - self.size_start_step + 1) / max(1, self.cfg.warmup_steps))

    def train_step(self, b: dict) -> None:
        self.model.train()
        inputs, targets = batch_to_tensors(b, self.schema.num_floors, self.device)
        for g in self.opt.param_groups:
            g["lr"] = self.lr_at(self.step)
        with torch.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
            loss, metrics, out = az_loss(self.model, inputs, targets, self.loss_w, return_outputs=True)
            if self.teacher is not None:
                with torch.no_grad():
                    t_loss, _, t_out = az_loss(self.teacher, inputs, targets, self.loss_w, return_outputs=True)
                k_loss = kickstart_loss(out, t_out, inputs["act_kind"] != 0)
                metrics["kickstart/distill"] = k_loss.detach()
                metrics["kickstart/teacher_task_loss"] = t_loss.detach()
                for name, v in (("student", float(loss.detach())), ("teacher", float(t_loss))):
                    e = self._ema[name]
                    self._ema[name] = v if e is None else 0.99 * e + 0.01 * v
                loss = loss + k_loss
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.grad_clip)
        self.opt.step()
        self.step += 1
        if self.pretrain_left > 0:
            self.pretrain_left -= 1  # pretraining samples do not count toward the reuse limit
            if self.pretrain_left == 0:
                self.finish_pretrain()
        else:
            self.samples_trained += int(b["tok_type"].shape[0])
        if self.teacher is not None and self.pretrain_left == 0:
            self.kick_steps += 1
            if self.kick_steps >= 1000 and self._ema["student"] < self._ema["teacher"]:
                self.end_kickstart("student beats teacher")
            elif self.kick_steps >= self.cfg.kickstart_max_steps:
                self.end_kickstart("step limit")
        metrics["train/grad_norm"] = gn
        for k, v in metrics.items():
            self._metric_acc[k] = self._metric_acc.get(k, 0.0) + float(v)
        self._metric_n += 1
        if self.step % 100 == 0:
            self._diagnostics(inputs, targets)

    @torch.no_grad()
    def _diagnostics(self, inputs: dict, targets: dict) -> None:
        """Policy entropy per head and P(win) calibration on the current batch (H4 / calibration)."""
        self.model.eval()
        with torch.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
            out = self.model(inputs)
        logits = out["policy_logits"]
        p = torch.softmax(logits, -1)
        ent = -(p * torch.log_softmax(logits, -1).masked_fill(p <= 0, 0.0)).sum(-1)
        n_act = (inputs["act_kind"] != 0).sum(-1).float()
        multi = n_act > 1
        for head, name in ((0, "manager"), (1, "worker")):
            m = (inputs["head_id"] == head) & multi
            if m.any():
                self._diag[f"policy/entropy_{name}"] = float(ent[m].mean())
                self._diag[f"policy/norm_entropy_{name}"] = float((ent[m] / torch.log(n_act[m])).mean())
        p_win = torch.softmax(out["outcome_logits"], -1)[:, -1]
        t_win = targets["outcome"][:, -1]
        self._diag["value/p_win_pred"] = float(p_win.mean())
        self._diag["value/p_win_target"] = float(t_win.mean())

    def flush_metrics(self, extra: dict) -> dict:
        from torch.utils.tensorboard import SummaryWriter
        if self.tb is None:
            self.tb = SummaryWriter(str(self.run.tb / "learner"))
        m = {k: v / max(1, self._metric_n) for k, v in self._metric_acc.items()}
        m.update(self._diag)
        m.update(extra)
        for k, v in m.items():
            self.tb.add_scalar(k, v, self.games_ingested if k.startswith(("selfplay/", "search/", "curriculum/")) else self.step)
        hist = self.stats.floor_histogram()
        if hist.size:
            self.tb.add_histogram("selfplay/death_floor", hist, self.games_ingested)
        self.tb.flush()
        self._metric_acc, self._metric_n = {}, 0
        return m

    # ------------------------------------------------------------------ main loop
    def run_forever(self) -> None:
        resumed = self.load_checkpoint()
        if resumed:
            self.rebuild_replay()
        else:
            log(f"fresh start: model {self.current_size()} ({count_parameters(self.model) / 1e6:.2f}M params)")
        self.publish_weights()
        self.write_curriculum()
        prefetch = None
        last_log = time.time()
        last_ingest = 0.0
        try:
            while not self.run.stop_requested():
                now = time.time()
                if now - last_ingest > 2.0:
                    self.ingest()
                    last_ingest = now
                size = self.buffer.size()
                rate_limited = (self.pretrain_left == 0
                                and self.samples_trained >= self.cfg.max_reuse * self.positions_ingested)
                if size < self.cfg.min_replay or rate_limited:
                    time.sleep(0.5)
                    if now - last_log > 60:
                        self._heartbeat({"waiting": True})
                        last_log = now
                    continue
                if prefetch is None:
                    prefetch = Prefetcher(self.buffer, self.cfg.batch_size, self.cfg.seed + self.step)
                self.train_step(prefetch.get())
                if self.step % self.cfg.publish_every_steps == 0:
                    self.publish_weights()
                if time.time() - self._last_ckpt > self.cfg.checkpoint_minutes * 60:
                    self.save_checkpoint()
                if time.time() - last_log > 30:
                    self._heartbeat({})
                    last_log = time.time()
        finally:
            if prefetch is not None:
                prefetch.close()
            self.save_checkpoint()
            self.publish_weights()
            if self.tb is not None:
                self.tb.close()
            log("learner stopped")

    def _heartbeat(self, extra: dict) -> None:
        c = self.buffer.counters()
        m = self.flush_metrics({
            "replay/size": self.buffer.size(), "replay/capacity": self.capacity(),
            "replay/memory_gb": self.buffer.memory_bytes() / 1e9,
            "replay/reuse": self.samples_trained / max(1, self.positions_ingested),
            "replay/mismatches": c["mismatches"], "replay/parse_errors": c["parse_errors"],
            "replay/not_terminal": c["not_terminal"], "replay/corrupt_frames": self.tailer.corrupt,
            **self.stats.summary(),
        })
        state = {"time": time.time(), "step": self.step, "model_size": self.current_size(),
                 "utility_mode": self.utility_mode, "budget": self.budget(),
                 "upgrade": ("pretraining" if self.pretrain_left else "kickstarting" if self.teacher is not None else None),
                 "h1_flat": self.h1_flat, "games_ingested": self.games_ingested,
                 "positions_ingested": self.positions_ingested, "samples_trained": self.samples_trained,
                 "frontier": self.curriculum.frontier, "cursor": list(self.tailer.cursor), **extra,
                 "metrics": {k: float(v) for k, v in m.items()}}
        self.run.write_state("learner", state)
        keys = ("loss/total", "loss/policy", "loss/outcome", "selfplay/win_rate_1k", "selfplay/mean_floor_1k",
                "replay/size", "replay/reuse")
        log(f"step {self.step} games {self.games_ingested} " + " ".join(f"{k}={m[k]:.4g}" for k in keys if k in m))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--device", default=None)
    args = p.parse_args()
    run = RunDir(args.run)
    cfg = run.load_config()
    torch.set_num_threads(4)  # leave the cores to the self-play search threads
    Learner(run, cfg, args.device).run_forever()


if __name__ == "__main__":
    main()
