"""Actor process: C++ self-play engine + GPU inference server, writing game records to shards.

python -m stsrl.az.actor --run runs/az/<name>

Hot-swaps weights from weights/latest.pt and the ascension mix from curriculum.json. On STOP it
stops the engine (in-flight games are dropped), flushes completed records and exits.
"""

from __future__ import annotations

import argparse
import json
import time

import torch

from stsrl import slaythespire as sts
from stsrl.az.config import RunDir
from stsrl.az.inference import InferenceServer
from stsrl.az.model import build_model
from stsrl.az.records import ShardWriter, list_shards
from stsrl.az.schema import Schema


def log(msg: str) -> None:
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


def load_weights(path, timeout_s: float = 600.0) -> dict:
    t0 = time.time()
    while True:
        try:
            return torch.load(path, map_location="cpu", weights_only=False)
        except (OSError, EOFError, RuntimeError):
            if time.time() - t0 > timeout_s:
                raise
            time.sleep(2.0)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--device", default=None)
    args = p.parse_args()
    run = RunDir(args.run)
    cfg = run.load_config()
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(2)  # the CPU belongs to the C++ search threads

    schema = Schema.from_engine()
    wpath = run.weights / "latest.pt"
    log("waiting for weights from the learner")
    w = load_weights(wpath)
    model_size = w.get("model_size", cfg.model_size)
    model = build_model(schema, model_size)
    model.load_state_dict(w["state_dict"])
    budget = list(w.get("budget", [cfg.full_sims, cfg.fast_sims]))
    version = int(w["version"])
    weights_mtime = wpath.stat().st_mtime

    ec = sts.az.EngineConfig()
    ec.num_threads = cfg.threads
    ec.games_per_thread = cfg.games_per_thread
    ec.full_simulations, ec.fast_simulations = budget
    ec.p_full = cfg.p_full
    ec.max_decisions_per_game = cfg.max_decisions_per_game
    # A distinct game-seed stream on every (re)start.
    ec.seed = (cfg.seed * 1_000_003 + len(list_shards(run.games)) * 7919 + int(time.time())) & 0x7FFFFFFF
    engine = sts.az.Engine(ec)
    server = InferenceServer(engine, model, schema, device=device, max_batch=cfg.max_batch,
                             utility_mode=w.get("utility_mode", cfg.utility_mode))
    server.set_utility_mode(w.get("utility_mode", cfg.utility_mode))
    writer = ShardWriter(run.games, rotate_s=cfg.shard_minutes * 60)

    curriculum_mtime = 0.0

    def apply_curriculum() -> None:
        nonlocal curriculum_mtime
        try:
            mt = run.curriculum_path.stat().st_mtime
            if mt == curriculum_mtime:
                return
            c = json.loads(run.curriculum_path.read_text())
            engine.set_ascension_mix([int(a) for a in c["ascensions"]], [float(x) for x in c["weights"]])
            curriculum_mtime = mt
            log(f"ascension mix {c['ascensions']} {c['weights']}")
        except (OSError, ValueError, KeyError):
            pass

    apply_curriculum()
    from torch.utils.tensorboard import SummaryWriter
    tb = SummaryWriter(str(run.tb / "actor"))
    engine.start()
    log(f"actor started: shard {writer.idx}, weights v{version} (model {model_size}, budget {budget}), "
        f"{cfg.threads}x{cfg.games_per_thread} games")
    t_start = time.time()
    last = {"t": time.time(), "pos": 0, "games": 0, "searches": 0, "chance": 0, "depth": 0,
            "forced": 0, "forceable": 0, "batches": 0, "states": 0, "gpu_s": 0.0}
    last_pop = last_poll = last_cur = time.time()
    try:
        while not run.stop_requested():
            server.step()
            now = time.time()
            if now - last_pop > 2.0:
                writer.write(engine.pop_records(), version)
                last_pop = now
            if now - last_poll > cfg.weights_poll_s:
                last_poll = now
                try:
                    mt = wpath.stat().st_mtime
                    if mt != weights_mtime:
                        w = load_weights(wpath, timeout_s=30)
                        new_size = w.get("model_size", model_size)
                        if new_size != model_size:
                            m2 = build_model(schema, new_size)
                            m2.load_state_dict(w["state_dict"])
                            server.replace_model(m2)
                            log(f"model size {model_size} -> {new_size}")
                            model_size = new_size
                        else:
                            server.load_state_dict(w["state_dict"])
                        new_budget = list(w.get("budget", budget))
                        if new_budget != budget:
                            engine.set_simulations(*new_budget)
                            log(f"search budget {budget} -> {new_budget}")
                            budget = new_budget
                        if w.get("utility_mode", server.utility_mode) != server.utility_mode:
                            server.set_utility_mode(w["utility_mode"])
                        version, weights_mtime = int(w["version"]), mt
                except (OSError, RuntimeError) as e:
                    log(f"weights reload failed: {e}")
            if now - last_cur > 60:
                apply_curriculum()
                last_cur = now
            if now - last["t"] > 30:
                st = engine.stats()
                dt = now - last["t"]
                d_searches = max(1, st["searches"] - last["searches"])
                batches = server.stats["batches"] - last["batches"]
                m = {
                    "throughput/positions_per_s": (st["positions_evaluated"] - last["pos"]) / dt,
                    "throughput/games_per_hour": (st["games_finished"] - last["games"]) / dt * 3600,
                    "throughput/mean_batch": (server.stats["states"] - last["states"]) / max(1, batches),
                    "throughput/server_busy": (server.stats["gpu_s"] - last["gpu_s"]) / dt,
                    "search/chance_nodes_per_search": (st["chance_nodes"] - last["chance"]) / d_searches,
                    "search/max_depth_mean": (st["depth_sum"] - last["depth"]) / d_searches,
                    "search/pick_forcing_rate": (st["forced_picks"] - last["forced"])
                    / max(1, st["forceable_decisions"] - last["forceable"]),
                    "health/invalid_actions": st["invalid_actions"],
                    "health/truncated_encodings": st["truncated_encodings"],
                    "weights_version": version,
                }
                for k, v in m.items():
                    tb.add_scalar(k, v, int(now - t_start))
                tb.flush()
                run.write_state("actor", {"time": now, "shard": writer.idx, "records_written": writer.records_written,
                                          "weights_version": version, "active_games": st["active_games"],
                                          "metrics": m})
                last = {"t": now, "pos": st["positions_evaluated"], "games": st["games_finished"],
                        "searches": st["searches"], "chance": st["chance_nodes"], "depth": st["depth_sum"],
                        "forced": st["forced_picks"], "forceable": st["forceable_decisions"],
                        "batches": server.stats["batches"], "states": server.stats["states"],
                        "gpu_s": server.stats["gpu_s"]}
                log(f"{m['throughput/positions_per_s']:,.0f} pos/s, {m['throughput/games_per_hour']:,.0f} games/h, "
                    f"batch {m['throughput/mean_batch']:.0f}, busy {m['throughput/server_busy']:.0%}, "
                    f"weights v{version}, invalid {st['invalid_actions']}")
    finally:
        engine.stop()
        writer.write(engine.pop_records(), version)
        writer.close()
        tb.close()
        log(f"actor stopped ({writer.records_written} records written this session)")


if __name__ == "__main__":
    main()
