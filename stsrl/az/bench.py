"""Throughput benchmark (engineering acceptance, not a training probe).

python -m stsrl.az.bench --seconds 60 --size S --threads 22 --games-per-thread 128

Target from the plan: >= 100k positions/s with model S.
"""

from __future__ import annotations

import argparse
import time

import torch

from stsrl import slaythespire as sts
from stsrl.az.inference import InferenceServer
from stsrl.az.model import build_model, count_parameters
from stsrl.az.schema import Schema


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--seconds", type=float, default=60)
    p.add_argument("--size", default="S")
    p.add_argument("--threads", type=int, default=22)
    p.add_argument("--games-per-thread", type=int, default=128)
    p.add_argument("--max-batch", type=int, default=4096)
    p.add_argument("--full-sims", type=int, default=64)
    p.add_argument("--fast-sims", type=int, default=16)
    args = p.parse_args()

    schema = Schema.from_engine()
    model = build_model(schema, args.size)
    print(f"model {args.size}: {count_parameters(model) / 1e6:.2f}M params")

    cfg = sts.az.EngineConfig()
    cfg.num_threads = args.threads
    cfg.games_per_thread = args.games_per_thread
    cfg.full_simulations = args.full_sims
    cfg.fast_simulations = args.fast_sims
    cfg.seed = 12345
    engine = sts.az.Engine(cfg)
    server = InferenceServer(engine, model, schema, device="cuda" if torch.cuda.is_available() else "cpu",
                             max_batch=args.max_batch)
    engine.start()
    try:
        t_start = time.perf_counter()
        warm = 10.0
        base_stats, base_pos, t_base = None, 0, None
        last_print = t_start
        while time.perf_counter() - t_start < args.seconds + warm:
            server.step()
            now = time.perf_counter()
            if t_base is None and now - t_start > warm:
                t_base, base_pos, base_stats = now, engine.stats()["positions_evaluated"], dict(server.stats)
                last_print = now
            if t_base is not None and now - last_print > 10:
                st = engine.stats()
                rate = (st["positions_evaluated"] - base_pos) / (now - t_base)
                batches = server.stats["batches"] - base_stats["batches"]
                mean_batch = (server.stats["states"] - base_stats["states"]) / max(1, batches)
                gpu_frac = (server.stats["gpu_s"] - base_stats["gpu_s"]) / (now - t_base)
                games = st["games_finished"]
                print(f"[{now - t_base:5.0f}s] {rate:,.0f} positions/s | mean batch {mean_batch:,.0f} | "
                      f"server busy {gpu_frac:.0%} | games {games} | mean floor "
                      f"{st['floor_sum'] / max(1, games):.1f} | truncated {st['truncated_encodings']} | "
                      f"invalid actions {st['invalid_actions']}")
                last_print = now
        st = engine.stats()
        rate = (st["positions_evaluated"] - base_pos) / (time.perf_counter() - t_base)
        print(f"RESULT: {rate:,.0f} positions/s (model {args.size}, {args.threads} threads x {args.games_per_thread} games)")
    finally:
        engine.stop()


if __name__ == "__main__":
    main()
