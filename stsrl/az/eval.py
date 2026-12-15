"""Fixed-seed evaluation (plan Phase 5; hypothesis H3).

  python -m stsrl.az.eval --run runs/az/a0_v1 --budgets 16 256 [--games 1000] [--ascension 0]

Plays the same fixed seed set once per budget with the run's latest weights (or --weights) and writes
<run>/eval/v<version>_A<asc>.json (+ the raw game records, one .azr per budget, for inspection).

Evaluation play differs from self-play only where it must:
  - every search uses the full budget (p_full = 1, full = fast = budget)
  - no Gumbel noise at the root (gumbel_scale = 0): the move is the sequential-halving winner
  - no pick-rate forcing, no training targets (record_targets = False)
Determinization still samples hidden information, so a seed's result is not bit-reproducible across
runs; the seed set is fixed so budgets / checkpoints are compared on the same games (paired test).

The evaluator shares the GPU and CPU with nothing: it refuses to start while the run's learner or
actor is alive unless --allow-concurrent is passed.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch

from stsrl import slaythespire as sts
from stsrl.az.config import RunDir, atomic_write_text
from stsrl.az.inference import InferenceServer
from stsrl.az.model import build_model
from stsrl.az.records import FRAME, FRAME_MAGIC, parse_record
from stsrl.az.schema import Schema

EVAL_SEED_BASE = 1_000_000_000_000  # eval seed i = base + i; training seeds are random 47-bit draws
ACT_BOSS_FLOORS = (17, 34)           # act boundaries, same as the learner's selfplay/ metrics


def eval_seeds(n: int, offset: int = 0) -> list[int]:
    return [EVAL_SEED_BASE + offset + i for i in range(n)]


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return 0.0, 1.0
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def mcnemar_p(b: int, c: int) -> float:
    """Exact two-sided McNemar p-value from the discordant pair counts b, c."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def death_act(floor: int, won: bool) -> str:
    if won:
        return "win"
    if floor <= ACT_BOSS_FLOORS[0]:
        return "act1"
    if floor <= ACT_BOSS_FLOORS[1]:
        return "act2"
    return "act3"


def play(model, schema: Schema, seeds: list[int], ascension: int, budget: int, utility_mode: str,
         threads: int, games_per_thread: int, max_batch: int, device: str, seed: int,
         max_decisions: int, log_every: float = 30.0,
         c_scale: float = 0.1, q_range_floor: float = 0.03) -> list[bytes]:
    ec = sts.az.EngineConfig()
    ec.num_threads = threads
    ec.games_per_thread = games_per_thread
    ec.full_simulations = budget
    ec.fast_simulations = budget
    ec.p_full = 1.0
    ec.eval_seeds = seeds
    ec.eval_ascension = ascension
    ec.record_targets = False
    ec.pick_forcing = False
    ec.max_decisions_per_game = max_decisions
    ec.seed = seed
    sc = ec.search
    sc.gumbel_scale = 0.0
    sc.c_scale = c_scale
    sc.q_range_floor = q_range_floor
    ec.search = sc
    engine = sts.az.Engine(ec)
    server = InferenceServer(engine, model, schema, device=device, max_batch=max_batch, utility_mode=utility_mode)
    server.set_utility_mode(utility_mode)
    records: list[bytes] = []
    engine.start()
    t0 = last = time.time()
    try:
        while not engine.eval_finished():
            server.step()
            records.extend(engine.pop_records())
            if time.time() - last > log_every:
                last = time.time()
                st = engine.stats()
                print(f"  budget {budget}: {st['games_finished']}/{len(seeds)} games, "
                      f"{st['wins']} wins, {time.time() - t0:.0f}s", flush=True)
        records.extend(engine.pop_records())
    finally:
        engine.stop()
    if engine.stats()["invalid_actions"]:
        print(f"WARNING: {engine.stats()['invalid_actions']} invalid actions", flush=True)
    return records


def summarize(records: list[bytes], max_decisions: int) -> tuple[dict, dict[int, dict]]:
    per_seed: dict[int, dict] = {}
    for r in records:
        s = parse_record(r)
        per_seed[s.seed] = {"won": s.won, "floor": s.final_floor, "hp": s.final_hp, "steps": s.n_steps,
                            "truncated": (not s.won) and s.n_steps >= max_decisions}
    n = len(per_seed)
    wins = sum(v["won"] for v in per_seed.values())
    lo, hi = wilson(wins, n)
    acts: dict[str, int] = {"act1": 0, "act2": 0, "act3": 0, "win": 0}
    for v in per_seed.values():
        acts[death_act(v["floor"], v["won"])] += 1
    summary = {
        "games": n, "wins": wins, "win_rate": wins / max(1, n), "win_rate_ci95": [lo, hi],
        "mean_floor": sum(v["floor"] for v in per_seed.values()) / max(1, n),
        "reached_act2": sum(v["floor"] > ACT_BOSS_FLOORS[0] or v["won"] for v in per_seed.values()) / max(1, n),
        "reached_act3": sum(v["floor"] > ACT_BOSS_FLOORS[1] or v["won"] for v in per_seed.values()) / max(1, n),
        "outcomes": {k: c / max(1, n) for k, c in acts.items()},
        "truncated": sum(v["truncated"] for v in per_seed.values()),
    }
    return summary, per_seed


def write_records(path: Path, records: list[bytes], version: int) -> None:
    import zlib
    with open(path, "wb") as f:
        for r in records:
            f.write(FRAME.pack(FRAME_MAGIC, len(r), zlib.crc32(r), version & 0xFFFFFFFF))
            f.write(r)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--weights", default=None, help="weights file (default <run>/weights/latest.pt)")
    p.add_argument("--budgets", type=int, nargs="+", default=[16, 256])
    p.add_argument("--games", type=int, default=1000)
    p.add_argument("--seed-offset", type=int, default=0)
    p.add_argument("--ascension", type=int, default=0)
    p.add_argument("--threads", type=int, default=22)
    p.add_argument("--games-per-thread", type=int, default=0, help="0 = enough to keep every thread busy")
    p.add_argument("--max-batch", type=int, default=4096)
    p.add_argument("--max-decisions", type=int, default=20000)
    p.add_argument("--device", default=None)
    p.add_argument("--out", default=None, help="output directory (default <run>/eval)")
    p.add_argument("--c-scale", type=float, default=0.1)
    p.add_argument("--q-floor", type=float, default=0.03, help="minimum Q range used for normalisation")
    p.add_argument("--tag", default="", help="suffix for output file names")
    p.add_argument("--allow-concurrent", action="store_true",
                   help="run even while the training processes are alive (they share the GPU/CPU)")
    args = p.parse_args(argv)

    run = RunDir(args.run)
    if not args.allow_concurrent:
        from stsrl.az.run import alive
        live = alive(run)
        if live:
            sys.exit(f"training processes are running {live}; stop the run first or pass --allow-concurrent")

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(2)
    schema = Schema.from_engine()
    wpath = Path(args.weights) if args.weights else run.weights / "latest.pt"
    w = torch.load(wpath, map_location="cpu", weights_only=False)
    size = w.get("model_size", "S")
    model = build_model(schema, size)
    model.load_state_dict(w["state_dict"])
    version = int(w.get("version", 0))
    utility_mode = w.get("utility_mode", "FH")

    seeds = eval_seeds(args.games, args.seed_offset)
    gpt = args.games_per_thread or max(1, math.ceil(len(seeds) / args.threads))
    out_dir = Path(args.out) if args.out else run.root / "eval"
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = f"v{version}_A{args.ascension}{args.tag}"
    print(f"eval {wpath} (v{version}, model {size}, utility {utility_mode}): {len(seeds)} seeds "
          f"[{seeds[0]}..{seeds[-1]}], A{args.ascension}, budgets {args.budgets}", flush=True)

    result = {"weights": str(wpath), "version": version, "model_size": size, "utility_mode": utility_mode,
              "ascension": args.ascension, "seed_base": EVAL_SEED_BASE + args.seed_offset, "games": len(seeds),
              "time": time.strftime("%Y-%m-%d %H:%M:%S"), "budgets": {}, "paired": {}}
    per_budget: dict[int, dict[int, dict]] = {}
    for b in args.budgets:
        t0 = time.time()
        recs = play(model, schema, seeds, args.ascension, b, utility_mode, args.threads, gpt, args.max_batch,
                    device, seed=0xE7A1 + b, max_decisions=args.max_decisions,
                    c_scale=args.c_scale, q_range_floor=args.q_floor)
        write_records(out_dir / f"{tag}_b{b}.azr", recs, version)
        summary, per_seed = summarize(recs, args.max_decisions)
        summary["seconds"] = time.time() - t0
        result["budgets"][str(b)] = summary
        per_budget[b] = per_seed
        lo, hi = summary["win_rate_ci95"]
        print(f"budget {b:5d}: win {summary['win_rate']:.1%} [{lo:.1%}, {hi:.1%}]  mean floor "
              f"{summary['mean_floor']:.1f}  act2 {summary['reached_act2']:.0%}  act3 {summary['reached_act3']:.0%}  "
              f"({summary['seconds']:.0f}s)", flush=True)

    bs = sorted(per_budget)
    for i, lo_b in enumerate(bs):
        for hi_b in bs[i + 1:]:
            a, c = per_budget[lo_b], per_budget[hi_b]
            common = sorted(set(a) & set(c))
            only_hi = sum(c[s]["won"] and not a[s]["won"] for s in common)
            only_lo = sum(a[s]["won"] and not c[s]["won"] for s in common)
            diff = (only_hi - only_lo) / max(1, len(common))
            floor_diff = sum(c[s]["floor"] - a[s]["floor"] for s in common) / max(1, len(common))
            result["paired"][f"{hi_b}_vs_{lo_b}"] = {
                "games": len(common), "win_rate_diff": diff, "only_high_won": only_hi, "only_low_won": only_lo,
                "mcnemar_p": mcnemar_p(only_hi, only_lo), "mean_floor_diff": floor_diff}
            print(f"{hi_b} vs {lo_b}: win diff {diff:+.1%} (McNemar p={mcnemar_p(only_hi, only_lo):.3g}), "
                  f"floor diff {floor_diff:+.2f}", flush=True)

    result["per_seed"] = {str(b): {str(s): v for s, v in per_budget[b].items()} for b in bs}
    out = out_dir / f"{tag}.json"
    atomic_write_text(out, json.dumps(result, indent=1))
    print(f"wrote {out}", flush=True)


if __name__ == "__main__":
    main()
