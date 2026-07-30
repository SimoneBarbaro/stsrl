"""Filter a self-play seed-state pool, removing states that trigger an
UNINTERRUPTIBLE native (C++) infinite loop in battle resolution.

Seed states for game-level self-play (see
``stsrl.trainer.game_self_play_trainer``) are reconstructed *mid-battle* from a
recorded battle log via ``GameContext.init_from_json`` +
``BattleContext.init_from_json``. Most resolve instantly, but a small fraction
(~2% empirically) send the C++ ``BattleAgent`` heuristic into an infinite loop
that no Python-level turn cap can interrupt — it spins a core forever and, in a
Ray actor pool, wedges the whole iteration.

The training loop already tolerates this at runtime (``iteration_timeout_s``
kills and respawns hung actors), but paying that ~5-minute penalty repeatedly
every run is wasteful. This script finds the bad states once, offline, and
writes the surviving clean pool as a plain JSON list of state-JSON strings that
``load_seed_states`` consumes directly (a ``.json`` path).

Because a hang is uninterruptible in-process, detection is done out-of-process:
a parent watchdog spawns a worker that resolves states in order, writing a
heartbeat before each; if the heartbeat stalls past ``--hang-seconds`` the
worker is killed, the offending index recorded as bad, and the worker restarted
just past it.

Usage:
    python -m stsrl.scripts.filter_seed_states \
        --log resources/imitation/battle_logs_A0.log --min-floor 17 \
        --out resources/imitation/clean_seed_states_A0.json
"""
import argparse
import json
import os
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path


def _run_worker(start: int, log: str, min_floor: int, sims: int, res_path: str) -> None:
    """Worker mode: resolve seed states from ``start`` onward, appending a
    START heartbeat and a DONE line per index to ``res_path`` (line-flushed)."""
    # Force import of the in-tree package, not any installed site-packages copy,
    # since this file is run as a script (sys.path[0] would otherwise be its dir).
    repo_root = str(Path(__file__).resolve().parents[2])
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)
    import stsrl.slaythespire as sts
    from stsrl.trainer.game_self_play_trainer import load_seed_states
    from stsrl.mcts.game_mcts import resolve_battle_via_heuristic

    states = load_seed_states(log, min_floor)
    n = len(states)
    if start == 0:
        with open(res_path, "w") as f:
            f.write(f"# N={n}\n"); f.flush()
    for i in range(start, n):
        with open(res_path, "a") as f:
            f.write(f"START\t{i}\n"); f.flush()
        gc = sts.GameContext()
        gc.init_from_json(states[i])
        t0 = time.time()
        outcome = resolve_battle_via_heuristic(gc, sims, battle_json=states[i])
        with open(res_path, "a") as f:
            f.write(f"DONE\t{i}\t{outcome}\t{time.time() - t0:.2f}\n"); f.flush()
    with open(res_path, "a") as f:
        f.write("ALLDONE\n"); f.flush()


def _read_progress(res_path: str):
    done, info, last_start, alldone, n = set(), {}, None, False, None
    if not os.path.exists(res_path):
        return last_start, done, info, alldone, n
    with open(res_path) as f:
        for line in f:
            p = line.rstrip("\n").split("\t")
            if p[0].startswith("# N="):
                n = int(p[0].split("=")[1])
            elif p[0] == "START":
                last_start = int(p[1])
            elif p[0] == "DONE":
                idx = int(p[1]); done.add(idx); info[idx] = (p[2], float(p[3]))
            elif p[0] == "ALLDONE":
                alldone = True
    return last_start, done, info, alldone, n


def _run_parent(args) -> None:
    res_path = args.out + ".progress.tsv"
    if os.path.exists(res_path):
        os.remove(res_path)
    start, bad = 0, []
    while True:
        proc = subprocess.Popen(
            [sys.executable, "-u", os.path.abspath(__file__), "--worker",
             "--worker-start", str(start), "--log", args.log,
             "--min-floor", str(args.min_floor), "--sims", str(args.sims),
             "--res-path", res_path],
            cwd=str(Path(__file__).resolve().parents[2]))
        last_seen, last_change, restart_at = None, time.time(), None
        while True:
            time.sleep(2)
            rc = proc.poll()
            last_start, done, info, alldone, n = _read_progress(res_path)
            if alldone:
                break
            if last_start != last_seen:
                last_seen, last_change = last_start, time.time()
            if (last_start is not None and last_start not in done
                    and time.time() - last_change > args.hang_seconds):
                bad.append(last_start)
                print(f"HANG at idx {last_start} -> kill & skip", flush=True)
                proc.kill()
                try: proc.wait(timeout=10)
                except Exception: pass
                restart_at = last_start + 1
                break
            if rc is not None:
                restart_at = (last_start + 1) if last_start is not None else start
                print(f"worker exited rc={rc} without ALLDONE; resume at {restart_at}", flush=True)
                break
        last_start, done, info, alldone, n = _read_progress(res_path)
        if alldone or (n is not None and restart_at is not None and restart_at >= n):
            break
        if restart_at is None:
            break
        start = restart_at

    last_start, done, info, alldone, n = _read_progress(res_path)
    clean = sorted(done)
    states = _load_states(args.log, args.min_floor)
    clean_states = [states[i] for i in clean if i < len(states)]
    with open(args.out, "w") as f:
        json.dump(clean_states, f)
    oc_cnt = Counter(info[i][0] for i in clean)
    print("\n=== filter_seed_states complete ===")
    print(f"total: {n}   clean: {len(clean)}   native-hang: {len(bad)} -> {sorted(bad)}")
    print(f"clean outcome breakdown: {dict(oc_cnt)}")
    print(f"wrote {len(clean_states)} clean seed states -> {args.out}")


def _load_states(log: str, min_floor: int):
    repo_root = str(Path(__file__).resolve().parents[2])
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)
    from stsrl.trainer.game_self_play_trainer import load_seed_states
    return load_seed_states(log, min_floor)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--log", default="resources/imitation/battle_logs_A0.log")
    ap.add_argument("--min-floor", type=int, default=17)
    ap.add_argument("--sims", type=int, default=30)
    ap.add_argument("--out", default="resources/imitation/clean_seed_states_A0.json")
    ap.add_argument("--hang-seconds", type=float, default=15.0)
    ap.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--worker-start", type=int, default=0, help=argparse.SUPPRESS)
    ap.add_argument("--res-path", default="", help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.worker:
        _run_worker(args.worker_start, args.log, args.min_floor, args.sims, args.res_path)
    else:
        _run_parent(args)


if __name__ == "__main__":
    main()
