"""Run control for AlphaZero training: start / resume / stop / status.

  python -m stsrl.az.run start  --run runs/az/a0_v1 [--set key=value ...]
  python -m stsrl.az.run stop   --run runs/az/a0_v1 [--kill]
  python -m stsrl.az.run resume --run runs/az/a0_v1
  python -m stsrl.az.run status --run runs/az/a0_v1

`start` writes config.json and launches the learner and actor as detached background processes
(logs in <run>/logs). `stop` creates the STOP file and waits for both to checkpoint/flush and exit.
`resume` relaunches them on the existing config; they continue from their checkpoints and cursors.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import subprocess
import sys
import time
from dataclasses import fields
from pathlib import Path

from stsrl.az.config import RunConfig, RunDir, atomic_write_text

REPO = Path(__file__).resolve().parents[2]
PROCESSES = ("learner", "actor")


def pid_alive(pid: int) -> bool:
    if os.name == "nt":
        k32 = ctypes.windll.kernel32
        h = k32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
        if not h:
            return False
        code = ctypes.c_ulong()
        ok = k32.GetExitCodeProcess(h, ctypes.byref(code))
        k32.CloseHandle(h)
        return bool(ok) and code.value == 259  # STILL_ACTIVE
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def read_pids(run: RunDir) -> dict:
    try:
        return json.loads(run.pids_path.read_text())
    except (OSError, ValueError):
        return {}


def alive(run: RunDir) -> dict[str, int]:
    return {name: pid for name, pid in read_pids(run).items() if pid_alive(int(pid))}


def launch(run: RunDir) -> None:
    running = alive(run)
    if running:
        sys.exit(f"already running: {running}")
    run.stop_path.unlink(missing_ok=True)
    pids = {}
    flags = 0
    if os.name == "nt":
        flags = subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.DETACHED_PROCESS | subprocess.CREATE_NO_WINDOW
    env = dict(os.environ, MKL_THREADING_LAYER="SEQUENTIAL", OMP_NUM_THREADS="4")  # see stsrl/az/__init__.py
    for name in PROCESSES:  # the learner first: it publishes the initial weights
        logf = open(run.logs / f"{name}.log", "ab")
        proc = subprocess.Popen([sys.executable, "-u", "-m", f"stsrl.az.{name}", "--run", str(run.root)],
                                cwd=str(REPO), stdout=logf, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                creationflags=flags, close_fds=True, env=env)
        pids[name] = proc.pid
        time.sleep(2.0)
    atomic_write_text(run.pids_path, json.dumps(pids))
    print(f"launched {pids}; logs in {run.logs}")


def parse_overrides(items: list[str]) -> dict:
    types = {f.name: f.type for f in fields(RunConfig)}
    out = {}
    for it in items:
        k, _, v = it.partition("=")
        if k not in types:
            sys.exit(f"unknown config key {k!r}")
        cur = getattr(RunConfig(), k)
        if isinstance(cur, bool):
            out[k] = v.lower() in ("1", "true", "yes")
        elif isinstance(cur, int):
            out[k] = int(float(v))
        elif isinstance(cur, float):
            out[k] = float(v)
        elif isinstance(cur, (dict, list)):
            out[k] = json.loads(v)
        else:
            out[k] = v
    return out


def cmd_start(run: RunDir, overrides: list[str]) -> None:
    if run.config_path.exists():
        sys.exit(f"{run.config_path} exists: use `resume` (or a new --run directory)")
    run.create()
    cfg = RunConfig(name=run.root.name, **parse_overrides(overrides))
    run.save_config(cfg)
    print(cfg.to_json())
    launch(run)


def cmd_resume(run: RunDir, overrides: list[str]) -> None:
    if not run.config_path.exists():
        sys.exit(f"no run at {run.root}")
    if overrides:
        cfg = run.load_config()
        for k, v in parse_overrides(overrides).items():
            setattr(cfg, k, v)
        run.save_config(cfg)
        print(f"config updated: {overrides}")
    run.create()
    launch(run)


def cmd_stop(run: RunDir, kill: bool, timeout: float = 300.0) -> None:
    run.stop_path.write_text(time.strftime("%Y-%m-%d %H:%M:%S"))
    t0 = time.time()
    while alive(run) and time.time() - t0 < timeout and not kill:
        time.sleep(1.0)
    left = alive(run)
    if left:
        if not kill:
            print(f"still running after {timeout:.0f}s: {left}; use --kill to force")
            return
        for name, pid in left.items():
            subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"] if os.name == "nt" else ["kill", "-9", str(pid)],
                           capture_output=True)
        print(f"killed {left}")
    print("stopped")


def fmt_age(t: float | None) -> str:
    if not t:
        return "never"
    s = time.time() - t
    return f"{s:.0f}s ago" if s < 120 else f"{s / 60:.0f}m ago"


def cmd_status(run: RunDir) -> None:
    cfg = run.load_config()
    pids = read_pids(run)
    print(f"run {run.root}  (model {cfg.model_size}, utility {cfg.utility_mode})")
    print("processes: " + ", ".join(f"{n}={'UP' if pid_alive(int(p)) else 'down'}({p})" for n, p in pids.items())
          + ("  [STOP requested]" if run.stop_requested() else ""))
    ls = run.read_state("learner") or {}
    a = run.read_state("actor") or {}
    lm, am = ls.get("metrics", {}), a.get("metrics", {})
    print(f"learner  ({fmt_age(ls.get('time'))}): step {ls.get('step', 0):,}  games {ls.get('games_ingested', 0):,}  "
          f"positions {ls.get('positions_ingested', 0):,}  frontier A{ls.get('frontier', 0)}"
          + ("  [waiting for data]" if ls.get("waiting") else ""))
    print(f"actor    ({fmt_age(a.get('time'))}): {am.get('throughput/positions_per_s', 0):,.0f} pos/s  "
          f"{am.get('throughput/games_per_hour', 0):,.0f} games/h  batch {am.get('throughput/mean_batch', 0):.0f}  "
          f"busy {am.get('throughput/server_busy', 0):.0%}  weights v{a.get('weights_version', 0)}  "
          f"invalid actions {am.get('health/invalid_actions', 0):.0f}")
    groups = ("selfplay/", "search/", "loss/", "policy/", "value/", "replay/", "curriculum/")
    for g in groups:
        items = [(k, v) for k, v in sorted(lm.items()) if k.startswith(g)]
        if items:
            print(f"  {g:12s} " + "  ".join(f"{k[len(g):]}={v:.4g}" for k, v in items))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=("start", "resume", "stop", "status"))
    p.add_argument("--run", required=True)
    p.add_argument("--set", nargs="*", default=[], help="config overrides key=value")
    p.add_argument("--kill", action="store_true")
    p.add_argument("--timeout", type=float, default=300.0)
    args = p.parse_args()
    run = RunDir(args.run)
    if args.command == "start":
        cmd_start(run, args.set)
    elif args.command == "resume":
        cmd_resume(run, args.set)
    elif args.command == "stop":
        cmd_stop(run, args.kill, args.timeout)
    else:
        cmd_status(run)


if __name__ == "__main__":
    main()
