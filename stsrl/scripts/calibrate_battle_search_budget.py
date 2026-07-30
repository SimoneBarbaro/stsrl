"""Sims-budget sweep for the C++ heuristic battle searcher (`sts.BattleAgent`),
run per-instance on real recorded battle-start states, to see whether raising
search budget converges toward a per-instance "Oracle" outcome.

Motivation: a single pooled win-rate over a mixed dataset (unwinnable fights,
trivial fights, hard bosses) is not a good measure of search quality — it's
dominated by which battles happen to be in the sample. Instead this sweeps
budget per *individual* battle instance (same starting state, same deck/relics/
floor) and tracks whether the outcome (HP-preserved fraction, win rate) keeps
improving with more sims or plateaus — the plateau is that instance's own
empirical Oracle.

Battle-start states are pulled from the recorded BC dataset
(`resources/imitation/battle_logs_A0.log`, see `stsrl.imitation.trajectories`),
grouped into per-battle trajectories, and reconstructed into a live
`sts.BattleContext` via the same `init_from_json` pattern used by
`GameStateActionPair.from_record` (`stsrl/imitation/behavioral_cloning.py`).

For each selected instance and each budget, N independent trials are run with
`bc.copy()` + `randomize_rng_counters()` (varies monster AI rolls / draw
shuffles while keeping the same starting deck/relics/HP/floor), resolving the
full battle by repeatedly re-searching and executing one action at a time —
the same pattern `StsSkipbattleEnvironment.step`'s heuristic branch uses
(`stsrl/environments/sts_env.py`).

Usage:
    conda run -n stsrl python -m stsrl.scripts.calibrate_battle_search_budget \
        --log-file resources/imitation/battle_logs_A0.log \
        --budgets 50,100,200,400,800,1600,3200 \
        --trials 8 \
        --out experiments/battle_mcts_calibration/budget_sweep.json
"""
import argparse
import json
import logging
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

import stsrl.slaythespire as sts
from stsrl.imitation.trajectories import Record, group_trajectories, load_records

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")


# Default subsample: one representative instance per encounter, spanning
# normal / elite / boss tiers, picked from the encounter-frequency scan of
# resources/imitation/battle_logs_A0.log (most common instance of each).
DEFAULT_ENCOUNTERS: List[Tuple[str, ...]] = [
    ("Jaw Worm",),                         # normal
    ("Louse", "Louse"),                    # normal
    ("Gremlin Nob",),                      # elite
    ("Lagavulin",),                        # elite
    ("Sentry", "Sentry", "Sentry"),        # elite
    ("The Guardian",),                     # boss (Act 1)
    ("Slime Boss",),                       # boss (Act 1)
    ("Hexaghost",),                        # boss (Act 1)
]


def monster_names(rec: Record) -> Tuple[str, ...]:
    combat = rec.state.get("combat_state") or {}
    monsters = combat.get("monsters", [])
    return tuple(sorted(m.get("name") or m.get("id") for m in monsters))


def select_instances(trajectories: List[List[Record]],
                      encounters: List[Tuple[str, ...]]) -> Dict[Tuple[str, ...], Record]:
    """First recorded battle-start Record matching each requested encounter."""
    selected: Dict[Tuple[str, ...], Record] = {}
    for traj in trajectories:
        rec = traj[0]
        names = monster_names(rec)
        if names in encounters and names not in selected:
            selected[names] = rec
        if len(selected) == len(encounters):
            break
    missing = [e for e in encounters if e not in selected]
    if missing:
        logger.warning("No recorded instance found for encounters: %s", missing)
    return selected


def build_battle_context(rec: Record) -> sts.BattleContext:
    gc = sts.GameContext()
    gc.init_from_json(rec.state_json)
    bc = sts.BattleContext()
    bc.init_from_json(gc, rec.state_json)
    return bc


def resolve_battle(bc: sts.BattleContext, sims: int) -> sts.BattleContext:
    """Repeatedly search + execute one action at a time until the battle ends,
    mirroring StsSkipbattleEnvironment.step's heuristic-resolution branch."""
    while bc.outcome == sts.BattleOutcome.UNDECIDED:
        searcher = sts.BattleAgent(bc)
        searcher.search(sims)
        if len(searcher.best_action_sequence) > 0:
            bc.execute(searcher.best_action_sequence[0])
        else:
            bc.execute(bc.get_available_actions()[0])
    return bc


def run_trial(bc_start: sts.BattleContext, sims: int, randomize: bool) -> Tuple[bool, float]:
    bc = bc_start.copy()
    if randomize:
        offset = int(np.random.randint(1, 2 ** 20))
        bc.randomize_rng_counters(offset)
    bc = resolve_battle(bc, sims)
    won = bc.outcome == sts.BattleOutcome.PLAYER_VICTORY
    hp_frac = (bc.player.hp / bc.player.max_hp) if bc.player.max_hp > 0 else 0.0
    return won, hp_frac


def sweep_instance(name: Tuple[str, ...], rec: Record, budgets: List[int],
                    trials: int, seed: int) -> Dict:
    bc_start = build_battle_context(rec)
    start_hp = bc_start.player.hp
    max_hp = bc_start.player.max_hp
    results = []
    for budget in budgets:
        wins, hp_fracs = [], []
        t0 = time.time()
        for trial_idx in range(trials):
            # Trial 0 keeps the recorded RNG counters (reproduces the actual
            # recorded outcome distribution); the rest are randomized to
            # sample variance around this same starting state.
            won, hp_frac = run_trial(bc_start, budget, randomize=(trial_idx > 0))
            wins.append(won)
            hp_fracs.append(hp_frac)
        elapsed = time.time() - t0
        results.append({
            "budget": budget,
            "win_rate": float(np.mean(wins)),
            "mean_hp_frac": float(np.mean(hp_fracs)),
            "std_hp_frac": float(np.std(hp_fracs)),
            "trials": trials,
            "wall_time_s": elapsed,
            "s_per_trial": elapsed / trials,
        })
        logger.info("  %-40s budget=%5d  win_rate=%.2f  hp_frac=%.3f +/- %.3f  (%.2fs/trial)",
                    "+".join(name), budget, results[-1]["win_rate"],
                    results[-1]["mean_hp_frac"], results[-1]["std_hp_frac"],
                    results[-1]["s_per_trial"])
    return {
        "encounter": list(name),
        "floor": rec.floor,
        "seed": rec.seed,
        "start_hp": start_hp,
        "max_hp": max_hp,
        "budgets": results,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Sims-budget sweep of sts.BattleAgent on recorded battle instances")
    p.add_argument("--log-file", type=str, default="resources/imitation/battle_logs_A0.log")
    p.add_argument("--budgets", type=str, default="50,100,200,400,800,1600,3200")
    p.add_argument("--trials", type=int, default=8, help="Independent RNG-randomized trials per (instance, budget)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--encounters", type=str, default=None,
                    help="Comma-separated '|'-joined monster-name tuples to override DEFAULT_ENCOUNTERS, "
                         "e.g. 'Jaw Worm,Louse|Louse'")
    p.add_argument("--out", type=Path, default=Path("experiments/battle_mcts_calibration/budget_sweep.json"))
    return p


def main():
    args = build_arg_parser().parse_args()
    np.random.seed(args.seed)
    budgets = [int(b) for b in args.budgets.split(",")]

    if args.encounters:
        encounters = [tuple(e.split("|")) for e in args.encounters.split(",")]
    else:
        encounters = DEFAULT_ENCOUNTERS

    records = load_records(Path(args.log_file))
    trajectories = group_trajectories(records)
    instances = select_instances(trajectories, encounters)

    all_results = []
    for name, rec in instances.items():
        logger.info("=== Encounter %s (floor=%d, start_hp=%d) ===", "+".join(name), rec.floor, rec.current_hp)
        all_results.append(sweep_instance(name, rec, budgets, args.trials, args.seed))

    output = {
        "config": {"log_file": args.log_file, "budgets": budgets, "trials": args.trials, "seed": args.seed},
        "instances": all_results,
    }
    print(json.dumps(output, indent=2))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(output, f, indent=2)
        logger.info("Wrote %s", args.out)


if __name__ == "__main__":
    main()
