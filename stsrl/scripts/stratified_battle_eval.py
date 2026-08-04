"""Stratified battle evaluation — the compass for beating the C++ base policy.

Breaks win-rate / HP-preserved out by encounter tier (normal / elite / boss)
and act, comparing the network's MCTS policy against the native C++ base policy
(`sts.BattleAgent`, the thing we want to beat). One aggregate number hides
exactly where we lose — this makes "progress against bosses" measurable.

Runs three policies on the SAME held-out battles per tier:
  - cpp_base : native C++ battle-scrum searcher (the ceiling to beat)
  - net_greedy: trained network, mask-aware argmax (no search)
  - net_mcts : network-guided AlphaZero MCTS (the policy we're improving)

Usage (from repo root, conda env stsrl):
  python -m stsrl.scripts.stratified_battle_eval \
      --checkpoint experiments/self_play/run2_newreward/checkpoint_last_newreward_v1.pt \
      --max-per-tier 20 --mcts-sims 100 --base-sims 100 --out experiments/battle_mcts_calibration/stratified_baseline.json
"""
import argparse
import json
import logging
import os
import time
from collections import defaultdict

import numpy as np

from stsrl.environments.battle_env import load_prerecorded_battle
from stsrl.imitation.evaluation import (
    classify_battle,
    evaluate_policy_stratified,
    make_scrum_policy,
    make_network_policy,
    make_mcts_policy,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("stratified_eval")

TIER_ORDER = ["normal", "elite", "boss", "other", "all"]


def load_tagged_battles(max_per_tier, acts, seed, tiers):
    """Load all recorded battles, tag by tier/act, subsample per tier."""
    battles = load_prerecorded_battle(num_battles=None)
    tagged = []
    for b in battles:
        b = b.strip()
        if not b:
            continue
        try:
            tag = classify_battle(b)
        except Exception:
            continue
        if acts and tag.get("act") not in acts:
            continue
        if tiers and tag["tier"] not in tiers:
            continue
        tagged.append((b, tag))

    by_tier = defaultdict(list)
    for item in tagged:
        by_tier[item[1]["tier"]].append(item)

    rng = np.random.default_rng(seed)
    selected = []
    for tier, items in by_tier.items():
        idx = np.arange(len(items))
        if max_per_tier and len(items) > max_per_tier:
            idx = rng.choice(idx, size=max_per_tier, replace=False)
        selected.extend(items[i] for i in idx)
    logger.info("Selected %d battles across tiers: %s", len(selected),
                {t: min(len(v), max_per_tier) if max_per_tier else len(v) for t, v in by_tier.items()})
    return selected


def fmt_row(name, per_tier):
    cells = []
    for t in TIER_ORDER:
        m = per_tier.get(t)
        if m:
            cells.append(f"{m['win_rate']:.2f}/{m['mean_hp_preserved']:.2f}(n{m['n_battles']})")
        else:
            cells.append("     -     ")
    return f"{name:12s} " + " | ".join(f"{c:>18s}" for c in cells)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--max-per-tier", type=int, default=20)
    ap.add_argument("--acts", type=int, nargs="*", default=None,
                    help="restrict to these acts (e.g. --acts 2 3 for mid/late game)")
    ap.add_argument("--tiers", nargs="*", default=["normal", "elite", "boss"])
    ap.add_argument("--mcts-sims", type=int, default=100)
    ap.add_argument("--base-sims", type=int, default=100,
                    help="C++ base policy simulation budget (the ceiling to beat)")
    ap.add_argument("--mcts-batch", type=int, default=16)
    ap.add_argument("--hp-leaf-weight", type=float, default=0.0,
                    help="Deploy-time HP-aware leaf-value blend for net_mcts (0=off). Steers "
                         "search toward HP-preserving winning lines without retraining.")
    ap.add_argument("--leaf-rollout-sims", type=int, default=0,
                    help="cpp rollout budget used to resolve non-terminal leaves toward a real "
                         "terminal state before scoring (0=score the raw leaf state directly).")
    ap.add_argument("--forced-playout-c", type=float, default=0.0,
                    help="Forced playouts + policy-target pruning at the search root (Wu 2019 "
                         "SS3.3; 0=off). See MCTSConfig.forced_playout_c.")
    ap.add_argument("--policies", nargs="*", default=["cpp_base", "net_greedy", "net_mcts"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    from stsrl.imitation.training import load_trained_network
    from stsrl.mcts.alpha_zero_mcts import MCTSConfig

    tagged = load_tagged_battles(args.max_per_tier, set(args.acts) if args.acts else None,
                                 args.seed, set(args.tiers) if args.tiers else None)

    net = None
    if any(p.startswith("net") for p in args.policies):
        net = load_trained_network(args.checkpoint, device=args.device)

    policy_factories = {
        "cpp_base": lambda: make_scrum_policy(num_simulations=args.base_sims),
        "net_greedy": lambda: make_network_policy(net, deterministic=True),
        "net_mcts": lambda: make_mcts_policy(
            net, MCTSConfig(num_simulations=args.mcts_sims, hp_leaf_weight=args.hp_leaf_weight,
                             leaf_rollout_sims=args.leaf_rollout_sims,
                             forced_playout_c=args.forced_playout_c),
            batch_size=args.mcts_batch),
    }

    results = {}
    for name in args.policies:
        t0 = time.time()
        logger.info("=== evaluating policy: %s ===", name)
        per_tier = evaluate_policy_stratified(policy_factories[name](), tagged, group_key="tier", label=name)
        results[name] = per_tier
        logger.info("policy %s done in %.1fs", name, time.time() - t0)

    # Comparison table: win_rate / hp_preserved per tier.
    print("\n" + "=" * 110)
    print(f"STRATIFIED BATTLE EVAL  (checkpoint={os.path.basename(args.checkpoint)}, "
          f"mcts_sims={args.mcts_sims}, base_sims={args.base_sims}, acts={args.acts})")
    print("format: win_rate / hp_preserved (n)")
    print("=" * 110)
    header = f"{'policy':12s} " + " | ".join(f"{t:>18s}" for t in TIER_ORDER)
    print(header)
    print("-" * len(header))
    for name in args.policies:
        print(fmt_row(name, results[name]))
    print("=" * 110)

    # Explicit "did net_mcts beat cpp_base?" per tier.
    if "net_mcts" in results and "cpp_base" in results:
        print("\nnet_mcts vs cpp_base (d_win_rate, d_hp) per tier:")
        for t in TIER_ORDER:
            a = results["net_mcts"].get(t)
            b = results["cpp_base"].get(t)
            if a and b:
                dwin = a["win_rate"] - b["win_rate"]
                dhp = a["mean_hp_preserved"] - b["mean_hp_preserved"]
                verdict = "WIN " if (dwin > 0 or (dwin == 0 and dhp > 0)) else "lose"
                print(f"  {t:8s}: d_win={dwin:+.3f}  d_hp={dhp:+.3f}  [{verdict}]")

    if args.out:
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        with open(args.out, "w") as f:
            json.dump({"args": vars(args), "results": results}, f, indent=2, default=str)
        logger.info("wrote %s", args.out)


if __name__ == "__main__":
    main()
