"""Standalone evaluation of an already-trained BC checkpoint against the
scrum-teacher/MCTS harness, without retraining. For re-running the harness
with a larger, more statistically trustworthy battle count than a training
run's built-in quick eval.

Usage:
    python -m stsrl.scripts.eval_checkpoint \
        --checkpoint experiments/bc/imitation_v4_tuned/checkpoint_best_simple.pt \
        --eval-battle-count 150
"""
import argparse
import json
import logging
from pathlib import Path

from stsrl.environments.battle_env import load_prerecorded_battle
from stsrl.imitation.evaluation import evaluate_policy, make_mcts_policy, make_network_policy, make_scrum_policy
from stsrl.imitation.training import load_trained_network

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Re-run the harness eval on an existing checkpoint")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--eval-battles", type=Path, default=None)
    parser.add_argument("--eval-battle-count", type=int, default=150)
    parser.add_argument("--teacher-sims", type=int, default=1000)
    parser.add_argument("--mcts-sims", type=int, default=500)
    parser.add_argument("--skip-teacher-eval", action="store_true")
    parser.add_argument("--skip-mcts-eval", action="store_true")
    parser.add_argument("--out", type=Path, default=None)
    return parser


def main():
    args = build_arg_parser().parse_args()
    net = load_trained_network(args.checkpoint, device="cpu")

    if args.eval_battles is not None:
        battles = args.eval_battles.read_text().splitlines()
    else:
        battles = load_prerecorded_battle(num_battles=None)
    battles = battles[: args.eval_battle_count]
    logger.info(f"Evaluating on {len(battles)} held-out battles")

    results = {}
    results["bc_greedy"] = evaluate_policy(make_network_policy(net, deterministic=True), battles, label="bc_greedy")

    if not args.skip_teacher_eval:
        results["scrum_teacher"] = evaluate_policy(
            make_scrum_policy(num_simulations=args.teacher_sims), battles, label="scrum_teacher")

    if not args.skip_mcts_eval:
        from stsrl.mcts.alpha_zero_mcts import MCTSConfig
        results["bc_mcts"] = evaluate_policy(
            make_mcts_policy(net, MCTSConfig(num_simulations=args.mcts_sims)), battles, label="bc_mcts")

    logger.info("=" * 80)
    logger.info(f"EVALUATION SUMMARY (n={len(battles)} battles)")
    for label, metrics in results.items():
        if metrics:
            logger.info(f"  {label:15s} win_rate={metrics['win_rate']:.3f}  hp_preserved={metrics['mean_hp_preserved']:.3f} ± {metrics['std_hp_preserved']:.3f}")
    logger.info("=" * 80)

    out = args.out or args.checkpoint.parent / f"eval_n{len(battles)}.json"
    with open(out, "w") as f:
        json.dump(results, f, indent=2, default=str)
    logger.info(f"Saved to {out}")


if __name__ == "__main__":
    main()
