"""Behavioral-cloning training + evaluation entrypoint.

Trains a `BattlePolicyValueNetwork` via behavioral cloning against recorded
scrum-teacher battle logs (see `stsrl/imitation/behavioral_cloning.py` and
`training.py`), then scores it with the policy-agnostic evaluation harness
(`stsrl/imitation/evaluation.py`) against the scrum-teacher ceiling and,
optionally, BC + AlphaZeroMCTS — the three-policy comparison that answers
"are we approaching the teacher, and does search add value?"

Usage:
    python -m stsrl.scripts.run_imitation_learning \
        --logs resources/imitation/battle_logs_A0.log \
        --experiment-dir experiments/bc \
        --experiment-name imitation_v2 \
        --max-epochs 100
"""
import argparse
import logging
from pathlib import Path

from stsrl.environments.battle_env import load_prerecorded_battle
from stsrl.imitation.behavioral_cloning import GameLogLoader
from stsrl.imitation.evaluation import (
    evaluate_policy,
    make_mcts_policy,
    make_network_policy,
    make_scrum_policy,
)
from stsrl.imitation.training import TrainingConfig, load_trained_network, run_training

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Behavioral cloning training + evaluation")
    parser.add_argument("--logs", type=Path, required=True, help="BC training log file or directory")
    parser.add_argument("--eval-battles", type=Path, default=None,
                        help="Battle-start snapshot log for the evaluation harness "
                             "(defaults to the bundled prerecorded battles)")
    parser.add_argument("--experiment-dir", type=Path, required=True)
    parser.add_argument("--experiment-name", type=str, default="imitation")
    parser.add_argument("--resume-from", type=Path, default=None,
                        help="Checkpoint to resume training from")
    parser.add_argument("--train-ratio", type=float, default=0.8)
    parser.add_argument("--value-discount-gamma", type=float, default=0.98,
                        help="Discount applied to the per-trajectory outcome by steps-to-go, "
                             "producing per-state value targets instead of one constant target "
                             "per battle (mitigates value-head overfitting on small seed counts)")

    parser.add_argument("--encoder-arm", type=str, default="simple")
    parser.add_argument("--hidden-size", type=int, default=256)
    parser.add_argument("--num-trunk-layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--policy-loss-weight", type=float, default=1.0)
    parser.add_argument("--value-loss-weight", type=float, default=1.0)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--seed", type=int, default=0)

    parser.add_argument("--eval-battle-count", type=int, default=20,
                        help="Number of held-out battles for the evaluation harness")
    parser.add_argument("--teacher-sims", type=int, default=1000)
    parser.add_argument("--mcts-sims", type=int, default=500)
    parser.add_argument("--skip-teacher-eval", action="store_true")
    parser.add_argument("--skip-mcts-eval", action="store_true",
                        help="MCTS eval is the slowest of the three policies; skip for a quick BC-only check")
    return parser


def main():
    args = build_arg_parser().parse_args()

    experiment_path = args.experiment_dir / args.experiment_name
    experiment_path.mkdir(parents=True, exist_ok=True)
    logger.info(f"Experiment path: {experiment_path}")

    logger.info(f"Loading BC logs from {args.logs}")
    if args.logs.is_dir():
        pairs = GameLogLoader.load_from_directory(args.logs, value_discount_gamma=args.value_discount_gamma)
    else:
        pairs = GameLogLoader.load_from_json(args.logs, value_discount_gamma=args.value_discount_gamma)
    logger.info(f"Loaded {len(pairs)} state-action pairs")

    train_pairs, val_pairs = GameLogLoader.split_dataset(pairs, args.train_ratio, split_by_seed=True)
    logger.info(f"Train: {len(train_pairs)}  Val: {len(val_pairs)}")

    num_actions = train_pairs[0].mask.shape[0]

    config = TrainingConfig(
        encoder_arm=args.encoder_arm,
        hidden_size=args.hidden_size,
        num_trunk_layers=args.num_trunk_layers,
        dropout=args.dropout,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        policy_loss_weight=args.policy_loss_weight,
        value_loss_weight=args.value_loss_weight,
        batch_size=args.batch_size,
        max_epochs=args.max_epochs,
        patience=args.patience,
        seed=args.seed,
    )

    summary = run_training(
        config, train_pairs, val_pairs, num_actions,
        experiment_path=experiment_path,
        resume_from=args.resume_from,
        run_name=args.encoder_arm,
    )
    logger.info(f"Training complete. Best val value_loss={summary['best_val_value_loss']:.4f}")

    net = load_trained_network(summary["checkpoint_path"], device="cpu")

    if args.eval_battles is not None:
        battles = args.eval_battles.read_text().splitlines()
    else:
        battles = load_prerecorded_battle(num_battles=None)
    battles = battles[: args.eval_battle_count]
    logger.info(f"Evaluating on {len(battles)} held-out battles")

    eval_results = {}
    eval_results["bc_greedy"] = evaluate_policy(
        make_network_policy(net, deterministic=True), battles, label="bc_greedy")

    if not args.skip_teacher_eval:
        eval_results["scrum_teacher"] = evaluate_policy(
            make_scrum_policy(num_simulations=args.teacher_sims), battles, label="scrum_teacher")

    if not args.skip_mcts_eval:
        eval_results["bc_mcts"] = evaluate_policy(
            make_mcts_policy(net), battles, label="bc_mcts")

    summary["evaluation"] = eval_results
    import json
    with open(experiment_path / "eval_summary.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)

    logger.info("=" * 80)
    logger.info("EVALUATION SUMMARY (win_rate / hp_preserved)")
    for label, metrics in eval_results.items():
        if metrics:
            logger.info(f"  {label:15s} win_rate={metrics['win_rate']:.3f}  hp_preserved={metrics['mean_hp_preserved']:.3f}")
    logger.info("=" * 80)
    logger.info(f"Experiment completed. Results saved to {experiment_path}")


if __name__ == "__main__":
    main()
