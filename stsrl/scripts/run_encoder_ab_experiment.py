"""Encoder A/B experiment: simple (`BattleEmbeddingModule`) vs attention
(`AttentionBattleEncoder`), trained under **identical** conditions (same data
split, seed, trunk/heads, optimizer, epochs, masked losses, value targets) and
compared on the Workstream-B diagnostics plus the Workstream-A win-rate/HP
harness.

This exists to settle the encoder question empirically rather than by
argument: `BattleEmbeddingModule` is a concatenation of independent, bias-free
linear maps with no interaction between hand cards or monsters before the
first nonlinearity, which is a plausible capacity ceiling — but "plausible" is
not a result. Adopt the attention encoder only if it shows a clear, consistent
lift in value calibration and/or masked top-3 accuracy; otherwise this script
produces a documented negative result instead of a hunch.

Usage:
    python -m stsrl.scripts.run_encoder_ab_experiment \
        --logs resources/imitation/battle_logs_A0.log \
        --experiment-dir experiments/encoder_ab \
        --max-epochs 60
"""
import argparse
import json
import logging
from pathlib import Path

from stsrl.environments.battle_env import load_prerecorded_battle
from stsrl.imitation.behavioral_cloning import GameLogLoader
from stsrl.imitation.evaluation import evaluate_policy, make_network_policy
from stsrl.imitation.training import TrainingConfig, load_trained_network, run_training

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)

ARMS = ["simple", "attention"]


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Simple vs attention battle encoder A/B experiment")
    parser.add_argument("--logs", type=Path, required=True)
    parser.add_argument("--eval-battles", type=Path, default=None)
    parser.add_argument("--experiment-dir", type=Path, required=True)
    parser.add_argument("--train-ratio", type=float, default=0.8)
    parser.add_argument("--value-discount-gamma", type=float, default=0.98)
    parser.add_argument("--hidden-size", type=int, default=256)
    parser.add_argument("--num-trunk-layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--value-loss-weight", type=float, default=1.0)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-epochs", type=int, default=60)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--eval-battle-count", type=int, default=20)
    return parser


def main():
    args = build_arg_parser().parse_args()
    experiment_path = args.experiment_dir
    experiment_path.mkdir(parents=True, exist_ok=True)

    logger.info(f"Loading BC logs from {args.logs}")
    pairs = (GameLogLoader.load_from_directory(args.logs, value_discount_gamma=args.value_discount_gamma)
              if args.logs.is_dir()
              else GameLogLoader.load_from_json(args.logs, value_discount_gamma=args.value_discount_gamma))
    # Same split for both arms: this is the "identical conditions" the A/B
    # comparison depends on.
    train_pairs, val_pairs = GameLogLoader.split_dataset(pairs, args.train_ratio, split_by_seed=True)
    num_actions = train_pairs[0].mask.shape[0]
    logger.info(f"Train: {len(train_pairs)}  Val: {len(val_pairs)}  Actions: {num_actions}")

    if args.eval_battles is not None:
        battles = args.eval_battles.read_text().splitlines()
    else:
        battles = load_prerecorded_battle(num_battles=None)
    battles = battles[: args.eval_battle_count]

    results = {}
    for arm in ARMS:
        config = TrainingConfig(
            encoder_arm=arm,
            hidden_size=args.hidden_size,
            num_trunk_layers=args.num_trunk_layers,
            dropout=args.dropout,
            learning_rate=args.learning_rate,
            weight_decay=args.weight_decay,
            value_loss_weight=args.value_loss_weight,
            batch_size=args.batch_size,
            max_epochs=args.max_epochs,
            patience=args.patience,
            seed=args.seed,  # identical seed across arms
        )
        logger.info(f"=== Training arm: {arm} ===")
        summary = run_training(config, train_pairs, val_pairs, num_actions,
                              experiment_path=experiment_path, run_name=arm)

        net = load_trained_network(summary["checkpoint_path"], device="cpu")
        harness_metrics = evaluate_policy(make_network_policy(net, deterministic=True),
                                         battles, label=f"{arm}_bc_greedy")

        results[arm] = {
            "final_val_metrics": summary["final_val_metrics"],
            "best_val_value_loss": summary["best_val_value_loss"],
            "harness_metrics": harness_metrics,
        }

    with open(experiment_path / "encoder_ab_comparison.json", "w") as f:
        json.dump(results, f, indent=2, default=str)

    logger.info("=" * 90)
    logger.info(f"{'metric':30s} {'simple':>15s} {'attention':>15s} {'delta':>15s}")
    rows = [
        ("val_value_loss (lower better)", "best_val_value_loss", None),
        ("val_top1_accuracy", "final_val_metrics", "top1_accuracy"),
        ("val_top3_accuracy", "final_val_metrics", "top3_accuracy"),
        ("val_value_correlation", "final_val_metrics", "value_correlation"),
        ("harness_win_rate", "harness_metrics", "win_rate"),
        ("harness_hp_preserved", "harness_metrics", "mean_hp_preserved"),
    ]
    for label, key, subkey in rows:
        s_val = results["simple"][key] if subkey is None else results["simple"][key].get(subkey)
        a_val = results["attention"][key] if subkey is None else results["attention"][key].get(subkey)
        if s_val is None or a_val is None:
            continue
        delta = a_val - s_val
        logger.info(f"{label:30s} {s_val:15.4f} {a_val:15.4f} {delta:+15.4f}")
    logger.info("=" * 90)
    logger.info(
        "Verdict rule: adopt 'attention' only if it shows a clear, consistent lift "
        "in val_value_correlation and/or val_top3_accuracy (and does not regress "
        "harness win_rate/hp_preserved). A negative result here is a valid outcome — "
        "keep 'simple' and record why."
    )
    logger.info(f"Full comparison saved to {experiment_path / 'encoder_ab_comparison.json'}")


if __name__ == "__main__":
    main()
