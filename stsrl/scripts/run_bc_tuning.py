"""Optuna hyperparameter sweep for behavioral cloning.

Sweeps learning rate, trunk width/depth, dropout, and the policy/value loss
weighting, with pruning driven by the **same validation value-loss metric**
that drives early stopping in `stsrl.imitation.training.run_training` — the
value model is the Phase-1 deliverable, so that is what tuning optimizes for.
The study (and the best trial's config) is persisted to disk so the winning
configuration is reproducible.

Usage:
    python -m stsrl.scripts.run_bc_tuning \
        --logs resources/imitation/battle_logs_A0.log \
        --experiment-dir experiments/bc_tuning \
        --study-name bc_v1 \
        --n-trials 30
"""
import argparse
import json
import logging
from pathlib import Path

import optuna

from stsrl.imitation.behavioral_cloning import GameLogLoader
from stsrl.imitation.training import TrainingConfig, run_training

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Optuna sweep for BC hyperparameters")
    parser.add_argument("--logs", type=Path, required=True)
    parser.add_argument("--experiment-dir", type=Path, required=True)
    parser.add_argument("--study-name", type=str, default="bc_tuning")
    parser.add_argument("--n-trials", type=int, default=30)
    parser.add_argument("--train-ratio", type=float, default=0.8)
    parser.add_argument("--max-epochs", type=int, default=40)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--encoder-arms", type=str, nargs="+", default=["simple"],
                        help="Encoder arms to include in the search space "
                             "(e.g. 'simple attention' once the D-workstream arm is registered)")
    return parser


def make_objective(train_pairs, val_pairs, num_actions, experiment_path, args):
    def objective(trial: optuna.Trial) -> float:
        config = TrainingConfig(
            encoder_arm=trial.suggest_categorical("encoder_arm", args.encoder_arms),
            hidden_size=trial.suggest_categorical("hidden_size", [128, 256, 384]),
            num_trunk_layers=trial.suggest_int("num_trunk_layers", 1, 3),
            dropout=trial.suggest_float("dropout", 0.0, 0.3),
            learning_rate=trial.suggest_float("learning_rate", 1e-4, 1e-2, log=True),
            weight_decay=trial.suggest_float("weight_decay", 1e-6, 1e-3, log=True),
            value_loss_weight=trial.suggest_float("value_loss_weight", 0.5, 3.0),
            policy_loss_weight=1.0,
            batch_size=64,
            max_epochs=args.max_epochs,
            patience=args.patience,
            seed=trial.number,
        )

        def epoch_callback(epoch, val_metrics):
            trial.report(val_metrics["value_loss"], step=epoch)
            if trial.should_prune():
                raise optuna.TrialPruned()

        summary = run_training(
            config, train_pairs, val_pairs, num_actions,
            experiment_path=experiment_path,
            run_name=f"trial_{trial.number}",
            epoch_callback=epoch_callback,
        )
        return summary["best_val_value_loss"]

    return objective


def main():
    args = build_arg_parser().parse_args()
    experiment_path = args.experiment_dir
    experiment_path.mkdir(parents=True, exist_ok=True)

    logger.info(f"Loading BC logs from {args.logs}")
    pairs = (GameLogLoader.load_from_directory(args.logs) if args.logs.is_dir()
              else GameLogLoader.load_from_json(args.logs))
    train_pairs, val_pairs = GameLogLoader.split_dataset(pairs, args.train_ratio, split_by_seed=True)
    num_actions = train_pairs[0].mask.shape[0]
    logger.info(f"Train: {len(train_pairs)}  Val: {len(val_pairs)}  Actions: {num_actions}")

    storage = f"sqlite:///{experiment_path / (args.study_name + '.db')}"
    study = optuna.create_study(
        study_name=args.study_name,
        storage=storage,
        direction="minimize",
        load_if_exists=True,
        pruner=optuna.pruners.MedianPruner(n_warmup_steps=5),
    )
    study.optimize(
        make_objective(train_pairs, val_pairs, num_actions, experiment_path, args),
        n_trials=args.n_trials,
    )

    logger.info(f"Best trial: value_loss={study.best_value:.4f}  params={study.best_params}")
    with open(experiment_path / f"{args.study_name}_best_config.json", "w") as f:
        json.dump({"best_value": study.best_value, "best_params": study.best_params}, f, indent=2)
    logger.info(f"Study persisted at {storage}; best config saved to "
               f"{experiment_path / (args.study_name + '_best_config.json')}")


if __name__ == "__main__":
    main()
