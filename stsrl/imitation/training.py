"""Experiment infrastructure for behavioral cloning: config, resumable
checkpointing, TensorBoard logging, LR scheduling, and metric-driven early
stopping. This is what turns `BehavioralCloningTrainer` (the loss/step logic
in `behavioral_cloning.py`) into a real, reproducible ML experiment rather
than a one-shot script.

Early stopping and "best" checkpoint selection both track `checkpoint_score`
(see below): validation value loss penalized by policy top-3 accuracy,
weighted by `TrainingConfig.checkpoint_policy_weight`. Value loss still
dominates by default (the value model is the Phase-1 deliverable — see the
imitation-learning plan) but a config with `checkpoint_policy_weight=0.0`
recovers the old value-loss-only behavior exactly. `run_bc_tuning.py`'s
Optuna objective uses this same function so a sweep's "best trial" and that
trial's own saved "best checkpoint" agree on what "best" means.
"""
import dataclasses
import json
import logging
import random
from pathlib import Path
from typing import Callable, Dict, List, Optional

import numpy as np
import torch
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from stsrl.imitation.behavioral_cloning import BehavioralCloningTrainer, GameLogDataset
from stsrl.models.battle_policy_value_network import BattlePolicyValueNetwork
from stsrl.models.game_embeddings import AttentionBattleEncoder, BattleEmbeddingModule

logger = logging.getLogger(__name__)

ENCODER_ARMS = {
    "simple": lambda: BattleEmbeddingModule(),
    "attention": lambda: AttentionBattleEncoder(),
}


def register_encoder_arm(name: str, factory):
    """Register an additional encoder factory (used by the Workstream-D
    attention-encoder A/B experiment to add an 'attention' arm without this
    module depending on it)."""
    ENCODER_ARMS[name] = factory


@dataclasses.dataclass
class TrainingConfig:
    encoder_arm: str = "simple"
    hidden_size: int = 256
    num_trunk_layers: int = 2
    dropout: float = 0.1
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    policy_loss_weight: float = 1.0
    value_loss_weight: float = 1.0
    batch_size: int = 64
    max_epochs: int = 100
    patience: int = 15
    lr_scheduler_patience: int = 5
    lr_scheduler_factor: float = 0.5
    seed: int = 0
    # Weight on val top3_accuracy subtracted from val value_loss when scoring
    # checkpoints for early-stopping/"best" selection (see `checkpoint_score`).
    # 0.0 recovers pure value-loss selection.
    checkpoint_policy_weight: float = 0.3

    def to_dict(self) -> Dict:
        return dataclasses.asdict(self)


def checkpoint_score(val_metrics: Dict, policy_weight: float) -> float:
    """Lower is better: value calibration penalized by policy quality.

    Used both for `run_training`'s own "best checkpoint"/early-stopping
    selection and as the Optuna objective in `run_bc_tuning.py`, so a sweep's
    notion of "best trial" and that trial's saved checkpoint agree.
    """
    return val_metrics["value_loss"] - policy_weight * val_metrics["top3_accuracy"]


def build_network(config: TrainingConfig, num_actions: int, device: str) -> BattlePolicyValueNetwork:
    encoder = ENCODER_ARMS[config.encoder_arm]()
    return BattlePolicyValueNetwork(
        num_actions=num_actions,
        encoder=encoder,
        hidden_size=config.hidden_size,
        num_trunk_layers=config.num_trunk_layers,
        dropout=config.dropout,
        device=device,
    )


def _set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _log_epoch(tb_writer: SummaryWriter, split: str, epoch: int, metrics: Dict):
    for key in ("policy_loss", "value_loss", "total_loss", "top1_accuracy",
                "top3_accuracy", "majority_baseline", "value_mse", "value_correlation"):
        if key in metrics:
            tb_writer.add_scalar(f"{split}/{key}", metrics[key], epoch)
    for action_type, acc in metrics.get("per_action_type_accuracy", {}).items():
        tb_writer.add_scalar(f"{split}/accuracy_by_action_type/{action_type}", acc, epoch)


def save_checkpoint(path: Path, net: BattlePolicyValueNetwork, trainer: BehavioralCloningTrainer,
                    scheduler, epoch: int, best_val_value_loss: float, best_checkpoint_score: float,
                    patience_counter: int, config: TrainingConfig, num_actions: int):
    torch.save({
        "epoch": epoch,
        "model_state_dict": net.state_dict(),
        "optimizer_state_dict": trainer.optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "best_val_value_loss": best_val_value_loss,
        "best_checkpoint_score": best_checkpoint_score,
        "patience_counter": patience_counter,
        "config": config.to_dict(),
        "num_actions": num_actions,
        "rng_state": {
            "python": random.getstate(),
            "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(),
        },
    }, path)


def load_checkpoint(path: Path, device: str):
    return torch.load(path, map_location=device, weights_only=False)


def restore_rng_state(ckpt: Dict):
    rng = ckpt["rng_state"]
    random.setstate(rng["python"])
    np.random.set_state(rng["numpy"])
    # torch's CPU RNG state must be a CPU ByteTensor; map_location may have
    # moved it to the training device (e.g. cuda) when the checkpoint was loaded.
    torch.set_rng_state(rng["torch"].cpu())


def run_training(
    config: TrainingConfig,
    train_pairs: List,
    val_pairs: List,
    num_actions: int,
    experiment_path: Path,
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
    resume_from: Optional[Path] = None,
    run_name: Optional[str] = None,
    epoch_callback: Optional[Callable[[int, Dict], None]] = None,
) -> Dict:
    """Train (or resume) a `BattlePolicyValueNetwork` via behavioral cloning.

    Args:
        epoch_callback: optional ``(epoch, val_metrics) -> None`` invoked after
            each epoch with validation metrics available. Intended for Optuna
            (``trial.report`` + ``trial.should_prune()``); let exceptions
            (e.g. ``optuna.TrialPruned``) propagate to abort training.

    Returns a summary dict with final/best metrics and the checkpoint paths.
    """
    _set_seed(config.seed)
    experiment_path = Path(experiment_path)
    experiment_path.mkdir(parents=True, exist_ok=True)
    run_name = run_name or config.encoder_arm
    tb_writer = SummaryWriter(log_dir=str(experiment_path / "tensorboard" / run_name))

    net = build_network(config, num_actions=num_actions, device=device)
    trainer = BehavioralCloningTrainer(
        net,
        learning_rate=config.learning_rate,
        device=device,
        policy_loss_weight=config.policy_loss_weight,
        value_loss_weight=config.value_loss_weight,
        weight_decay=config.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        trainer.optimizer, mode="min",
        patience=config.lr_scheduler_patience, factor=config.lr_scheduler_factor,
    )

    start_epoch = 0
    best_val_value_loss = float("inf")
    best_checkpoint_score = float("inf")
    patience_counter = 0

    if resume_from is not None and Path(resume_from).exists():
        ckpt = load_checkpoint(resume_from, device)
        net.load_state_dict(ckpt["model_state_dict"])
        trainer.optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        start_epoch = ckpt["epoch"] + 1
        best_val_value_loss = ckpt["best_val_value_loss"]
        # Older checkpoints (pre-checkpoint_score) won't have this key; falling
        # back to the value-loss-only score keeps resume from spuriously
        # "improving" on epoch 1 and resetting patience.
        best_checkpoint_score = ckpt.get("best_checkpoint_score", best_val_value_loss)
        patience_counter = ckpt["patience_counter"]
        restore_rng_state(ckpt)
        logger.info(f"Resumed from {resume_from} at epoch {start_epoch}")

    train_loader = DataLoader(GameLogDataset(train_pairs), batch_size=config.batch_size, shuffle=True)
    val_loader = DataLoader(GameLogDataset(val_pairs), batch_size=config.batch_size, shuffle=False) if val_pairs else None

    last_epoch_path = experiment_path / f"checkpoint_last_{run_name}.pt"
    best_path = experiment_path / f"checkpoint_best_{run_name}.pt"

    final_train_metrics, final_val_metrics = {}, {}
    for epoch in range(start_epoch, config.max_epochs):
        train_metrics = trainer.train_epoch(train_loader)
        _log_epoch(tb_writer, "train", epoch, train_metrics)
        final_train_metrics = train_metrics

        if val_loader is not None:
            val_metrics = trainer.evaluate(val_loader)
            _log_epoch(tb_writer, "val", epoch, val_metrics)
            final_val_metrics = val_metrics
            scheduler.step(val_metrics["value_loss"])
            tb_writer.add_scalar("train/lr", trainer.optimizer.param_groups[0]["lr"], epoch)

            score = checkpoint_score(val_metrics, config.checkpoint_policy_weight)
            improved = score < best_checkpoint_score
            if improved:
                best_checkpoint_score = score
                best_val_value_loss = val_metrics["value_loss"]
                patience_counter = 0
                save_checkpoint(best_path, net, trainer, scheduler, epoch,
                               best_val_value_loss, best_checkpoint_score, patience_counter, config, num_actions)
            else:
                patience_counter += 1

            logger.info(
                f"[{run_name}] epoch {epoch}: train value_loss={train_metrics['value_loss']:.4f} "
                f"top1={train_metrics['top1_accuracy']:.3f} | "
                f"val value_loss={val_metrics['value_loss']:.4f} value_corr={val_metrics['value_correlation']:.3f} "
                f"top1={val_metrics['top1_accuracy']:.3f} (score={score:.4f}, best={best_checkpoint_score:.4f}, "
                f"patience={patience_counter})"
            )

            if epoch_callback is not None:
                epoch_callback(epoch, val_metrics)  # may raise (e.g. optuna.TrialPruned) to abort

            save_checkpoint(last_epoch_path, net, trainer, scheduler, epoch,
                           best_val_value_loss, best_checkpoint_score, patience_counter, config, num_actions)

            if patience_counter >= config.patience:
                logger.info(f"[{run_name}] Early stopping at epoch {epoch} (tracking checkpoint_score)")
                break
        else:
            save_checkpoint(last_epoch_path, net, trainer, scheduler, epoch,
                           best_val_value_loss, best_checkpoint_score, patience_counter, config, num_actions)

    tb_writer.close()

    # Prefer the best-value checkpoint for downstream use (MCTS warm-start, eval).
    result_path = best_path if best_path.exists() else last_epoch_path
    summary = {
        "run_name": run_name,
        "config": config.to_dict(),
        "final_train_metrics": {k: v for k, v in final_train_metrics.items() if k != "per_action_type_accuracy"},
        "final_val_metrics": {k: v for k, v in final_val_metrics.items() if k != "per_action_type_accuracy"},
        "best_val_value_loss": best_val_value_loss,
        "best_checkpoint_score": best_checkpoint_score,
        "checkpoint_path": str(result_path),
    }
    with open(experiment_path / f"summary_{run_name}.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)

    return summary


def load_trained_network(checkpoint_path: Path, device: str = "cpu") -> BattlePolicyValueNetwork:
    """Rebuild a `BattlePolicyValueNetwork` from a saved checkpoint (config +
    weights), for use in evaluation or as an MCTS warm-start.

    Handles both checkpoint formats this project produces: BC checkpoints
    (`run_training`) store the net hyperparameters under ``"config"``; self-play
    checkpoints (`self_play_trainer`) store them under ``"net_config"``. Both
    are the same `TrainingConfig` fields — accepting either lets a self-play
    checkpoint (e.g. run1's) load through the same path as a BC one, which it
    could not before.
    """
    ckpt = load_checkpoint(checkpoint_path, device)
    config_dict = ckpt.get("config") or ckpt.get("net_config")
    if config_dict is None:
        raise KeyError(
            f"Checkpoint {checkpoint_path} has neither 'config' nor 'net_config'; "
            f"keys present: {sorted(ckpt.keys())}"
        )
    config = TrainingConfig(**config_dict)
    net = build_network(config, num_actions=ckpt["num_actions"], device=device)
    net.load_state_dict(ckpt["model_state_dict"])
    return net
