"""Behavioral Cloning for Imitation Learning.

Supervised learning from recorded scrum-teacher battle logs, producing a
warm-start `BattlePolicyValueNetwork` for `AlphaZeroMCTS`. The **value model is
the primary deliverable** of this module, not policy accuracy for its own
sake — see `stsrl/imitation/trajectories.py` for how per-state value targets
are derived from each battle's outcome.
"""
import logging
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset

import stsrl.slaythespire as sts
from stsrl.game_encoding import StsEncodings
from stsrl.imitation.trajectories import (
    Record,
    discounted_return_to_go,
    group_trajectories,
    load_records,
)
from stsrl.models.battle_policy_value_network import (
    BattlePolicyValueNetwork,
    masked_log_softmax,
)

logger = logging.getLogger(__name__)


class GameStateActionPair:
    """Single (normalized state, legal-action mask, action, value target).

    Constructed directly from live `sts.GameContext`/`sts.BattleContext`
    objects — the JSON-log path (`from_record`) and the headless generator
    (`stsrl/scripts/generate_bc_data.py`, which drives `StsBattleEnvironment`
    + the scrum teacher purely in-process, no live game/JSON round-trip
    needed) both just need to obtain a `(gc, bc)` pair however is convenient
    for their source and hand it here.
    """

    def __init__(self, gc: sts.GameContext, bc: sts.BattleContext, action_idx: int,
                value_target: float, seed=None):
        raw_obs = np.asarray(StsEncodings.encode_battle(gc, bc), dtype=np.float32)
        max_vals = np.asarray(StsEncodings.nniInstance.getBattleObservationMaximums(), dtype=np.float32)
        # Normalized the same way as StsBattleEnvironment._get_obs / AlphaZeroMCTS
        # ._get_state_vector, so BC-trained weights match the input distribution
        # the network sees at inference/MCTS time.
        self.state = raw_obs / (max_vals + 1e-8)

        self.mask = np.asarray(bc.get_valid_actions_mask(), dtype=bool)
        self.action = action_idx
        self.value_target = value_target
        self.seed = seed

    @classmethod
    def from_record(cls, record: Record, value_target: float) -> "GameStateActionPair":
        """Build from a recorded-log `Record` (JSON state), reconstructing the
        C++ objects via `init_from_json`."""
        gc = sts.GameContext()
        gc.init_from_json(record.state_json)
        bc = sts.BattleContext()
        bc.init_from_json(gc, record.state_json)
        return cls(gc, bc, record.action_idx, value_target, seed=record.seed)

    @classmethod
    def from_arrays(cls, state: np.ndarray, mask: np.ndarray, action: int,
                    value_target: float, seed=None) -> "GameStateActionPair":
        """Build directly from pre-encoded arrays (the `.npz` cache path in
        `data_io.py`), skipping C++ object construction entirely."""
        self = cls.__new__(cls)
        self.state = np.asarray(state, dtype=np.float32)
        self.mask = np.asarray(mask, dtype=bool)
        self.action = int(action)
        self.value_target = float(value_target)
        self.seed = None if seed is None else int(seed)
        return self

    @property
    def num_legal_actions(self) -> int:
        return int(self.mask.sum())


def build_state_action_pairs(records: List[Record], value_discount_gamma: float = 0.98) -> List[GameStateActionPair]:
    """Group records into trajectories, assign per-state discounted
    return-to-go value targets (see `trajectories.discounted_return_to_go` for
    why a constant per-trajectory target overfits), and build one training
    pair per (state, action) with a valid action_idx."""
    trajectories = group_trajectories(records)
    pairs: List[GameStateActionPair] = []
    for traj in trajectories:
        targets = discounted_return_to_go(traj, gamma=value_discount_gamma)
        for rec, target in zip(traj, targets):
            if rec.action_idx is None:
                continue
            try:
                pairs.append(GameStateActionPair.from_record(rec, value_target=target))
            except Exception as e:  # noqa: BLE001 - a handful of malformed states shouldn't kill the load
                logger.debug("Skipping unparseable record: %s", e)
    logger.info("Built %d state-action pairs from %d trajectories", len(pairs), len(trajectories))
    return pairs


class GameLogDataset(Dataset):
    """PyTorch Dataset over `GameStateActionPair`s."""

    def __init__(self, pairs: List[GameStateActionPair]):
        self.pairs = pairs

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int):
        pair = self.pairs[idx]
        return (
            torch.from_numpy(pair.state),
            torch.from_numpy(pair.mask),
            pair.action,
            pair.value_target,
        )


ACTION_TYPE_NAMES = ["CARD", "POTION", "SINGLE_CARD_SELECT", "MULTI_CARD_SELECT", "END_TURN"]


def _action_type_name(action_idx: int) -> str:
    try:
        action = StsEncodings.decode_battle_action(action_idx)
        return str(action.action_type).split(".")[-1]
    except Exception:  # noqa: BLE001
        return "UNKNOWN"


class BehavioralCloningTrainer:
    """Trains a `BattlePolicyValueNetwork` with a masked policy loss and a
    real (not zero-target) value loss, and reports diagnostics that explain
    *why* the model is or isn't learning, not just whether."""

    def __init__(
        self,
        policy: BattlePolicyValueNetwork,
        learning_rate: float = 1e-3,
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
        policy_loss_weight: float = 1.0,
        value_loss_weight: float = 1.0,
        weight_decay: float = 0.0,
    ):
        self.policy = policy.to(device)
        self.device = device
        self.optimizer = optim.Adam(policy.parameters(), lr=learning_rate, weight_decay=weight_decay)
        self.value_criterion = nn.MSELoss()
        self.policy_loss_weight = policy_loss_weight
        self.value_loss_weight = value_loss_weight

    def _step(self, states, masks, actions, value_targets, train: bool):
        states = states.to(self.device, dtype=torch.float32)
        masks = masks.to(self.device)
        actions = actions.to(self.device)
        value_targets = value_targets.to(self.device, dtype=torch.float32)

        logits, values = self.policy(states)

        # Masked policy loss: single-legal-action states carry no policy
        # signal (there was no choice to imitate) so they are excluded from
        # the policy loss but still contribute to the value loss.
        log_probs = masked_log_softmax(logits, masks)
        nll = -log_probs.gather(1, actions.unsqueeze(1)).squeeze(1)
        num_legal = masks.sum(dim=1)
        policy_mask = (num_legal > 1).float()
        denom = policy_mask.sum().clamp(min=1.0)
        policy_loss = (nll * policy_mask).sum() / denom

        value_loss = self.value_criterion(values, value_targets)
        total = self.policy_loss_weight * policy_loss + self.value_loss_weight * value_loss

        if train:
            self.optimizer.zero_grad()
            total.backward()
            self.optimizer.step()

        with torch.no_grad():
            preds = log_probs.argmax(dim=1)
            top1_correct = ((preds == actions).float() * policy_mask).sum()
            top3 = log_probs.topk(k=min(3, log_probs.shape[1]), dim=1).indices
            top3_correct = ((top3 == actions.unsqueeze(1)).any(dim=1).float() * policy_mask).sum()

        return {
            "policy_loss": policy_loss.detach().item(),
            "value_loss": value_loss.detach().item(),
            "total_loss": total.detach().item(),
            "top1_correct": top1_correct.item(),
            "top3_correct": top3_correct.item(),
            "policy_n": denom.item(),
            "n": states.shape[0],
            "value_preds": values.detach().cpu().numpy(),
            "value_targets": value_targets.detach().cpu().numpy(),
            "pred_actions": preds.detach().cpu().numpy(),
            "true_actions": actions.detach().cpu().numpy(),
            "policy_mask": policy_mask.detach().cpu().numpy(),
        }

    def run_epoch(self, dataloader: DataLoader, train: bool) -> Dict[str, float]:
        self.policy.train(train)
        agg = {"policy_loss": 0.0, "value_loss": 0.0, "total_loss": 0.0,
               "top1_correct": 0.0, "top3_correct": 0.0, "policy_n": 0.0, "n": 0.0}
        all_value_preds, all_value_targets = [], []
        all_pred_actions, all_true_actions, all_policy_mask = [], [], []

        ctx = torch.enable_grad() if train else torch.no_grad()
        with ctx:
            for states, masks, actions, value_targets in dataloader:
                out = self._step(states, masks, actions, value_targets, train=train)
                for k in ("policy_loss", "value_loss", "total_loss"):
                    agg[k] += out[k] * out["n"]
                for k in ("top1_correct", "top3_correct", "policy_n", "n"):
                    agg[k] += out[k]
                all_value_preds.append(out["value_preds"])
                all_value_targets.append(out["value_targets"])
                all_pred_actions.append(out["pred_actions"])
                all_true_actions.append(out["true_actions"])
                all_policy_mask.append(out["policy_mask"])

        n = max(agg["n"], 1.0)
        policy_n = max(agg["policy_n"], 1.0)
        value_preds = np.concatenate(all_value_preds)
        value_targets = np.concatenate(all_value_targets)
        pred_actions = np.concatenate(all_pred_actions)
        true_actions = np.concatenate(all_true_actions)
        policy_mask = np.concatenate(all_policy_mask).astype(bool)

        # Manual Pearson correlation (not np.corrcoef/np.cov: those triggered a
        # native abort under this env's BLAS/threading stack on small batches).
        pred_std = value_preds.std()
        target_std = value_targets.std()
        if len(value_preds) > 1 and pred_std > 1e-8 and target_std > 1e-8:
            cov = ((value_preds - value_preds.mean()) * (value_targets - value_targets.mean())).mean()
            value_corr = float(cov / (pred_std * target_std))
        else:
            value_corr = 0.0

        # Per-action-type accuracy (policy-eligible states only).
        per_type_correct: Dict[str, int] = {}
        per_type_total: Dict[str, int] = {}
        for i in np.nonzero(policy_mask)[0]:
            t = _action_type_name(int(true_actions[i]))
            per_type_total[t] = per_type_total.get(t, 0) + 1
            if pred_actions[i] == true_actions[i]:
                per_type_correct[t] = per_type_correct.get(t, 0) + 1
        per_type_acc = {
            t: per_type_correct.get(t, 0) / per_type_total[t] for t in per_type_total
        }

        # Majority-class baseline over the same policy-eligible label distribution.
        eligible_true = true_actions[policy_mask]
        if len(eligible_true) > 0:
            values_, counts_ = np.unique(eligible_true, return_counts=True)
            majority_baseline = counts_.max() / len(eligible_true)
        else:
            majority_baseline = 0.0

        return {
            "policy_loss": agg["policy_loss"] / n,
            "value_loss": agg["value_loss"] / n,
            "total_loss": agg["total_loss"] / n,
            "top1_accuracy": agg["top1_correct"] / policy_n,
            "top3_accuracy": agg["top3_correct"] / policy_n,
            "majority_baseline": majority_baseline,
            "value_mse": float(np.mean((value_preds - value_targets) ** 2)),
            "value_correlation": value_corr,
            "per_action_type_accuracy": per_type_acc,
        }

    def train_epoch(self, dataloader: DataLoader) -> Dict[str, float]:
        return self.run_epoch(dataloader, train=True)

    def evaluate(self, dataloader: DataLoader) -> Dict[str, float]:
        return self.run_epoch(dataloader, train=False)


class GameLogLoader:
    """Load recorded battle logs (raw comm-mod JSONL format, the
    `{"state":..., "action_idx":...}` BC JSONL format, or a `.npz` produced by
    `stsrl/imitation/data_io.py` / `generate_bc_data.py`) into trajectory-aware
    state-action pairs with real value targets."""

    @staticmethod
    def load_from_json(log_file: Path, value_discount_gamma: float = 0.98) -> List[GameStateActionPair]:
        records = load_records(Path(log_file))
        return build_state_action_pairs(records, value_discount_gamma=value_discount_gamma)

    @staticmethod
    def load_from_npz(npz_file: Path) -> List[GameStateActionPair]:
        from stsrl.imitation.data_io import load_pairs_npz
        return load_pairs_npz(Path(npz_file))

    @staticmethod
    def load_from_path(path: Path, value_discount_gamma: float = 0.98) -> List[GameStateActionPair]:
        """Dispatch on file extension: `.npz` -> `load_from_npz`, else -> `load_from_json`."""
        path = Path(path)
        if path.suffix == ".npz":
            return GameLogLoader.load_from_npz(path)
        return GameLogLoader.load_from_json(path, value_discount_gamma=value_discount_gamma)

    @staticmethod
    def load_from_directory(log_dir: Path, value_discount_gamma: float = 0.98) -> List[GameStateActionPair]:
        pairs: List[GameStateActionPair] = []
        for json_file in Path(log_dir).glob("*.log"):
            pairs.extend(GameLogLoader.load_from_json(json_file, value_discount_gamma=value_discount_gamma))
        for json_file in Path(log_dir).glob("*.json"):
            pairs.extend(GameLogLoader.load_from_json(json_file, value_discount_gamma=value_discount_gamma))
        for npz_file in Path(log_dir).glob("*.npz"):
            pairs.extend(GameLogLoader.load_from_npz(npz_file))
        logger.info(f"Loaded {len(pairs)} state-action pairs from {log_dir}")
        return pairs

    @staticmethod
    def split_dataset(
        pairs: List[GameStateActionPair],
        train_ratio: float = 0.8,
        split_by_seed: bool = True,
    ) -> Tuple[List[GameStateActionPair], List[GameStateActionPair]]:
        """Split into train/val. Splitting by seed (default) ensures validation
        battles are entirely unseen during training."""
        if split_by_seed:
            seeds_to_pairs: Dict[object, List[GameStateActionPair]] = {}
            for pair in pairs:
                seed = pair.seed if pair.seed is not None else "unknown"
                seeds_to_pairs.setdefault(seed, []).append(pair)

            if len(seeds_to_pairs) <= 1:
                logger.warning(f"Only {len(seeds_to_pairs)} unique seed(s) found. Falling back to random split.")
                split_idx = max(1, int(len(pairs) * train_ratio))
                return pairs[:split_idx], pairs[split_idx:]

            sorted_seeds = sorted(seeds_to_pairs.keys())
            split_idx = max(1, int(len(sorted_seeds) * train_ratio))
            train_seeds = sorted_seeds[:split_idx]
            val_seeds = sorted_seeds[split_idx:]

            train_pairs = [p for s in train_seeds for p in seeds_to_pairs[s]]
            val_pairs = [p for s in val_seeds for p in seeds_to_pairs[s]]
            logger.info(f"Split by seed: {len(train_seeds)} train seeds, {len(val_seeds)} val seeds")
            return train_pairs, val_pairs
        else:
            split_idx = max(1, int(len(pairs) * train_ratio))
            return pairs[:split_idx], pairs[split_idx:]
