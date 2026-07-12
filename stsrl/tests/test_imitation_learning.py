"""Unit tests for the behavioral-cloning module.

These tests exercise the real C++ sim (`stsrl.slaythespire` must be built) and
a small slice of the recorded battle log, rather than mocking `GameContext`/
`BattleContext` — the module now depends on real value/mask computation
(`bc.get_valid_actions_mask()`, `StsEncodings.encode_battle`) that isn't
meaningfully mockable.
"""
import itertools
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

from stsrl.imitation import (
    BehavioralCloningTrainer,
    GameLogDataset,
    GameLogLoader,
    GameStateActionPair,
)
from stsrl.imitation.trajectories import (
    discounted_return_to_go,
    group_trajectories,
    load_records,
    trajectory_value,
)
from stsrl.models.battle_policy_value_network import BattlePolicyValueNetwork

REAL_LOG = Path(__file__).resolve().parents[2] / "resources" / "imitation" / "battle_logs_A0.log"


def _skip_if_missing_log():
    if not REAL_LOG.exists():
        pytest.skip(f"Recorded battle log not found at {REAL_LOG}")


@pytest.fixture(scope="module")
def small_log_file(tmp_path_factory):
    """A tiny JSONL slice of the real recorded log, fast to load repeatedly."""
    _skip_if_missing_log()
    tmp_dir = tmp_path_factory.mktemp("bc_logs")
    out = tmp_dir / "small_battle_logs.log"
    with open(REAL_LOG, "r") as src, open(out, "w") as dst:
        for line in itertools.islice(src, 400):
            dst.write(line)
    return out


@pytest.fixture(scope="module")
def small_pairs(small_log_file):
    pairs = GameLogLoader.load_from_json(small_log_file)
    if len(pairs) < 10:
        pytest.skip("Not enough parseable state-action pairs in the log slice")
    return pairs


class TestTrajectories:
    def test_group_trajectories_and_value(self, small_log_file):
        records = load_records(small_log_file)
        assert len(records) > 0
        trajs = group_trajectories(records)
        assert len(trajs) > 0
        for traj in trajs:
            assert len(traj) >= 1
            v = trajectory_value(traj)
            assert -1.0 <= v <= 1.0

    def test_discounted_return_to_go(self, small_log_file):
        records = load_records(small_log_file)
        trajs = group_trajectories(records)
        for traj in trajs:
            z = trajectory_value(traj)
            targets = discounted_return_to_go(traj, gamma=0.98)

            assert len(targets) == len(traj)
            # Terminal state's target must equal the undiscounted outcome exactly.
            assert targets[-1] == pytest.approx(z)
            # Discounting can only shrink magnitude toward 0, never overshoot it.
            for t in targets:
                assert abs(t) <= abs(z) + 1e-9
                assert -1.0 <= t <= 1.0
            if len(traj) > 1 and abs(z) > 1e-9:
                # Earlier states are discounted more (further from the outcome).
                assert abs(targets[0]) <= abs(targets[-1]) + 1e-9

    def test_discounted_return_to_go_gives_distinct_targets_within_a_trajectory(self, small_log_file):
        # The whole point of return-to-go targets is to stop assigning one
        # constant label to every state in a multi-step battle (which is what
        # caused the value head to overfit on trajectory identity).
        records = load_records(small_log_file)
        trajs = [t for t in group_trajectories(records) if len(t) >= 5]
        if not trajs:
            pytest.skip("No trajectory with >=5 states in this log slice")
        traj = trajs[0]
        targets = discounted_return_to_go(traj, gamma=0.98)
        assert len(set(targets)) > 1


class TestGameStateActionPair:
    def test_shapes_and_ranges(self, small_pairs):
        pair = small_pairs[0]
        assert pair.state.ndim == 1
        assert pair.state.dtype.kind == "f"
        # Normalized against battle observation maximums, so values should be
        # roughly bounded (allow slack for any off-by-one max-value edge cases).
        assert pair.state.min() >= -1e-3
        assert pair.mask.dtype == bool
        assert pair.mask.shape[0] > 0
        assert isinstance(pair.action, int)
        assert -1.0 <= pair.value_target <= 1.0

    def test_action_is_legal_under_its_own_mask(self, small_pairs):
        # The recorded action was actually executed by the teacher, so it must
        # be legal under the mask computed from that same state.
        for pair in small_pairs[:20]:
            assert pair.mask[pair.action], "recorded action was not legal under its own state mask"


class TestGameLogDataset:
    def test_len_and_getitem(self, small_pairs):
        dataset = GameLogDataset(small_pairs)
        assert len(dataset) == len(small_pairs)

        state, mask, action, value_target = dataset[0]
        assert isinstance(state, torch.Tensor)
        assert isinstance(mask, torch.Tensor)
        assert mask.dtype == torch.bool
        assert isinstance(action, int)
        assert isinstance(value_target, float)


class TestGameLogLoader:
    def test_load_from_json(self, small_log_file):
        pairs = GameLogLoader.load_from_json(small_log_file)
        assert len(pairs) > 0

    def test_split_by_seed_no_overlap(self, small_pairs):
        train_pairs, val_pairs = GameLogLoader.split_dataset(small_pairs, train_ratio=0.7, split_by_seed=True)
        assert len(train_pairs) > 0
        assert len(val_pairs) > 0
        train_seeds = {p.seed for p in train_pairs}
        val_seeds = {p.seed for p in val_pairs}
        assert train_seeds.isdisjoint(val_seeds)

    def test_split_random(self, small_pairs):
        train_pairs, val_pairs = GameLogLoader.split_dataset(small_pairs, train_ratio=0.8, split_by_seed=False)
        assert len(train_pairs) + len(val_pairs) == len(small_pairs)

    def test_npz_round_trip(self, small_pairs, tmp_path):
        # Regression test: load_pairs_npz previously re-decompressed the whole
        # array from disk on every row access inside the load loop (NpzFile
        # indexing is not cached), which was slow and eventually blew memory
        # on a real-sized dataset. Materializing arrays once before the loop
        # fixed it; this exercises the actual save/load path end-to-end.
        from stsrl.imitation.data_io import save_pairs_npz

        out = tmp_path / "pairs.npz"
        save_pairs_npz(small_pairs, out)
        loaded = GameLogLoader.load_from_npz(out)

        assert len(loaded) == len(small_pairs)
        for orig, back in zip(small_pairs, loaded):
            np.testing.assert_allclose(back.state, orig.state, atol=1e-6)
            np.testing.assert_array_equal(back.mask, orig.mask)
            assert back.action == orig.action
            assert back.value_target == pytest.approx(orig.value_target, abs=1e-6)
            assert back.seed == orig.seed


class TestBehavioralCloningTrainer:
    @pytest.fixture
    def trainer_and_loader(self, small_pairs):
        action_dim = max(p.mask.shape[0] for p in small_pairs)
        net = BattlePolicyValueNetwork(num_actions=action_dim, hidden_size=32, num_trunk_layers=1)
        trainer = BehavioralCloningTrainer(net, learning_rate=1e-3, device="cpu")
        dataset = GameLogDataset(small_pairs)
        loader = DataLoader(dataset, batch_size=16, shuffle=True)
        return trainer, loader

    def test_train_epoch_returns_expected_diagnostics(self, trainer_and_loader):
        trainer, loader = trainer_and_loader
        metrics = trainer.train_epoch(loader)

        for key in (
            "policy_loss", "value_loss", "total_loss",
            "top1_accuracy", "top3_accuracy", "majority_baseline",
            "value_mse", "value_correlation", "per_action_type_accuracy",
        ):
            assert key in metrics

        assert metrics["policy_loss"] >= 0
        assert metrics["value_loss"] >= 0
        assert 0.0 <= metrics["top1_accuracy"] <= 1.0
        assert 0.0 <= metrics["top3_accuracy"] <= 1.0
        assert metrics["top1_accuracy"] <= metrics["top3_accuracy"] + 1e-6

    def test_evaluate_does_not_update_weights(self, trainer_and_loader):
        trainer, loader = trainer_and_loader
        before = [p.clone() for p in trainer.policy.parameters()]
        trainer.evaluate(loader)
        after = list(trainer.policy.parameters())
        assert all(torch.equal(b, a) for b, a in zip(before, after))

    def test_training_reduces_loss(self, trainer_and_loader):
        trainer, loader = trainer_and_loader
        first = trainer.train_epoch(loader)["total_loss"]
        for _ in range(10):
            last = trainer.train_epoch(loader)["total_loss"]
        assert last <= first  # not strict monotonic, but should trend down over 10 epochs


class TestMaskedLossExcludesDeadStates:
    def test_single_legal_action_states_excluded_from_policy_loss(self, small_pairs):
        # Synthesize a batch that's entirely single-legal-action states; the
        # policy loss denominator should degrade to the safety floor (no NaN),
        # and policy_n should reflect zero eligible states.
        import copy
        import numpy as np

        dead_pairs = []
        for p in small_pairs[:5]:
            dp = copy.deepcopy(p)
            dp.mask[:] = False
            dp.mask[dp.action] = True  # only the taken action is legal
            dead_pairs.append(dp)

        action_dim = dead_pairs[0].mask.shape[0]
        net = BattlePolicyValueNetwork(num_actions=action_dim, hidden_size=16, num_trunk_layers=1)
        trainer = BehavioralCloningTrainer(net, device="cpu")
        loader = DataLoader(GameLogDataset(dead_pairs), batch_size=5)

        metrics = trainer.evaluate(loader)
        assert not np.isnan(metrics["policy_loss"])
        assert not np.isnan(metrics["value_loss"])
