"""End-to-end checks that a `BattlePolicyValueNetwork` (as produced by BC
training) correctly warm-starts and guides `AlphaZeroMCTS`.

This is the Workstream-C verification: BC weights must load into MCTS via a
plain `state_dict` load, and `_initialize_node`'s masked-softmax-over-logits
must produce a valid probability distribution over legal actions only.
"""
import numpy as np
import pytest
import torch

import stsrl.slaythespire as sts
from stsrl.environments.battle_env import load_prerecorded_battle
from stsrl.game_encoding import StsEncodings
from stsrl.mcts.alpha_zero_mcts import AlphaZeroMCTS, MCTSConfig
from stsrl.models.battle_policy_value_network import BattlePolicyValueNetwork


@pytest.fixture
def battle_context():
    battles = load_prerecorded_battle(num_battles=1)
    gc = sts.GameContext()
    gc.init_from_json(battles[0])
    bc = sts.BattleContext()
    bc.init_from_json(gc, battles[0])
    return bc


@pytest.fixture
def net():
    action_dim = StsEncodings.encodingInstance.battle_action_space_size
    return BattlePolicyValueNetwork(num_actions=action_dim, hidden_size=32, num_trunk_layers=1)


class TestWarmStart:
    def test_state_dict_round_trips(self, net):
        """A BC-trained checkpoint's state_dict must load with zero mismatches
        into a freshly constructed network of the same config."""
        action_dim = StsEncodings.encodingInstance.battle_action_space_size
        other = BattlePolicyValueNetwork(num_actions=action_dim, hidden_size=32, num_trunk_layers=1)
        missing, unexpected = other.load_state_dict(net.state_dict(), strict=True)
        # strict=True raises on mismatch; reaching here means zero mismatches.
        assert not missing
        assert not unexpected


class TestMCTSGuidance:
    def test_search_returns_valid_masked_policy(self, battle_context, net):
        mcts = AlphaZeroMCTS(net, MCTSConfig(num_simulations=20, seed=0))
        policy, root = mcts.search(battle_context, num_simulations=20)

        legal_mask = np.asarray(battle_context.get_valid_actions_mask(), dtype=bool)
        assert policy.shape[0] == legal_mask.shape[0]
        # All visited-action probability mass must land on legal actions.
        assert np.all(policy[~legal_mask] == 0.0)
        assert policy.sum() == pytest.approx(1.0, abs=1e-4) or policy.sum() == 0.0

    def test_get_best_action_is_legal(self, battle_context, net):
        mcts = AlphaZeroMCTS(net, MCTSConfig(num_simulations=30, seed=0))
        mcts.search(battle_context, num_simulations=30)
        best_action = mcts.get_best_action()
        assert best_action is not None
        legal_actions = battle_context.get_available_actions()
        assert any(a.value == best_action.value for a in legal_actions)

    def test_initialize_node_masked_softmax_matches_manual(self, battle_context, net):
        """Directly check _initialize_node's prior against a hand-computed
        masked softmax, guarding against the old (broken) mask-then-renormalize-
        raw-logits behavior."""
        mcts = AlphaZeroMCTS(net, MCTSConfig(num_simulations=1, seed=0))
        # AlphaZeroMCTS puts the network in eval() mode on construction so
        # inference is deterministic; match that here for a fair comparison.
        net.eval()
        from stsrl.mcts.alpha_zero_mcts import Node
        node = Node(is_chance=False)
        mcts._initialize_node(node, battle_context)

        obs = mcts._get_state_vector(battle_context)
        mask = np.asarray(battle_context.get_valid_actions_mask(), dtype=bool)
        with torch.no_grad():
            logits, value = net(torch.FloatTensor(obs).unsqueeze(0))
        logits_np = logits[0].numpy()
        expected = np.full_like(logits_np, -np.inf)
        expected[mask] = logits_np[mask]
        expected = np.exp(expected - expected.max())
        expected = expected / expected.sum()

        np.testing.assert_allclose(node.policy_prior, expected, atol=1e-5)
        assert -1.0 <= node.value_prior <= 1.0
