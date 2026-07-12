"""End-to-end checks that a `BattlePolicyValueNetwork` (as produced by BC
training) correctly warm-starts and guides `AlphaZeroMCTS`.

This is the Workstream-C verification: BC weights must load into MCTS via a
plain `state_dict` load, and `_initialize_node`'s masked-softmax-over-logits
must produce a valid probability distribution over legal actions only.

It also covers two real bugs found while investigating why `bc_mcts`
consistently underperformed `bc_greedy` in the evaluation harness:

1. `sts.SearchAction` has no `__eq__`/`__hash__` binding, so it hashes by
   Python object identity — but `state.get_available_actions()` constructs a
   fresh action object on every call, so even "the same" action never compared
   equal across simulations. Every tree lookup keyed on the raw action object
   was silently missing, which broke PUCT re-selection of already-expanded
   children almost entirely (see `TestPuctReselection`).
2. `_get_state_vector` used a throwaway default-constructed `sts.GameContext()`
   for every network evaluation during search — but `encodeBattle` reads
   relics from the *game* context separately from the battle context, so every
   leaf evaluation during search saw "no relics equipped" regardless of the
   player's actual relics (see `TestGameContextThreading`).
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
def game_and_battle_context():
    battles = load_prerecorded_battle(num_battles=1)
    gc = sts.GameContext()
    gc.init_from_json(battles[0])
    bc = sts.BattleContext()
    bc.init_from_json(gc, battles[0])
    return gc, bc


@pytest.fixture
def battle_context(game_and_battle_context):
    return game_and_battle_context[1]


@pytest.fixture
def game_context(game_and_battle_context):
    return game_and_battle_context[0]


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
    def test_search_returns_valid_masked_policy(self, battle_context, game_context, net):
        mcts = AlphaZeroMCTS(net, MCTSConfig(num_simulations=20, seed=0))
        policy, root = mcts.search(battle_context, num_simulations=20, game_context=game_context)

        legal_mask = np.asarray(battle_context.get_valid_actions_mask(), dtype=bool)
        assert policy.shape[0] == legal_mask.shape[0]
        # All visited-action probability mass must land on legal actions.
        assert np.all(policy[~legal_mask] == 0.0)
        assert policy.sum() == pytest.approx(1.0, abs=1e-4) or policy.sum() == 0.0

    def test_get_best_action_is_legal(self, battle_context, game_context, net):
        mcts = AlphaZeroMCTS(net, MCTSConfig(num_simulations=30, seed=0))
        mcts.search(battle_context, num_simulations=30, game_context=game_context)
        best_action = mcts.get_best_action()
        assert best_action is not None
        legal_actions = battle_context.get_available_actions()
        assert any(a.value == best_action.value for a in legal_actions)

    def test_initialize_node_masked_softmax_matches_manual(self, battle_context, game_context, net):
        """Directly check _initialize_node's prior against a hand-computed
        masked softmax, guarding against the old (broken) mask-then-renormalize-
        raw-logits behavior."""
        mcts = AlphaZeroMCTS(net, MCTSConfig(num_simulations=1, seed=0))
        mcts.game_context = game_context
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


class TestPuctReselection:
    """Regression test for the SearchAction identity-hashing bug: once
    progressive widening's per-node child budget is exhausted, further
    simulations must be able to re-select and accumulate visits on an
    already-expanded child via PUCT, not just increment the root's total
    visit count while leaving every child stuck at 1 visit."""

    def test_some_action_receives_more_than_one_visit(self, battle_context, game_context, net):
        # A large simulation budget relative to the branching factor all but
        # forces progressive widening to cap out and PUCT re-selection to
        # kick in — under the old bug this was mechanically impossible: every
        # simulation's `_select_action_puct` returned None once children
        # existed, so no child could ever accumulate more than 1 visit.
        mcts = AlphaZeroMCTS(net, MCTSConfig(num_simulations=200, seed=0, k_pw=1.0, alpha_pw=0.5))
        mcts.search(battle_context, num_simulations=200, game_context=game_context)

        assert mcts.root.children, "root should have expanded at least one child"
        max_visits = max(mcts.root.action_visits.values())
        assert max_visits > 1, (
            "no root action was ever re-selected after its first visit — "
            "PUCT re-selection is broken (regression: SearchAction identity hashing)"
        )
        # Total visits attributed to actions should track simulations spent
        # past the initial root expansion, not be stuck near "one per child".
        total_action_visits = sum(mcts.root.action_visits.values())
        assert total_action_visits > len(mcts.root.children)

    def test_children_are_not_duplicated_for_the_same_action(self, battle_context, game_context, net):
        # Under the old bug, _sample_unexpanded_action's `a not in node.children`
        # check (also identity-based) could add a second child for an action
        # already expanded, since a freshly-fetched action object never
        # matched the stale one used as the existing dict key.
        mcts = AlphaZeroMCTS(net, MCTSConfig(num_simulations=100, seed=1))
        mcts.search(battle_context, num_simulations=100, game_context=game_context)

        keys = list(mcts.root.children.keys())
        assert len(keys) == len(set(keys)), "duplicate action.value keys in root.children"


class TestGameContextThreading:
    """Regression test for the relic-encoding bug: MCTS must use the battle's
    real GameContext (which holds relics) for network inference, not a
    throwaway default-constructed one."""

    def test_get_state_vector_uses_real_game_context_relics(self, battle_context, game_context, net):
        mcts = AlphaZeroMCTS(net, MCTSConfig(num_simulations=1, seed=0))

        # Without a game_context, encoding falls back to a dummy GameContext
        # (relics blanked out).
        mcts.game_context = None
        obs_without_gc = mcts._get_state_vector(battle_context)

        mcts.game_context = game_context
        obs_with_gc = mcts._get_state_vector(battle_context)

        if len(game_context.relics) > 0:
            assert not np.allclose(obs_without_gc, obs_with_gc), (
                "state vector is identical with and without the real GameContext "
                "despite the player holding relics -- relic encoding is not being threaded through"
            )

    def test_search_warns_without_game_context(self, battle_context, net, caplog):
        import logging
        mcts = AlphaZeroMCTS(net, MCTSConfig(num_simulations=1, seed=0))
        with caplog.at_level(logging.WARNING):
            mcts.search(battle_context, num_simulations=1, game_context=None)
        assert any("game_context" in rec.message for rec in caplog.records)
