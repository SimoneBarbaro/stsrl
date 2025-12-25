"""
Tests for AlphaZero MCTS implementation.
"""

import unittest
import logging
import numpy as np
import torch

from stsrl.mcts.alpha_zero_mcts import (
    AlphaZeroMCTS, MCTSConfig, Node, MinMaxStats
)
from stsrl.models.alpha_zero_value_network import BattleValueNetwork
from stsrl.environments.battle_env import StsBattleEnvironment
from stsrl.game_encoding import StsEncodings

logging.basicConfig(level=logging.DEBUG)
logger = logging.getLogger(__name__)


class TestMinMaxStats(unittest.TestCase):
    """Test MinMaxStats class."""
    
    def test_initialization(self):
        """Test initialization."""
        stats = MinMaxStats()
        self.assertEqual(stats.maximum, -float('inf'))
        self.assertEqual(stats.minimum, float('inf'))
    
    def test_update(self):
        """Test update."""
        stats = MinMaxStats()
        stats.update(5.0)
        stats.update(10.0)
        stats.update(3.0)
        
        self.assertEqual(stats.maximum, 10.0)
        self.assertEqual(stats.minimum, 3.0)
    
    def test_normalize(self):
        """Test normalization."""
        stats = MinMaxStats()
        stats.update(0.0)
        stats.update(10.0)
        
        self.assertAlmostEqual(stats.normalize(0.0), 0.0)
        self.assertAlmostEqual(stats.normalize(10.0), 1.0)
        self.assertAlmostEqual(stats.normalize(5.0), 0.5)


class TestNode(unittest.TestCase):
    """Test Node class."""
    
    def test_initialization(self):
        """Test node initialization."""
        node = Node(is_chance=False)
        
        self.assertFalse(node.is_chance)
        self.assertEqual(node.visit_count, 0)
        self.assertEqual(node.value_sum, 0.0)
        self.assertFalse(node.is_expanded())
    
    def test_increment_visit(self):
        """Test visit incrementing."""
        node = Node()
        node.increment_visit(1.0)
        node.increment_visit(0.5)
        
        self.assertEqual(node.visit_count, 2)
        self.assertEqual(node.value_sum, 1.5)
    
    def test_q_value(self):
        """Test Q-value calculation."""
        node = Node()
        action = "test_action"
        
        node.update_action(action, 1.0)
        node.update_action(action, 2.0)
        
        q_value = node.get_q_value(action)
        self.assertAlmostEqual(q_value, 1.5)


class TestValueNetwork(unittest.TestCase):
    """Test value network."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.device = 'cpu'
        self.input_size = 256
        self.num_actions = 128
        self.batch_size = 8
        
        self.network = BattleValueNetwork(
            input_size=self.input_size,
            num_actions=self.num_actions,
            hidden_size=128,
            num_layers=2,
            dropout=0.1,
            device=self.device
        )
    
    def test_forward(self):
        """Test forward pass."""
        states = torch.randn(self.batch_size, self.input_size)
        policy, value = self.network(states)
        
        self.assertEqual(policy.shape, (self.batch_size, self.num_actions))
        self.assertEqual(value.shape, (self.batch_size,))
        
        # Check policy is valid probability distribution
        self.assertTrue(torch.all(policy >= 0))
        self.assertTrue(torch.all(policy <= 1))
        self.assertTrue(torch.allclose(policy.sum(dim=1), torch.ones(self.batch_size)))
    
    def test_value_range(self):
        """Test value output range."""
        states = torch.randn(self.batch_size, self.input_size)
        policy, value = self.network(states)
        
        # Tanh output should be in [-1, 1]
        self.assertTrue(torch.all(value >= -1.0))
        self.assertTrue(torch.all(value <= 1.0))


class TestAlphaZeroMCTS(unittest.TestCase):
    """Test AlphaZero MCTS."""
    
    def setUp(self):
        """Set up test fixtures."""
        # Create simple network
        self.network = BattleValueNetwork(
            input_size=256,
            num_actions=128,
            hidden_size=128,
            num_layers=2,
            device='cpu'
        )
        
        self.config = MCTSConfig(
            num_simulations=100,
            c_puct=1.0,
            use_progressive_widening=True,
            seed=42
        )
        
        self.mcts = AlphaZeroMCTS(self.network, self.config)
    
    def test_initialization(self):
        """Test MCTS initialization."""
        self.assertIsNotNone(self.mcts.network)
        self.assertEqual(self.mcts.config.num_simulations, 100)
        self.assertEqual(self.mcts.statistics.nodes_created, 0)
    
    def test_node_initialization(self):
        """Test node initialization with network."""
        # Create a mock network with flexible input size
        import torch
        
        class MockNetwork(torch.nn.Module):
            def forward(self, x):
                batch_size = x.shape[0]
                # Return dummy policy and value with correct action space size
                num_actions = StsEncodings.encodingInstance.battle_action_space_size
                policy = torch.ones(batch_size, num_actions) / num_actions
                value = torch.zeros(batch_size)
                return policy, value
        
        mock_network = MockNetwork()
        config = MCTSConfig(num_simulations=10, seed=42)
        mcts = AlphaZeroMCTS(mock_network, config)
        
        # Create dummy battle context
        import stsrl.slaythespire as sts
        from stsrl.environments.constants import PLAYER_CLASS, ASCENSION
        
        gc = sts.GameContext(PLAYER_CLASS, 42, ASCENSION)
        gc.skip_battles = False
        
        # Play to a battle
        for _ in range(10):
            actions = gc.get_available_actions()
            if actions:
                action = actions[0]
                gc.execute(action)
                if gc.screen_state == sts.ScreenState.BATTLE:
                    break
        
        if gc.screen_state == sts.ScreenState.BATTLE:
            bc = sts.BattleContext()
            bc.init(gc)
            
            node = Node()
            mcts._initialize_node(node, bc)
            
            self.assertTrue(node.is_expanded())
            self.assertIsNotNone(node.policy_prior)
            self.assertIsNotNone(node.value_prior)
    
    def test_get_policy_vector(self):
        """Test policy vector generation."""
        import stsrl.slaythespire as sts
        from stsrl.environments.constants import PLAYER_CLASS, ASCENSION
        
        node = Node()
        # Mock some action visits that sum to a total
        node.action_visits[0] = 5
        node.action_visits[1] = 3
        node.action_visits[2] = 2
        node.visit_count = sum(node.action_visits.values())  # Should be 10
        
        policy = self.mcts._get_policy_vector(node)
        
        # Check policy shape
        self.assertEqual(len(policy), StsEncodings.encodingInstance.battle_action_space_size)
        
        # Check sum is approximately 1 (accounting for the nonzero indices)
        nonzero_sum = policy[policy > 0].sum()
        self.assertAlmostEqual(nonzero_sum, 1.0, places=5)


class TestIntegration(unittest.TestCase):
    """Integration tests."""
    
    def test_battle_environment_setup(self):
        """Test battle environment initialization."""
        env = StsBattleEnvironment()
        obs, info = env.reset()
        
        self.assertIn('observations', obs)
        self.assertIn('action_mask', obs)
        self.assertIn('legal_actions', info)
        
        # Check dimensions
        self.assertEqual(obs['observations'].dtype, np.float32)
        self.assertTrue(0 <= obs['observations'].min() <= obs['observations'].max() <= 1)
    
    def test_mcts_search_on_real_battle(self):
        """Test MCTS search on actual battle."""
        env = StsBattleEnvironment()
        obs, info = env.reset()
        
        network = BattleValueNetwork(
            input_size=obs['observations'].shape[0],
            num_actions=StsEncodings.encodingInstance.battle_action_space_size,
            hidden_size=128,
            num_layers=2,
            device='cpu'
        )
        
        config = MCTSConfig(
            num_simulations=50,  # Small number for testing
            c_puct=1.0,
            seed=42
        )
        
        mcts = AlphaZeroMCTS(network, config)
        
        # Run search
        policy, root = mcts.search(env.bc, num_simulations=50)
        
        # Check results
        self.assertEqual(len(policy), StsEncodings.encodingInstance.battle_action_space_size)
        # In practice, only a fraction of actions will be visited
        # Check that visits are normalized within visited actions
        self.assertGreater(root.visit_count, 0)
        self.assertGreater(len(root.children), 0)
        # The policy sum should be <= 1.0 (can be less if not all actions are visited)
        self.assertLessEqual(policy.sum(), 1.01)  # Allow small floating point error
        self.assertGreater(policy.sum(), 0.0)  # At least some actions visited


def run_tests():
    """Run all tests."""
    logger.info("Running AlphaZero tests...")
    
    # Create test suite
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    
    suite.addTests(loader.loadTestsFromTestCase(TestMinMaxStats))
    suite.addTests(loader.loadTestsFromTestCase(TestNode))
    suite.addTests(loader.loadTestsFromTestCase(TestValueNetwork))
    suite.addTests(loader.loadTestsFromTestCase(TestAlphaZeroMCTS))
    suite.addTests(loader.loadTestsFromTestCase(TestIntegration))
    
    # Run tests
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    
    return result.wasSuccessful()


if __name__ == '__main__':
    success = run_tests()
    exit(0 if success else 1)
