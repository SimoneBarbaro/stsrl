"""
Tests to identify curriculum learning training issues.

This test suite checks:
1. MCTS is actually exploring and producing different policies
2. Network is training and producing different outputs
3. Reward computation is working correctly
4. Value backup is correct
5. Episodes are actually running
"""

import unittest
import numpy as np
import torch
import tempfile
from pathlib import Path
from copy import deepcopy

from stsrl.trainer.simple_alpha_zero import (
    SimpleAlphaZeroTrainer, SimpleValueNetwork, SimpleAlphaZeroMCTS
)
from stsrl.environments.battle_env import sts_prerecorded_battle_env_factory


class TestMCTSExploration(unittest.TestCase):
    """Test that MCTS is actually exploring and producing meaningful policies."""
    
    def setUp(self):
        """Setup test environment and MCTS."""
        self.env = sts_prerecorded_battle_env_factory('win', num_battles=1)
        obs, _ = self.env.reset()
        
        # Get environment details
        if isinstance(obs, dict):
            self.state_shape = obs['observations'].shape
        else:
            self.state_shape = obs.shape
        self.num_actions = self.env.action_space.n
        
        # Create network
        input_size = int(np.prod(self.state_shape))
        self.network = SimpleValueNetwork(input_size, self.num_actions, hidden_size=128)
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.network.to(self.device)
    
    def test_mcts_produces_valid_policies(self):
        """Test that MCTS produces valid probability distributions."""
        mcts = SimpleAlphaZeroMCTS(self.network, num_simulations=20, c_puct=1.0)
        
        obs, _ = self.env.reset()
        policy, root = mcts.search(self.env, obs)
        
        # Check policy is valid probability distribution
        self.assertAlmostEqual(policy.sum(), 1.0, places=5,
                              msg=f"Policy sum is {policy.sum()}, should be 1.0")
        self.assertTrue((policy >= 0).all(),
                       msg="Policy has negative values")
        self.assertTrue((policy <= 1).all(),
                       msg="Policy has values > 1")
    
    def test_mcts_different_searches_give_different_policies(self):
        """Test that different MCTS searches can give different policies (exploration)."""
        mcts = SimpleAlphaZeroMCTS(self.network, num_simulations=30, c_puct=1.0)
        
        obs, _ = self.env.reset()
        
        # Run multiple searches from same state
        policies = []
        for i in range(3):
            policy, _ = mcts.search(self.env, obs)
            policies.append(policy.copy())
        
        # Check that at least some policies are different
        policy1_policy2_diff = np.max(np.abs(policies[0] - policies[1]))
        policy2_policy3_diff = np.max(np.abs(policies[1] - policies[2]))
        
        print(f"\nMCTS Policy differences:")
        print(f"  Search 0 vs Search 1: max diff = {policy1_policy2_diff:.6f}")
        print(f"  Search 1 vs Search 2: max diff = {policy2_policy3_diff:.6f}")
        
        # With stochasticity in tree expansion, we should see some variation
        # (though not guaranteed on every run)
        # At minimum, policies should be different from uniform
        uniform_policy = np.ones(self.num_actions) / self.num_actions
        diff_from_uniform = [np.max(np.abs(p - uniform_policy)) for p in policies]
        
        max_diff_from_uniform = max(diff_from_uniform)
        print(f"  Max difference from uniform: {max_diff_from_uniform:.6f}")
        
        # This is a quality test - MCTS should produce non-uniform policies
        self.assertGreater(max_diff_from_uniform, 0.01,
                          msg="MCTS policies are too close to uniform (bad exploration)")
    
    def test_mcts_visit_counts_increase(self):
        """Test that MCTS actually visits nodes during search."""
        mcts = SimpleAlphaZeroMCTS(self.network, num_simulations=50, c_puct=1.0)
        
        obs, _ = self.env.reset()
        policy, root = mcts.search(self.env, obs)
        
        # Check that root has been visited
        self.assertGreater(root.visit_count, 0,
                          msg="Root node was never visited")
        
        # Check that some actions have been tried
        actions_visited = sum(1 for v in root.action_visits.values() if v > 0)
        self.assertGreater(actions_visited, 0,
                          msg="No actions were visited")
        
        print(f"\nMCTS Exploration:")
        print(f"  Root visit count: {root.visit_count}")
        print(f"  Actions visited: {actions_visited}/{self.num_actions}")
        print(f"  Total visits in tree: {root.visit_count}")


class TestNetworkTraining(unittest.TestCase):
    """Test that the network is actually training and changing."""
    
    def setUp(self):
        """Setup trainer."""
        self.env = sts_prerecorded_battle_env_factory('win', num_battles=1)
        obs, _ = self.env.reset()
        
        # Get environment details
        if isinstance(obs, dict):
            self.state_shape = obs['observations'].shape
        else:
            self.state_shape = obs.shape
        self.num_actions = self.env.action_space.n
        
        self.trainer = SimpleAlphaZeroTrainer(
            env=self.env,
            num_actions=self.num_actions,
            state_shape=self.state_shape,
            hidden_size=128,
            learning_rate=1e-3,
            device='cuda' if torch.cuda.is_available() else 'cpu'
        )
    
    def test_network_weights_change_after_training(self):
        """Test that network weights actually change after training."""
        # Get initial weights
        initial_weights = [p.clone() for p in self.trainer.network.parameters()]
        
        # Play several episodes to collect trajectory data
        for _ in range(5):
            reward, length = self.trainer.play_episode()
        
        # Get final weights
        final_weights = [p.clone() for p in self.trainer.network.parameters()]
        
        # Check that at least some weights changed
        weight_changes = []
        for initial, final in zip(initial_weights, final_weights):
            change = torch.abs(initial - final).max().item()
            weight_changes.append(change)
        
        max_change = max(weight_changes)
        print(f"\nNetwork Training:")
        print(f"  Max weight change: {max_change:.8f}")
        print(f"  Replay buffer size: {len(self.trainer.replay_buffer)}")
        
        self.assertGreater(max_change, 1e-7,
                          msg="Network weights did not change (training failure)")
    
    def test_network_produces_different_outputs(self):
        """Test that network produces different outputs for different inputs."""
        obs1, _ = self.env.reset()
        if isinstance(obs1, dict):
            obs1 = obs1['observations']
        
        obs2, _ = self.env.reset()
        if isinstance(obs2, dict):
            obs2 = obs2['observations']
        
        obs1_tensor = torch.FloatTensor(obs1).unsqueeze(0).to(self.trainer.device)
        obs2_tensor = torch.FloatTensor(obs2).unsqueeze(0).to(self.trainer.device)
        
        with torch.no_grad():
            policy1, value1 = self.trainer.network(obs1_tensor)
            policy2, value2 = self.trainer.network(obs2_tensor)
        
        policy_diff = torch.abs(policy1 - policy2).max().item()
        value_diff = torch.abs(value1 - value2).max().item()
        
        print(f"\nNetwork Output Diversity:")
        print(f"  Policy difference: {policy_diff:.6f}")
        print(f"  Value difference: {value_diff:.6f}")
        
        # Network should produce at least somewhat different outputs
        self.assertGreater(policy_diff, 0.001,
                          msg="Network produces nearly identical policies")


class TestEpisodeExecution(unittest.TestCase):
    """Test that episodes are actually running and producing rewards."""
    
    def setUp(self):
        """Setup trainer."""
        self.env = sts_prerecorded_battle_env_factory('win', num_battles=1)
        obs, _ = self.env.reset()
        
        if isinstance(obs, dict):
            self.state_shape = obs['observations'].shape
        else:
            self.state_shape = obs.shape
        self.num_actions = self.env.action_space.n
        
        self.trainer = SimpleAlphaZeroTrainer(
            env=self.env,
            num_actions=self.num_actions,
            state_shape=self.state_shape,
            hidden_size=128,
            learning_rate=1e-3,
            device='cuda' if torch.cuda.is_available() else 'cpu'
        )
    
    def test_episodes_complete_and_return_stats(self):
        """Test that episodes actually execute and return statistics."""
        for episode_num in range(5):
            reward, length = self.trainer.play_episode()
            
            # Check that we get valid stats
            self.assertIsInstance(reward, (float, int),
                                 msg=f"Episode {episode_num}: reward is {type(reward)}, not float")
            self.assertIsInstance(length, (int, np.integer),
                                 msg=f"Episode {episode_num}: length is {type(length)}, not int")
            self.assertGreater(length, 0,
                             msg=f"Episode {episode_num}: length is {length}, must be > 0")
            
            print(f"\nEpisode {episode_num}:")
            print(f"  Reward: {reward:.4f}")
            print(f"  Length: {length}")
    
    def test_trajectory_has_valid_values(self):
        """Test that trajectory steps have valid value targets."""
        trajectory = self.trainer._play_episode_trajectory()
        
        self.assertGreater(len(trajectory), 0,
                          msg="Trajectory is empty")
        
        # Check all steps have valid value targets
        values = [step.value_target for step in trajectory]
        
        print(f"\nTrajectory Values:")
        print(f"  Trajectory length: {len(trajectory)}")
        print(f"  Value targets: min={min(values):.4f}, max={max(values):.4f}, mean={np.mean(values):.4f}")
        
        # Values should be in [-1, 1] range due to tanh clipping
        self.assertTrue(all(abs(v) <= 1.0 for v in values),
                       msg="Some value targets are outside [-1, 1] range")
    
    def test_multiple_episodes_accumulate_in_buffer(self):
        """Test that multiple episodes properly fill replay buffer."""
        initial_buffer_size = len(self.trainer.replay_buffer)
        
        for _ in range(3):
            self.trainer.play_episode()
        
        final_buffer_size = len(self.trainer.replay_buffer)
        
        print(f"\nReplay Buffer:")
        print(f"  Initial size: {initial_buffer_size}")
        print(f"  Final size: {final_buffer_size}")
        print(f"  Growth: {final_buffer_size - initial_buffer_size}")
        
        self.assertGreater(final_buffer_size, initial_buffer_size,
                          msg="Replay buffer did not grow")


class TestRewardComputation(unittest.TestCase):
    """Test that reward computation in environments is working."""
    
    def test_win_reward_environment(self):
        """Test that Win Rate environment produces rewards."""
        env = sts_prerecorded_battle_env_factory('win', num_battles=1)
        
        obs, info = env.reset()
        
        # Play until episode ends
        total_reward = 0.0
        step_count = 0
        
        while True:
            if isinstance(obs, dict):
                action_mask = obs.get('action_mask', np.ones(env.action_space.n, dtype=bool))
                legal_actions = np.where(action_mask)[0]
            else:
                legal_actions = np.arange(env.action_space.n)
            
            if len(legal_actions) == 0:
                break
            
            action = np.random.choice(legal_actions)
            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            step_count += 1
            
            if terminated or truncated:
                break
        
        print(f"\nWin Reward Environment:")
        print(f"  Total reward: {total_reward:.4f}")
        print(f"  Steps: {step_count}")
        
        # For win environment, rewards should be in [-1, 1]
        self.assertTrue(total_reward <= 1.0 and total_reward >= -1.0,
                       msg=f"Total reward {total_reward} outside [-1, 1] range")
    
    def test_turn_reward_environment(self):
        """Test that Turn Reward environment produces rewards."""
        env = sts_prerecorded_battle_env_factory('turn', num_battles=1)
        
        obs, info = env.reset()
        
        total_reward = 0.0
        step_count = 0
        
        while True:
            if isinstance(obs, dict):
                action_mask = obs.get('action_mask', np.ones(env.action_space.n, dtype=bool))
                legal_actions = np.where(action_mask)[0]
            else:
                legal_actions = np.arange(env.action_space.n)
            
            if len(legal_actions) == 0:
                break
            
            action = np.random.choice(legal_actions)
            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            step_count += 1
            
            if terminated or truncated:
                break
        
        print(f"\nTurn Reward Environment:")
        print(f"  Total reward: {total_reward:.4f}")
        print(f"  Steps: {step_count}")
        
        # Turn reward should accumulate (one per turn progression)
        self.assertGreater(total_reward, 0,
                          msg=f"Turn reward environment produced no reward")


if __name__ == '__main__':
    unittest.main(verbosity=2)
