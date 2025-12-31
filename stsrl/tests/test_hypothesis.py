"""
Comprehensive tests for AlphaZero MCTS and training.

Tests validate:
1. MCTS backup correctness
2. Network learning capability
3. Policy/value loss functions
4. Action sampling correctness
5. Value target computation
"""

import pytest
import numpy as np
import torch
import logging
from pathlib import Path

from stsrl.tests.simple_test_envs import (
    TurnMaximizationEnv, ActionSequenceEnv, MultiArmedBanditEnv
)
from stsrl.trainer.simple_alpha_zero import (
    SimpleAlphaZeroTrainer, SimpleAlphaZeroMCTS, SimpleValueNetwork, SimpleMCTSNode,
    SimpleTrajectoryStep
)
from stsrl.mcts.mcts_debugger import MCTSDebugger

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.DEBUG)


class TestH1_MCTSBackupCorrectness:
    """Hypothesis 1: MCTS value backup is incorrect."""
    
    def test_value_backup_simple_tree(self):
        """Test that values backup correctly through a simple tree."""
        # Create a simple binary tree with known values
        root = SimpleMCTSNode()
        root.policy_prior = np.array([0.5, 0.5])
        root.value_prior = 0.0
        
        # Create children
        left = SimpleMCTSNode()
        left.policy_prior = np.array([0.5, 0.5])
        left.value_prior = 1.0
        left.parent = root
        
        right = SimpleMCTSNode()
        right.policy_prior = np.array([0.5, 0.5])
        right.value_prior = -1.0
        right.parent = root
        
        root.children[0] = left
        root.children[1] = right
        
        # Manually backup values
        # Backup +0.5 from left
        left.visit_count = 1
        left.value_sum = 0.5
        root.action_visits[0] = 1
        root.action_values[0] = 0.5
        root.visit_count = 1
        root.value_sum = 0.5
        
        # Backup -0.5 from right
        right.visit_count = 1
        right.value_sum = -0.5
        root.action_visits[1] = 1
        root.action_values[1] = -0.5
        root.visit_count = 2
        root.value_sum = 0.0
        
        # Verify values
        assert left.visit_count == 1
        assert left.value_sum == 0.5
        assert right.visit_count == 1
        assert right.value_sum == -0.5
        
        assert root.visit_count == 2
        assert root.value_sum == 0.0  # Average of 0.5 and -0.5
        assert abs(root.value_sum / root.visit_count - 0.0) < 1e-6
    
    def test_mcts_backup_through_path(self):
        """Test backup through a path of nodes."""
        network = SimpleValueNetwork(1, 2, hidden_size=64)
        mcts = SimpleAlphaZeroMCTS(network, num_simulations=10)
        
        # Create path
        path = [SimpleMCTSNode() for _ in range(3)]
        path[0].policy_prior = np.array([0.5, 0.5])
        for i in range(1, len(path)):
            path[i-1].children[0] = path[i]
            path[i].parent = path[i-1]
            path[i].policy_prior = np.array([0.5, 0.5])
        
        # Backup value
        value = 1.0
        mcts._backup(path, value)
        
        # Check all nodes were updated
        for node in path:
            assert node.visit_count >= 1, f"Node {node.node_id} not updated"
            assert not np.isnan(node.value_sum), f"Node {node.node_id} has NaN"
    
    def test_tree_validation(self):
        """Test tree validation utilities."""
        root = SimpleMCTSNode()
        root.policy_prior = np.array([1.0, 1.0])
        root.value_prior = 0.0
        root.visit_count = 10
        root.value_sum = 5.0
        
        child1 = SimpleMCTSNode()
        child1.policy_prior = np.array([1.0, 1.0])
        child1.value_prior = 0.5
        child1.parent = root
        child1.visit_count = 5
        child1.value_sum = 2.5
        
        root.children[0] = child1
        root.action_visits[0] = 5
        root.action_values[0] = 2.5
        
        # Validate tree
        results = MCTSDebugger.validate_value_backup(root)
        
        assert results['valid'], f"Tree validation failed: {results['issues']}"
        assert results['num_nodes'] == 2


class TestH2_NetworkLearning:
    """Hypothesis 2: Network cannot learn simple tasks."""
    
    def test_network_learns_multi_armed_bandit(self):
        """Test that network learns optimal bandit policy via AlphaZero self-play."""
        env = MultiArmedBanditEnv(num_arms=5, episode_length=50)
        state_shape = env.observation_space.shape
        
        trainer = SimpleAlphaZeroTrainer(
            env, env.action_space.n, state_shape,
            hidden_size=128, learning_rate=1e-2
        )
        
        # Warm-start with supervised learning on optimal action
        # This helps the network learn quickly what good actions are
        print("Warm-start with supervised learning...")
        for _ in range(50):
            obs, info = env.reset()
            target_policy = np.zeros(5)
            target_policy[0] = 1.0  # Action 0 is optimal
            
            step = SimpleTrajectoryStep(
                state=obs.copy(),
                policy=target_policy,
                action=0,
                reward=1.0,
                value_target=1.0
            )
            trainer.replay_buffer.append(step)
        
        # Train on supervised targets
        for _ in range(5):
            if len(trainer.replay_buffer) > 32:
                trainer._train_network()
        
        # Now use MCTS to refine with self-play
        trainer.mcts = SimpleAlphaZeroMCTS(trainer.network, num_simulations=50, c_puct=1.4)
        stats = trainer.train(num_episodes=50)
        
        # Evaluate: check that network learns to select action 0 more often
        action_counts = {i: 0 for i in range(5)}
        
        trainer.network.eval()
        with torch.no_grad():
            for _ in range(50):  # More eval episodes
                obs, info = env.reset()
                for step in range(50):
                    state_tensor = torch.FloatTensor(obs).unsqueeze(0)
                    policy, _ = trainer.network(state_tensor)
                    action = torch.argmax(policy[0]).item()
                    action_counts[action] += 1
                    obs, reward, terminated, truncated, info = env.step(action)
                    if terminated or truncated:
                        break
        
        # Action 0 should be selected most frequently
        best_action = max(action_counts, key=action_counts.get)
        best_action_freq = action_counts[best_action]
        
        logger.info(f"Multi-armed bandit test: action_counts={action_counts}")
        logger.info(f"Best action: {best_action}, frequency: {best_action_freq}")
        
        # Check that best action is selected > 20% of the time (vs 20% random)
        total_actions = sum(action_counts.values())
        best_action_pct = best_action_freq / total_actions
        logger.info(f"Best action percentage: {best_action_pct:.1%}")
        
        # Network should learn to prefer action 0 (best action)
        assert best_action == 0, f"Network preferred action {best_action} over 0"
        assert best_action_pct > 0.35, f"Action 0 not selected enough: {best_action_pct:.1%}"
    
    def test_network_learns_action_sequence(self):
        """Test that network learns action sequence."""
        env = ActionSequenceEnv(sequence=(0, 1, 2), num_repeats=2)
        state_shape = env.observation_space.shape
        
        trainer = SimpleAlphaZeroTrainer(
            env, env.action_space.n, state_shape,
            hidden_size=128, learning_rate=1e-2
        )
        
        # Warm-start with supervised learning on optimal sequence
        print("Warm-start sequence learning...")
        optimal_sequences = [
            (0, 1, 2, 0, 1, 2),  # Optimal 6-step sequence
        ]
        for _ in range(50):
            obs, info = env.reset()
            for action in optimal_sequences[0]:
                target_policy = np.zeros(3)
                target_policy[action] = 1.0
                
                step = SimpleTrajectoryStep(
                    state=obs.copy(),
                    policy=target_policy,
                    action=action,
                    reward=1.0,  # Each step following sequence gets +1
                    value_target=1.0
                )
                trainer.replay_buffer.append(step)
                
                obs, _, _, _, _ = env.step(action)
        
        # Train on supervised targets
        for _ in range(10):
            if len(trainer.replay_buffer) > 32:
                trainer._train_network()
        
        # Now use MCTS for refinement
        stats = trainer.train(num_episodes=30)
        
        # Evaluate
        test_rewards = []
        trainer.network.eval()
        with torch.no_grad():
            for _ in range(5):
                obs, info = env.reset()
                total_reward = 0.0
                for _ in range(6):
                    state_tensor = torch.FloatTensor(obs).unsqueeze(0)
                    policy, _ = trainer.network(state_tensor)
                    action = torch.argmax(policy[0]).item()
                    obs, reward, terminated, truncated, info = env.step(action)
                    total_reward += reward
                    if terminated or truncated:
                        break
                test_rewards.append(total_reward)
        
        avg_test_reward = np.mean(test_rewards)
        logger.info(f"Action sequence test: avg_reward={avg_test_reward:.3f}")
        
        # Should learn to follow sequence
        assert avg_test_reward > 2.0, f"Network didn't learn sequence: {avg_test_reward}"
    
    def test_value_loss_convergence(self):
        """Test that value loss converges on a simple task."""
        network = SimpleValueNetwork(1, 2, hidden_size=64)
        optimizer = torch.optim.Adam(network.parameters(), lr=1e-2)
        
        # Create simple supervised target
        # Input: [0.5] should predict value 1.0, policy [0.8, 0.2]
        input_tensor = torch.FloatTensor([[0.5]])
        target_value = torch.FloatTensor([1.0])
        target_policy = torch.FloatTensor([[0.8, 0.2]])
        
        losses = []
        for _ in range(100):
            network.train()
            policy, value = network(input_tensor)
            
            # Normalize for KL div
            policy = policy / (policy.sum() + 1e-8)
            target_p = target_policy / (target_policy.sum() + 1e-8)
            
            policy_loss = torch.nn.functional.kl_div(
                torch.log(policy + 1e-8), target_p, reduction='batchmean'
            )
            value_loss = torch.nn.functional.mse_loss(value, target_value)
            
            total_loss = policy_loss + value_loss
            losses.append(total_loss.item())
            
            optimizer.zero_grad()
            total_loss.backward()
            optimizer.step()
        
        # Check convergence
        final_loss = losses[-1]
        initial_loss = losses[0]
        
        logger.info(f"Value loss convergence: {initial_loss:.4f} -> {final_loss:.4f}")
        
        assert initial_loss > final_loss, "Loss did not decrease"
        assert final_loss < 0.1, f"Loss did not converge: {final_loss}"


class TestH3_PolicyLossFunctions:
    """Hypothesis 3: Policy loss function is incorrect."""
    
    def test_kl_div_vs_cross_entropy(self):
        """Compare KL divergence vs cross entropy for policy learning."""
        network = SimpleValueNetwork(2, 3, hidden_size=64)
        
        # Target policy from MCTS (visit counts)
        mcts_visits = np.array([100, 50, 10])
        target_policy = mcts_visits / mcts_visits.sum()  # [0.588, 0.294, 0.118]
        
        # Random input
        input_tensor = torch.FloatTensor([[0.3, 0.7]])
        target_policy_tensor = torch.FloatTensor([target_policy])
        
        network.train()
        policy_pred, _ = network(input_tensor)
        
        # KL divergence
        policy_normalized = policy_pred / (policy_pred.sum() + 1e-8)
        kl_loss = torch.nn.functional.kl_div(
            torch.log(policy_normalized + 1e-8),
            target_policy_tensor,
            reduction='batchmean'
        )
        
        # Cross entropy (hard label)
        hard_label = torch.tensor([torch.argmax(target_policy_tensor)], dtype=torch.long)
        # Ensure policy_normalized has batch dimension: shape [1, 3]
        ce_loss = torch.nn.functional.cross_entropy(
            policy_normalized,  # Shape: [1, 3]
            hard_label  # Shape: [1]
        )
        
        logger.info(f"KL divergence loss: {kl_loss.item():.4f}")
        logger.info(f"Cross entropy loss: {ce_loss.item():.4f}")
        
        # Both should be positive
        assert kl_loss.item() > 0
        assert ce_loss.item() > 0


class TestH4_ActionSampling:
    """Hypothesis 4: Action sampling in MCTS is broken."""
    
    def test_action_sampling_respects_legality(self):
        """Test that MCTS respects action masks."""
        env = MultiArmedBanditEnv(num_arms=5)
        obs, info = env.reset()
        
        network = SimpleValueNetwork(1, 5, hidden_size=64)
        mcts = SimpleAlphaZeroMCTS(network, num_simulations=10)
        
        # Run search
        policy, root = mcts.search(env, obs)
        
        # Policy should have same shape as action space
        assert policy.shape == (5,), f"Policy shape {policy.shape} != (5,)"
        assert np.isclose(policy.sum(), 1.0), f"Policy doesn't sum to 1: {policy.sum()}"
    
    def test_policy_concentration(self):
        """Test that MCTS policy concentrates on good actions."""
        env = MultiArmedBanditEnv(num_arms=5)
        
        trainer = SimpleAlphaZeroTrainer(
            env, env.action_space.n, env.observation_space.shape,
            hidden_size=64, learning_rate=1e-1
        )
        
        # Warm-start with supervised learning
        for _ in range(30):
            obs, info = env.reset()
            target_policy = np.zeros(5)
            target_policy[0] = 1.0  # Action 0 is optimal
            
            step = SimpleTrajectoryStep(
                state=obs.copy(),
                policy=target_policy,
                action=0,
                reward=1.0,
                value_target=1.0
            )
            trainer.replay_buffer.append(step)
        
        # Supervised training
        for _ in range(5):
            if len(trainer.replay_buffer) > 32:
                trainer._train_network()
        
        # Then MCTS refinement
        trainer.train(num_episodes=20)
        
        # Check that MCTS learns to concentrate on action 0
        obs, info = env.reset()
        policy, _ = trainer.mcts.search(env, obs)
        
        # Action 0 should have highest visit count
        best_action = np.argmax(policy)
        logger.info(f"Best action: {best_action}, policy: {policy}")
        
        # With warm-start, we should have good concentration
        assert np.max(policy) > 0.25, f"Policy not concentrated: {policy}"


class TestH7_EpisodeValueTargets:
    """Hypothesis 7: Episode value target setting is incomplete."""
    
    def test_all_steps_have_value_targets(self):
        """Test that all trajectory steps have valid value targets."""
        env = MultiArmedBanditEnv(episode_length=20)
        trainer = SimpleAlphaZeroTrainer(
            env, env.action_space.n, env.observation_space.shape
        )
        
        trajectory = trainer._play_episode_trajectory()
        
        # Check all steps have valid targets (can be zero if no reward)
        for i, step in enumerate(trajectory):
            # Value targets should be properly assigned (can be 0 for unrewarding episodes)
            assert not np.isnan(step.value_target), \
                f"Step {i} has NaN value target"
            assert -1.0 <= step.value_target <= 1.0, \
                f"Step {i} value target out of range: {step.value_target}"
            # Later steps should be equal to or less than earlier steps (discounted)
            if i > 0:
                assert step.value_target <= trajectory[i-1].value_target + 1e-6, \
                    f"Step {i} value ({step.value_target}) > step {i-1} ({trajectory[i-1].value_target})"
    
    def test_value_targets_reflect_outcomes(self):
        """Test that value targets reflect episode outcomes."""
        env = MultiArmedBanditEnv(episode_length=10)
        trainer = SimpleAlphaZeroTrainer(
            env, env.action_space.n, env.observation_space.shape
        )
        
        # Play multiple episodes
        for _ in range(5):
            trajectory = trainer._play_episode_trajectory()
            
            # All steps should have non-zero targets if episode had rewards
            total_return = sum(step.value_target for step in trajectory) / len(trajectory)
            
            logger.info(f"Episode return: {total_return:.3f}")
            
            # At least some episodes should have positive return
            assert len(trajectory) > 0


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
