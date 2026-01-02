"""
Test that curriculum learning only selects valid actions.
"""

import os
import logging
import numpy as np
import pytest

from environments.battle_env import sts_prerecorded_battle_env_factory
from stsrl.trainer.simple_alpha_zero import SimpleAlphaZeroTrainer

logger = logging.getLogger(__name__)

class TestActionValidation:
    """Test that actions are always valid."""
    
    def test_environment_reset_action_mask(self):
        """Test that environment reset provides valid action mask."""
        env = sts_prerecorded_battle_env_factory('turn')
        obs, info = env.reset()
        
        assert 'action_mask' in obs
        assert obs['action_mask'].dtype == bool
        assert len(obs['action_mask']) > 0
        assert obs['action_mask'].sum() > 0  # At least one valid action
    
    def test_environment_actions_are_valid(self):
        """Test that taking random valid actions works."""
        env = sts_prerecorded_battle_env_factory('turn')
        obs, info = env.reset()
        
        # Take 5 random valid actions
        for _ in range(5):
            action_mask = obs['action_mask']
            valid_actions = np.where(action_mask)[0]
            assert len(valid_actions) > 0, "No valid actions available"
            
            action = np.random.choice(valid_actions)
            obs, reward, terminated, truncated, info = env.step(action)
            
            if terminated or truncated:
                break
    
    def test_mcts_action_selection(self):
        """Test that MCTS selects valid actions from action mask."""
        env = sts_prerecorded_battle_env_factory('turn')
        obs, info = env.reset()
        
        state_shape = obs['observations'].shape
        num_actions = env.action_space.n
        
        # Create trainer
        trainer = SimpleAlphaZeroTrainer(
            env=env,
            num_actions=num_actions,
            state_shape=state_shape,
            hidden_size=64,
            learning_rate=1e-3,
            device='cpu'
        )
        
        # Test that MCTS respects action mask
        action_mask = obs['action_mask']
        valid_actions = set(np.where(action_mask)[0])
        
        # Get policy from MCTS
        policy, value = trainer.mcts.search(env, obs if isinstance(obs, dict) else obs)
        
        # The policy should only assign probability to valid actions
        for action in range(len(policy)):
            if action not in valid_actions:
                # Invalid actions should have zero or near-zero probability
                assert policy[action] < 1e-6, f"Invalid action {action} has probability {policy[action]}"
    
    def test_episode_execution_with_valid_actions(self):
        """Test that a full episode can execute with valid actions."""
        env = sts_prerecorded_battle_env_factory('turn')
        obs, info = env.reset()
        
        state_shape = obs['observations'].shape
        num_actions = env.action_space.n
        
        # Create trainer
        trainer = SimpleAlphaZeroTrainer(
            env=env,
            num_actions=num_actions,
            state_shape=state_shape,
            hidden_size=64,
            learning_rate=1e-3,
            device='cpu'
        )
        
        # Play an episode - should not raise assertion error
        try:
            reward, length = trainer.play_episode()
            logger.info(f"Episode completed: reward={reward}, length={length}")
            assert reward is not None
            assert length >= 0
        except AssertionError as e:
            if "not a valid action" in str(e).lower():
                pytest.fail(f"Invalid action selected during episode: {e}")
            raise


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
