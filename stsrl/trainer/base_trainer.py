"""
Base trainer class for AlphaZero variants.

Provides common training loop logic that can be customized for different
reward functions and environments.
"""

import abc
from typing import Optional, Dict, List, Tuple, Any
import numpy as np


class BaseTrainer(abc.ABC):
    """Abstract base class for training AlphaZero agents."""
    
    def __init__(self, env, action_count: int, state_shape: Tuple, 
                 hidden_size: int = 128, learning_rate: float = 1e-4):
        """Initialize trainer.
        
        Args:
            env: Gymnasium environment
            action_count: Number of actions
            state_shape: Shape of observation space
            hidden_size: Hidden layer size for networks
            learning_rate: Learning rate for optimizer
        """
        self.env = env
        self.action_count = action_count
        self.state_shape = state_shape
        self.hidden_size = hidden_size
        self.learning_rate = learning_rate
        
        # Statistics tracking
        self.episode_rewards: List[float] = []
        self.episode_lengths: List[int] = []
        self.policy_losses: List[float] = []
        self.value_losses: List[float] = []
    
    @abc.abstractmethod
    def _play_episode(self, max_steps: int = 1000) -> Tuple[float, int]:
        """Play one episode of the game.
        
        Args:
            max_steps: Maximum steps per episode
            
        Returns:
            Tuple of (episode_reward, episode_length)
        """
        pass
    
    @abc.abstractmethod
    def _train_network(self):
        """Train the network on collected data."""
        pass
    
    def train(self, num_episodes: int, max_steps: int = 1000) -> Dict[str, List]:
        """Train the agent.
        
        Args:
            num_episodes: Number of episodes to play
            max_steps: Maximum steps per episode
            
        Returns:
            Dictionary with training statistics
        """
        for episode in range(num_episodes):
            # Play episode
            reward, length = self._play_episode(max_steps)
            self.episode_rewards.append(reward)
            self.episode_lengths.append(length)
            
            # Train network
            self._train_network()
            
            if (episode + 1) % 10 == 0:
                avg_reward = np.mean(self.episode_rewards[-10:])
                avg_length = np.mean(self.episode_lengths[-10:])
                print(f"Episode {episode+1}: avg_reward={avg_reward:.2f}, "
                      f"avg_length={avg_length:.1f}")
        
        return {
            'episode_rewards': self.episode_rewards,
            'episode_lengths': self.episode_lengths,
            'policy_losses': self.policy_losses,
            'value_losses': self.value_losses,
        }
    
    def get_stats(self) -> Dict[str, float]:
        """Get current training statistics.
        
        Returns:
            Dictionary with summary statistics
        """
        if not self.episode_rewards:
            return {}
        
        return {
            'avg_reward': np.mean(self.episode_rewards[-100:]),
            'max_reward': np.max(self.episode_rewards[-100:]),
            'min_reward': np.min(self.episode_rewards[-100:]),
            'avg_length': np.mean(self.episode_lengths[-100:]),
            'avg_policy_loss': np.mean(self.policy_losses[-100:]) if self.policy_losses else 0,
            'avg_value_loss': np.mean(self.value_losses[-100:]) if self.value_losses else 0,
        }
