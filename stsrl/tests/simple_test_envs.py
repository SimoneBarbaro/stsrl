"""
Simple test environments for debugging AlphaZero training.

These environments have simple, well-defined optimal policies:
1. TurnMaximizationEnv: Reward for advancing turns, simple deterministic
2. ActionSequenceEnv: Reward for executing specific action sequences
3. MultiArmedBanditEnv: Simple multi-armed bandit for basic MCTS testing
"""

import gymnasium
import numpy as np
from typing import Optional, Tuple, Dict, Any


class TurnMaximizationEnv(gymnasium.Env):
    """
    Simple environment: maximize number of turns without dying.
    
    State: [current_turn, max_turn, player_hp, enemy_hp]
    Actions: 
      - 0: attack (damages enemy by 1)
      - 1: defend (heals player by 1)
      - 2: do_nothing (safe, no effect)
    
    Optimal policy: attack as much as possible while keeping hp > 0
    """
    
    def __init__(self, max_turns: int = 20, episode_length: int = 100):
        """
        Initialize environment.
        
        Args:
            max_turns: Number of turns enemy takes to defeat player if attacking
            episode_length: Maximum steps per episode
        """
        super().__init__()
        self.max_turns = max_turns
        self.episode_length = episode_length
        
        # State space: [turn, player_hp, enemy_hp, max_turn (constant)]
        self.observation_space = gymnasium.spaces.Box(
            low=np.array([0.0, 0.0, 0.0, 0.0]),
            high=np.array([float(episode_length), 100.0, 100.0, float(episode_length)]),
            dtype=np.float32
        )
        
        # Actions: attack, defend, do_nothing
        self.action_space = gymnasium.spaces.Discrete(3)
        
        # Current state
        self.turn = 0
        self.player_hp = 100.0
        self.enemy_hp = 100.0
        self.initial_enemy_hp = 100.0
        
    def reset(self, seed: Optional[int] = None, options: Optional[dict] = None):
        """Reset environment."""
        super().reset(seed=seed)
        
        self.turn = 0
        self.player_hp = 100.0
        self.enemy_hp = 100.0
        self.initial_enemy_hp = 100.0
        
        obs = self._get_obs()
        info = self._get_info()
        
        return obs, info
    
    def _get_obs(self) -> np.ndarray:
        """Get observation."""
        return np.array([
            float(self.turn),
            float(self.player_hp),
            float(self.enemy_hp),
            float(self.max_turns)
        ], dtype=np.float32)
    
    def _get_info(self) -> Dict[str, Any]:
        """Get info dict with action mask."""
        # All actions are always valid
        return {
            "action_mask": np.ones(3, dtype=bool),
            "turn": self.turn,
            "player_hp": self.player_hp,
            "enemy_hp": self.enemy_hp
        }
    
    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, Dict]:
        """Execute action."""
        if action == 0:  # Attack
            self.enemy_hp -= 1.0
        elif action == 1:  # Defend
            self.player_hp = min(self.player_hp + 1.0, 100.0)
        # action == 2: do nothing
        
        # Enemy attacks
        if self.enemy_hp > 0:
            # Enemy's turn probability increases as battle goes on
            # Early game: no attack, late game: guaranteed attack
            attack_prob = min(self.turn / self.max_turns, 1.0)
            if np.random.random() < attack_prob:
                self.player_hp -= 5.0
        
        self.turn += 1
        
        # Check terminal conditions
        terminated = False
        reward = 0.0
        
        if self.player_hp <= 0:
            # Lost
            reward = -10.0
            terminated = True
        elif self.enemy_hp <= 0:
            # Won! Reward for surviving long
            reward = 10.0 + self.turn / 10.0
            terminated = True
        elif self.turn >= self.episode_length:
            # Timeout - treat as loss
            reward = -5.0
            terminated = True
        else:
            # Per-step reward for surviving and progressing
            reward = 0.1  # Small reward for each turn survived
        
        obs = self._get_obs()
        info = self._get_info()
        
        return obs, reward, terminated, False, info


class ActionSequenceEnv(gymnasium.Env):
    """
    Simple environment: reward for executing a specific action sequence.
    
    State: [step_count, last_action]
    Action: 0-2 representing different actions
    
    Optimal policy: execute sequence [0, 1, 2, 0, 1, 2, ...]
    """
    
    def __init__(self, sequence: tuple = (0, 1, 2), num_repeats: int = 3):
        """
        Initialize environment.
        
        Args:
            sequence: Target action sequence to repeat
            num_repeats: How many times to repeat sequence
        """
        super().__init__()
        self.sequence = sequence
        self.num_repeats = num_repeats
        self.target_length = len(sequence) * num_repeats
        
        self.observation_space = gymnasium.spaces.Box(
            low=np.array([0.0, -1.0]),
            high=np.array([float(self.target_length), 3.0]),
            dtype=np.float32
        )
        
        self.action_space = gymnasium.spaces.Discrete(3)
        
        self.step_count = 0
        self.last_action = -1
    
    def reset(self, seed: Optional[int] = None, options: Optional[dict] = None):
        """Reset environment."""
        super().reset(seed=seed)
        self.step_count = 0
        self.last_action = -1
        return self._get_obs(), self._get_info()
    
    def _get_obs(self) -> np.ndarray:
        """Get observation."""
        return np.array([
            float(self.step_count),
            float(self.last_action)
        ], dtype=np.float32)
    
    def _get_info(self) -> Dict[str, Any]:
        """Get info dict."""
        return {
            "action_mask": np.ones(3, dtype=bool),
            "step": self.step_count,
            "expected_action": self.sequence[self.step_count % len(self.sequence)]
        }
    
    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, Dict]:
        """Execute action."""
        expected_action = self.sequence[self.step_count % len(self.sequence)]
        
        reward = 0.0
        if action == expected_action:
            reward = 1.0  # +1 for correct action
        else:
            reward = -0.1  # Small penalty for wrong action
        
        self.step_count += 1
        self.last_action = action
        
        terminated = self.step_count >= self.target_length
        
        return self._get_obs(), reward, terminated, False, self._get_info()


class MultiArmedBanditEnv(gymnasium.Env):
    """
    Simple multi-armed bandit problem.
    
    State: [step_count]
    Actions: 0-4 representing different arms
    Rewards: Arm 0 always gives 1.0, others give 0.0
    
    Optimal policy: always select action 0
    """
    
    def __init__(self, num_arms: int = 5, episode_length: int = 50):
        """Initialize environment."""
        super().__init__()
        self.num_arms = num_arms
        self.episode_length = episode_length
        
        self.observation_space = gymnasium.spaces.Box(
            low=np.array([0.0]),
            high=np.array([float(episode_length)]),
            dtype=np.float32
        )
        
        self.action_space = gymnasium.spaces.Discrete(num_arms)
        self.step_count = 0
    
    def reset(self, seed: Optional[int] = None, options: Optional[dict] = None):
        """Reset environment."""
        super().reset(seed=seed)
        self.step_count = 0
        return self._get_obs(), self._get_info()
    
    def _get_obs(self) -> np.ndarray:
        """Get observation."""
        return np.array([float(self.step_count)], dtype=np.float32)
    
    def _get_info(self) -> Dict[str, Any]:
        """Get info dict."""
        return {
            "action_mask": np.ones(self.num_arms, dtype=bool),
            "step": self.step_count
        }
    
    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, Dict]:
        """Execute action."""
        reward = 1.0 if action == 0 else 0.0
        
        self.step_count += 1
        terminated = self.step_count >= self.episode_length
        
        return self._get_obs(), reward, terminated, False, self._get_info()
