"""
Real Slay the Spire battle test environments.

These environments use the actual game simulator but with simplified
reward functions to test AlphaZero on real (but controlled) scenarios.
"""

import json
from pathlib import Path
from typing import Optional, Dict, Tuple
import numpy as np
import gymnasium as gym

from stsrl.environments.battle_env import StsBattleFromSavesEnvironment
from stsrl.game_encoding import StsEncodings
import stsrl.slaythespire as sts


class TurnRewardBattleEnv(StsBattleFromSavesEnvironment):
    """
    Battle environment that rewards turn progression.
    
    Reward: +1 when turn increases, 0 otherwise.
    
    **Optimal Behavior**: Keep playing (don't die) to maximize turns.
    **Expected Difficulty**: Medium - requires staying alive.
    """
    
    def __init__(self, battles):
        super().__init__(battles)
        self.prev_turn = 0
        self.episode_reward = 0.0
    
    def reset(self, seed: Optional[int] = None, options: Optional[dict] = None):
        obs, info = super().reset(seed=seed, options=options)
        self.prev_turn = self.bc.turn
        self.episode_reward = 0.0
        return obs, info
    
    def step(self, action):
        obs, _, terminated, truncated, info = super().step(action)
        
        # Reward: +1 when turn increases
        reward = 0.0
        if self.bc.turn > self.prev_turn:
            reward = 1.0
            self.prev_turn = self.bc.turn
        
        self.episode_reward += reward
        
        return obs, reward, terminated, truncated, info


class BlockRewardBattleEnv(StsBattleFromSavesEnvironment):
    """
    Battle environment that rewards effective blocking.
    
    Reward: (health_before - health_after) / max_health
    
    Rewards the agent for blocking damage and taking less damage.
    Penalizes taking unnecessary damage.
    
    **Optimal Behavior**: Block effectively to minimize damage taken.
    **Expected Difficulty**: Hard - requires learning block timing.
    """
    
    def __init__(self, battles):
        super().__init__(battles)
        self.prev_hp = 0
        self.episode_reward = 0.0
    
    def reset(self, seed: Optional[int] = None, options: Optional[dict] = None):
        obs, info = super().reset(seed=seed, options=options)
        self.prev_hp = self.bc.player.hp
        self.episode_reward = 0.0
        return obs, info
    
    def step(self, action):
        obs, _, terminated, truncated, info = super().step(action)
        
        # Reward: positive for blocking damage, negative for taking it
        max_hp = self.bc.player.max_hp
        damage_taken = max(0, self.prev_hp - self.bc.player.hp)
        
        # Normalize to [-1, 1]: 
        # - 0 damage taken: +1 (perfect block)
        # - max_hp damage: -1 (took everything)
        reward = 1.0 - 2.0 * (damage_taken / (max_hp + 1e-9))
        reward = max(-1.0, min(1.0, reward))
        
        self.episode_reward += reward
        self.prev_hp = self.bc.player.hp
        
        return obs, reward, terminated, truncated, info


class DamageRewardBattleEnv(StsBattleFromSavesEnvironment):
    """
    Battle environment that rewards dealing damage.
    
    Reward: (enemy_max_hp - enemy_current_hp) / enemy_max_hp / num_enemies
    
    Rewards agent for dealing damage to enemies.
    
    **Optimal Behavior**: Deal damage efficiently to defeat enemies.
    **Expected Difficulty**: Medium - straightforward objective.
    """
    
    def __init__(self, battles):
        super().__init__(battles)
        self.prev_enemy_hp = {}
        self.episode_reward = 0.0
    
    def reset(self, seed: Optional[int] = None, options: Optional[dict] = None):
        obs, info = super().reset(seed=seed, options=options)
        self.prev_enemy_hp = {i: m.hp for i, m in enumerate(self.bc.monsters)}
        self.episode_reward = 0.0
        return obs, info
    
    def step(self, action):
        obs, _, terminated, truncated, info = super().step(action)
        
        # Reward: damage dealt to enemies
        total_damage = 0.0
        num_enemies = max(1, len(self.bc.monsters))
        
        for i, monster in enumerate(self.bc.monsters):
            prev_hp = self.prev_enemy_hp.get(i, monster.hp)
            damage = max(0, prev_hp - monster.hp)
            total_damage += damage
            self.prev_enemy_hp[i] = monster.hp
        
        # Normalize reward
        max_hp_total = sum(m.max_hp for m in self.bc.monsters) + 1e-9
        reward = total_damage / max_hp_total if max_hp_total > 0 else 0.0
        
        self.episode_reward += reward
        
        return obs, reward, terminated, truncated, info


def load_test_battle() -> str:
    """Load the test battle scenario from resources."""
    battle_file = Path(__file__).parent / 'resources' / 'battle_logs_easy_one_battle.log'
    if not battle_file.exists():
        raise FileNotFoundError(f"Test battle file not found: {battle_file}")
    
    with open(battle_file, 'r') as f:
        return f.read()


def create_test_battle_env(env_type: str = 'turn') -> gym.Env:
    """
    Create a test battle environment.
    
    Args:
        env_type: Type of environment to create
            - 'turn': Reward for turn progression
            - 'block': Reward for effective blocking
            - 'damage': Reward for dealing damage
    
    Returns:
        Gymnasium environment wrapping real battle simulator
    """
    battle_json = load_test_battle()
    battles = [battle_json]  # Single battle scenario
    
    if env_type == 'turn':
        return TurnRewardBattleEnv(battles)
    elif env_type == 'block':
        return BlockRewardBattleEnv(battles)
    elif env_type == 'damage':
        return DamageRewardBattleEnv(battles)
    else:
        raise ValueError(f"Unknown environment type: {env_type}")
