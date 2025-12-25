"""
Evaluation utilities for AlphaZero agent.

Includes metrics, comparison against other agents, win rate calculation, etc.
"""

import logging
from typing import List, Dict, Optional
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

import stsrl.slaythespire as sts
from stsrl.environments.battle_env import StsBattleEnvironment, StsBattleFromSavesEnvironment
from stsrl.agents.alpha_zero_agent import AlphaZeroBattleAgent, AlphaZeroGreedyAgent
from stsrl.agents.battle_scrum_agent import BattleScrumAgent
from stsrl.models.alpha_zero_value_network import BattleValueNetwork

logger = logging.getLogger(__name__)


@dataclass
class BattleMetrics:
    """Metrics for a single battle."""
    won: bool
    player_final_hp: int
    player_max_hp: int
    enemy_final_hp: int
    turns: int
    cards_played: int


@dataclass
class EvaluationResults:
    """Results from agent evaluation."""
    win_rate: float
    num_battles: int
    avg_turns: float
    avg_damage_taken: float
    avg_damage_dealt: float
    
    def __str__(self):
        return (
            f"Evaluation Results:\n"
            f"  Win Rate: {self.win_rate:.2%} ({int(self.win_rate * self.num_battles)}/{self.num_battles})\n"
            f"  Avg Turns: {self.avg_turns:.1f}\n"
            f"  Avg Damage Taken: {self.avg_damage_taken:.1f}\n"
            f"  Avg Damage Dealt: {self.avg_damage_dealt:.1f}"
        )


class BattleEvaluator:
    """Evaluates agent performance on battles."""
    
    def __init__(self, env: Optional[StsBattleEnvironment] = None):
        """Initialize evaluator."""
        self.env = env or StsBattleEnvironment()
    
    def evaluate(self, agent, num_episodes: int = 100, greedy: bool = True) -> EvaluationResults:
        """
        Evaluate agent on multiple battles.
        
        Args:
            agent: Agent to evaluate
            num_episodes: Number of battles to play
            greedy: If True, use deterministic action selection
        
        Returns:
            EvaluationResults
        """
        battles = []
        
        logger.info(f"Evaluating agent on {num_episodes} battles...")
        
        for ep_idx in range(num_episodes):
            metrics = self._run_single_battle(agent, greedy)
            battles.append(metrics)
            
            if (ep_idx + 1) % max(1, num_episodes // 10) == 0:
                logger.debug(f"Completed {ep_idx + 1}/{num_episodes} battles")
        
        # Compute statistics
        win_count = sum(1 for b in battles if b.won)
        win_rate = win_count / num_episodes
        avg_turns = np.mean([b.turns for b in battles])
        avg_damage_taken = np.mean([b.player_max_hp - b.player_final_hp for b in battles])
        avg_damage_dealt = np.mean([b.enemy_final_hp for b in battles])
        
        results = EvaluationResults(
            win_rate=win_rate,
            num_battles=num_episodes,
            avg_turns=avg_turns,
            avg_damage_taken=avg_damage_taken,
            avg_damage_dealt=avg_damage_dealt
        )
        
        logger.info(f"Evaluation complete:\n{results}")
        return results
    
    def _run_single_battle(self, agent, greedy: bool) -> BattleMetrics:
        """Run a single battle."""
        obs, info = self.env.reset()
        
        initial_hp = self.env.bc.player.hp
        initial_enemy_hp = sum(m.max_hp for m in self.env.bc.monsters)
        turns = 0
        cards_played = 0
        
        while True:
            state = obs["observations"]
            action_mask = obs["action_mask"]
            
            bc = self.env.bc
            
            if greedy:
                action = agent.get_action(bc, greedy=True)
            else:
                action = agent.get_action(bc, greedy=False)
            
            obs, reward, terminated, truncated, info = self.env.step(action)
            turns += 1
            
            if terminated or truncated:
                break
        
        # Collect metrics
        won = self.env.bc.outcome == sts.BattleOutcome.PLAYER_VICTORY
        final_hp = self.env.bc.player.hp
        final_enemy_hp = sum(m.hp for m in self.env.bc.monsters)
        
        return BattleMetrics(
            won=won,
            player_final_hp=final_hp,
            player_max_hp=initial_hp,
            enemy_final_hp=final_enemy_hp,
            turns=turns,
            cards_played=cards_played
        )


class AgentComparison:
    """Compare performance of different agents."""
    
    def __init__(self, env: Optional[StsBattleEnvironment] = None):
        """Initialize."""
        self.env = env or StsBattleEnvironment()
        self.evaluator = BattleEvaluator(self.env)
    
    def compare_agents(self, agents: Dict[str, object], num_battles: int = 50) -> Dict[str, EvaluationResults]:
        """
        Compare multiple agents.
        
        Args:
            agents: Dictionary mapping agent names to agent instances
            num_battles: Battles per agent
        
        Returns:
            Dictionary mapping agent names to results
        """
        results = {}
        
        logger.info(f"Comparing {len(agents)} agents on {num_battles} battles each")
        
        for agent_name, agent in agents.items():
            logger.info(f"\nEvaluating {agent_name}...")
            result = self.evaluator.evaluate(agent, num_battles, greedy=True)
            results[agent_name] = result
        
        # Print comparison
        self._print_comparison(results)
        
        return results
    
    def _print_comparison(self, results: Dict[str, EvaluationResults]):
        """Print comparison results."""
        print("\n" + "=" * 60)
        print("AGENT COMPARISON")
        print("=" * 60)
        
        # Sort by win rate
        sorted_results = sorted(results.items(), key=lambda x: x[1].win_rate, reverse=True)
        
        for agent_name, result in sorted_results:
            print(f"\n{agent_name}:")
            print(f"  Win Rate:          {result.win_rate:.2%}")
            print(f"  Avg Turns:         {result.avg_turns:.1f}")
            print(f"  Avg Damage Taken:  {result.avg_damage_taken:.1f}")
            print(f"  Avg Damage Dealt:  {result.avg_damage_dealt:.1f}")


class MetricsLogger:
    """Log metrics during training."""
    
    def __init__(self, log_dir: Path = Path("./logs")):
        """Initialize."""
        self.log_dir = log_dir
        self.log_dir.mkdir(parents=True, exist_ok=True)
        
        self.metrics = {
            'iteration': [],
            'win_rate': [],
            'avg_turns': [],
            'policy_loss': [],
            'value_loss': [],
            'total_loss': [],
        }
    
    def log_iteration(self, iteration: int, metrics: Dict):
        """Log metrics for an iteration."""
        self.metrics['iteration'].append(iteration)
        self.metrics['win_rate'].append(metrics.get('win_rate', 0))
        self.metrics['avg_turns'].append(metrics.get('avg_turns', 0))
        self.metrics['policy_loss'].append(metrics.get('policy_loss', 0))
        self.metrics['value_loss'].append(metrics.get('value_loss', 0))
        self.metrics['total_loss'].append(metrics.get('total_loss', 0))
    
    def save(self):
        """Save metrics to file."""
        import json
        
        metrics_file = self.log_dir / "metrics.json"
        with open(metrics_file, 'w') as f:
            json.dump(self.metrics, f, indent=2)
        
        logger.info(f"Saved metrics to {metrics_file}")
    
    def plot(self, output_path: Optional[Path] = None):
        """Plot metrics."""
        try:
            import matplotlib.pyplot as plt
        except ImportError:
            logger.warning("matplotlib not available, skipping plots")
            return
        
        output_path = output_path or (self.log_dir / "metrics.png")
        
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        
        # Win rate
        axes[0, 0].plot(self.metrics['iteration'], self.metrics['win_rate'])
        axes[0, 0].set_title('Win Rate')
        axes[0, 0].set_xlabel('Iteration')
        axes[0, 0].set_ylabel('Win Rate')
        
        # Avg turns
        axes[0, 1].plot(self.metrics['iteration'], self.metrics['avg_turns'])
        axes[0, 1].set_title('Average Turns')
        axes[0, 1].set_xlabel('Iteration')
        axes[0, 1].set_ylabel('Turns')
        
        # Policy loss
        axes[0, 2].plot(self.metrics['iteration'], self.metrics['policy_loss'])
        axes[0, 2].set_title('Policy Loss')
        axes[0, 2].set_xlabel('Iteration')
        axes[0, 2].set_ylabel('Loss')
        
        # Value loss
        axes[1, 0].plot(self.metrics['iteration'], self.metrics['value_loss'])
        axes[1, 0].set_title('Value Loss')
        axes[1, 0].set_xlabel('Iteration')
        axes[1, 0].set_ylabel('Loss')
        
        # Total loss
        axes[1, 1].plot(self.metrics['iteration'], self.metrics['total_loss'])
        axes[1, 1].set_title('Total Loss')
        axes[1, 1].set_xlabel('Iteration')
        axes[1, 1].set_ylabel('Loss')
        
        # Empty subplot
        axes[1, 2].axis('off')
        
        plt.tight_layout()
        plt.savefig(output_path)
        logger.info(f"Saved plots to {output_path}")
