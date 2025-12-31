"""
Curriculum Learning Trainer for AlphaZero on Slay the Spire.

This module implements a 4-phase curriculum that progressively increases
the difficulty of the learning objective:
  Phase 1: Turn Reward (stay alive, progress turns)
  Phase 2: Block Reward (learn effective defense)
  Phase 3: Damage Reward (learn to deal damage)
  Phase 4: Full Battle (win complete battles)
"""

import logging
import json
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple
from datetime import datetime
import copy

from stsrl.trainer.simple_alpha_zero import SimpleAlphaZeroTrainer
from stsrl.environments.battle_test_envs import create_test_battle_env
from stsrl.environments.battle_env import StsBattleFromSavesEnvironment

logger = logging.getLogger(__name__)


class CurriculumPhase:
    """Configuration for a curriculum learning phase."""
    
    def __init__(self, 
                 phase_num: int,
                 name: str,
                 env_type: str,
                 num_episodes: int,
                 min_avg_reward: float,
                 min_episodes_before_eval: int = 20,
                 eval_frequency: int = 10,
                 max_episodes: int = None):
        """
        Args:
            phase_num: Phase number (1, 2, 3, or 4)
            name: Phase name (e.g., "Turn Reward")
            env_type: Environment type ('turn', 'block', 'damage', 'full')
            num_episodes: Target number of episodes for this phase
            min_avg_reward: Success threshold (average reward over last 10 episodes)
            min_episodes_before_eval: Minimum episodes before checking success criteria
            eval_frequency: How often to evaluate (every N episodes)
            max_episodes: Maximum episodes (to prevent infinite training)
        """
        self.phase_num = phase_num
        self.name = name
        self.env_type = env_type
        self.num_episodes = num_episodes
        self.min_avg_reward = min_avg_reward
        self.min_episodes_before_eval = min_episodes_before_eval
        self.eval_frequency = eval_frequency
        self.max_episodes = max_episodes or num_episodes * 2
    
    def __repr__(self):
        return f"Phase {self.phase_num}: {self.name}"


class CurriculumTrainer:
    """Main curriculum learning trainer."""
    
    def __init__(self, 
                 log_dir: str = 'curriculum_logs',
                 checkpoint_dir: str = 'curriculum_checkpoints'):
        """Initialize curriculum trainer."""
        self.log_dir = Path(log_dir)
        self.checkpoint_dir = Path(checkpoint_dir)
        
        # Create directories
        self.log_dir.mkdir(exist_ok=True)
        self.checkpoint_dir.mkdir(exist_ok=True)
        
        # Set up logging
        self.timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        self.log_file = self.log_dir / f'curriculum_{self.timestamp}.log'
        self._setup_logging()
        
        logger.info("=" * 80)
        logger.info("AlphaZero Curriculum Learning")
        logger.info("=" * 80)
        
        # Define curriculum phases
        self.phases = [
            CurriculumPhase(
                phase_num=1,
                name="Turn Reward",
                env_type='turn',
                num_episodes=100,
                min_avg_reward=0.5,  # Moderate turn progression
                min_episodes_before_eval=20,
                eval_frequency=10
            ),
            CurriculumPhase(
                phase_num=2,
                name="Block Reward",
                env_type='block',
                num_episodes=150,
                min_avg_reward=0.0,  # Block effectively (less damage = better)
                min_episodes_before_eval=30,
                eval_frequency=15
            ),
            CurriculumPhase(
                phase_num=3,
                name="Damage Reward",
                env_type='damage',
                num_episodes=200,
                min_avg_reward=0.1,  # Deal damage
                min_episodes_before_eval=40,
                eval_frequency=20
            ),
            CurriculumPhase(
                phase_num=4,
                name="Full Battle",
                env_type='full',
                num_episodes=300,
                min_avg_reward=0.0,  # Win some battles
                min_episodes_before_eval=50,
                eval_frequency=25
            ),
        ]
        
        self.current_phase_idx = 0
        self.overall_episode_count = 0
        self.trainer = None
        self.network_weights = None
    
    def _setup_logging(self):
        """Configure logging to file and console."""
        # Create file handler
        fh = logging.FileHandler(self.log_file)
        fh.setLevel(logging.DEBUG)
        
        # Create console handler
        ch = logging.StreamHandler()
        ch.setLevel(logging.INFO)
        
        # Create formatter
        formatter = logging.Formatter(
            '%(asctime)s [%(name)s:%(levelname)s] %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S'
        )
        fh.setFormatter(formatter)
        ch.setFormatter(formatter)
        
        # Add handlers to root logger
        root_logger = logging.getLogger()
        root_logger.setLevel(logging.DEBUG)
        root_logger.addHandler(fh)
        root_logger.addHandler(ch)
        
        logger.info(f"Logging to {self.log_file}")
    
    def _create_phase_env(self, phase: CurriculumPhase):
        """Create environment for a phase."""
        logger.info(f"Creating {phase.name} environment...")
        
        if phase.env_type == 'full':
            # Full battle environment (would need proper implementation)
            env = create_test_battle_env('turn')  # Placeholder
            logger.warning("Full battle environment not yet implemented, using Turn reward as fallback")
        else:
            env = create_test_battle_env(phase.env_type)
        
        return env
    
    def _create_trainer(self, env, phase: CurriculumPhase):
        """Create trainer for a phase, with warm-start if available."""
        state_shape = env.observation_space['observations'].shape
        
        logger.info(f"Creating trainer for {phase.name}")
        logger.info(f"  State shape: {state_shape}")
        logger.info(f"  Action space: {env.action_space.n}")
        
        trainer = SimpleAlphaZeroTrainer(
            env=env,
            num_actions=env.action_space.n,
            state_shape=state_shape,
            hidden_size=128,
            learning_rate=1e-3 / (self.current_phase_idx + 1),  # Reduce learning rate in later phases
            device='cpu'
        )
        
        # Warm-start with previous phase weights if available
        if self.network_weights is not None:
            logger.info(f"Warm-starting with weights from previous phase")
            trainer.network.load_state_dict(self.network_weights)
        
        return trainer
    
    def _evaluate_phase(self, trainer: SimpleAlphaZeroTrainer, 
                        episode_rewards: List[float],
                        episode_num: int) -> Dict:
        """Evaluate current phase performance."""
        recent_rewards = episode_rewards[-10:] if len(episode_rewards) > 0 else [0.0]
        avg_reward = np.mean(recent_rewards)
        max_reward = np.max(recent_rewards)
        min_reward = np.min(recent_rewards)
        
        metrics = {
            'episode': episode_num,
            'avg_reward_10': avg_reward,
            'max_reward_10': max_reward,
            'min_reward_10': min_reward,
            'total_episodes': len(episode_rewards),
        }
        
        logger.info(f"  Episode {episode_num}: avg_reward={avg_reward:.4f}, "
                   f"max={max_reward:.4f}, min={min_reward:.4f}")
        
        return metrics
    
    def _should_advance_phase(self, phase: CurriculumPhase, 
                              episode_rewards: List[float],
                              episode_num: int) -> bool:
        """Determine if we should advance to next phase."""
        # Need minimum episodes before evaluating
        if len(episode_rewards) < phase.min_episodes_before_eval:
            return False
        
        # Get recent performance
        recent_rewards = episode_rewards[-10:]
        avg_recent = np.mean(recent_rewards)
        
        # Check success criteria
        success = avg_recent >= phase.min_avg_reward
        
        if success:
            logger.info(f"✓ Phase {phase.phase_num} success criteria met!")
            logger.info(f"  Average reward: {avg_recent:.4f} >= {phase.min_avg_reward:.4f}")
            return True
        
        return False
    
    def _save_checkpoint(self, phase: CurriculumPhase, episode_num: int):
        """Save trainer checkpoint."""
        checkpoint_path = (self.checkpoint_dir / 
                          f'phase{phase.phase_num}_ep{episode_num}_{self.timestamp}.pt')
        
        torch.save({
            'phase': phase.phase_num,
            'episode': episode_num,
            'network_state': self.trainer.network.state_dict(),
            'optimizer_state': self.trainer.optimizer.state_dict(),
        }, checkpoint_path)
        
        logger.info(f"Checkpoint saved: {checkpoint_path}")
    
    def _log_phase_summary(self, phase: CurriculumPhase, 
                          episode_rewards: List[float],
                          total_time: float):
        """Log summary of phase performance."""
        logger.info("=" * 80)
        logger.info(f"PHASE {phase.phase_num} COMPLETE: {phase.name}")
        logger.info("=" * 80)
        logger.info(f"Episodes completed: {len(episode_rewards)}")
        logger.info(f"Total reward: {np.sum(episode_rewards):.4f}")
        logger.info(f"Average reward: {np.mean(episode_rewards):.4f}")
        logger.info(f"Max reward: {np.max(episode_rewards):.4f}")
        logger.info(f"Min reward: {np.min(episode_rewards):.4f}")
        logger.info(f"Std dev: {np.std(episode_rewards):.4f}")
        logger.info(f"Time: {total_time:.1f}s ({total_time/len(episode_rewards):.2f}s/episode)")
        logger.info("")
    
    def train(self, num_phases: int = 4, skip_to_phase: int = 1):
        """
        Run curriculum learning across phases.
        
        Args:
            num_phases: Number of phases to train (default 4)
            skip_to_phase: Start from specific phase (for resuming)
        """
        import torch
        import time
        
        logger.info(f"Starting curriculum training (phases {skip_to_phase} to {num_phases})")
        logger.info("")
        
        for phase_idx in range(skip_to_phase - 1, min(num_phases, len(self.phases))):
            self.current_phase_idx = phase_idx
            phase = self.phases[phase_idx]
            
            logger.info("=" * 80)
            logger.info(f"PHASE {phase.phase_num}: {phase.name}")
            logger.info("=" * 80)
            logger.info(f"Target episodes: {phase.num_episodes}")
            logger.info(f"Success criteria: avg_reward >= {phase.min_avg_reward}")
            logger.info("")
            
            # Create environment and trainer
            env = self._create_phase_env(phase)
            self.trainer = self._create_trainer(env, phase)
            
            episode_rewards = []
            phase_start_time = time.time()
            
            # Training loop
            for episode in range(1, phase.max_episodes + 1):
                # Play episode
                episode_reward, episode_length = self.trainer._play_episode()
                episode_rewards.append(episode_reward)
                self.overall_episode_count += 1
                
                # Periodic evaluation
                if episode % phase.eval_frequency == 0:
                    self._evaluate_phase(self.trainer, episode_rewards, episode)
                
                # Check success criteria
                if (episode >= phase.min_episodes_before_eval and 
                    episode % phase.eval_frequency == 0):
                    
                    if self._should_advance_phase(phase, episode_rewards, episode):
                        # Save checkpoint before advancing
                        self._save_checkpoint(phase, episode)
                        
                        # Log phase summary
                        phase_time = time.time() - phase_start_time
                        self._log_phase_summary(phase, episode_rewards, phase_time)
                        
                        # Save network weights for next phase
                        self.network_weights = copy.deepcopy(
                            self.trainer.network.state_dict()
                        )
                        break
                
                # Max episodes limit
                if episode >= phase.max_episodes:
                    logger.warning(f"Reached maximum episodes ({phase.max_episodes})")
                    phase_time = time.time() - phase_start_time
                    self._log_phase_summary(phase, episode_rewards, phase_time)
                    
                    # Save checkpoint even if not meeting criteria
                    self._save_checkpoint(phase, episode)
                    
                    # Save weights for next phase anyway
                    self.network_weights = copy.deepcopy(
                        self.trainer.network.state_dict()
                    )
                    break
            
            # Cleanup
            env.close() if hasattr(env, 'close') else None
        
        logger.info("=" * 80)
        logger.info("CURRICULUM LEARNING COMPLETE")
        logger.info("=" * 80)
        logger.info(f"Total episodes: {self.overall_episode_count}")
        logger.info(f"Log file: {self.log_file}")
        logger.info("")


def main():
    """Run full curriculum learning."""
    trainer = CurriculumTrainer()
    
    # Run all 4 phases (or adjust as needed)
    # You can also set skip_to_phase to resume from a specific phase
    trainer.train(num_phases=4, skip_to_phase=1)


if __name__ == '__main__':
    main()
