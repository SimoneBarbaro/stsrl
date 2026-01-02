"""
Simple Phase Runner for Curriculum Learning.

Executes a single phase with detailed logging and monitoring.
"""

import logging
import sys
import json
import numpy as np
from pathlib import Path
from datetime import datetime
import time
import csv

from stsrl.trainer.simple_alpha_zero import SimpleAlphaZeroTrainer
from environments.battle_env import sts_prerecorded_battle_env_factory

logger = logging.getLogger(__name__)


class PhaseRunner:
    """Run a single curriculum phase with monitoring and logging."""
    
    def __init__(self, 
                 phase_num: int,
                 phase_name: str,
                 env_type: str,
                 target_episodes: int = 100,
                 success_threshold: float = 0.5,
                 log_dir: str = 'curriculum_logs',
                 checkpoint_dir: str = 'curriculum_checkpoints'):
        """Initialize phase runner."""
        self.phase_num = phase_num
        self.phase_name = phase_name
        self.env_type = env_type
        self.target_episodes = target_episodes
        self.success_threshold = success_threshold
        
        self.log_dir = Path(log_dir)
        self.checkpoint_dir = Path(checkpoint_dir)
        self.log_dir.mkdir(exist_ok=True)
        self.checkpoint_dir.mkdir(exist_ok=True)
        
        self.timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        self.csv_file = self.log_dir / f'phase{phase_num}_{self.timestamp}.csv'
        self.log_file = self.log_dir / f'phase{phase_num}_{self.timestamp}.log'
        
        self._setup_logging()
        self._init_csv()
    
    def _setup_logging(self):
        """Setup logging."""
        fh = logging.FileHandler(self.log_file)
        fh.setLevel(logging.DEBUG)
        
        ch = logging.StreamHandler()
        ch.setLevel(logging.INFO)
        
        formatter = logging.Formatter(
            '%(asctime)s [%(levelname)s] %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S'
        )
        fh.setFormatter(formatter)
        ch.setFormatter(formatter)
        
        root_logger = logging.getLogger()
        root_logger.setLevel(logging.DEBUG)
        root_logger.addHandler(fh)
        root_logger.addHandler(ch)
    
    def _init_csv(self):
        """Initialize CSV logging."""
        with open(self.csv_file, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([
                'episode', 
                'reward', 
                'length',
                'avg_reward_10',
                'success'
            ])
    
    def _log_episode(self, episode: int, reward: float, length: int):
        """Log episode results to CSV."""
        with open(self.csv_file, 'a', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([episode, reward, length, '', ''])
    
    def run(self, max_episodes: int = None, initial_weights: dict = None):
        """
        Run the phase.
        
        Args:
            max_episodes: Max episodes to run (overrides target_episodes if set)
            initial_weights: Pre-trained weights to start from
            
        Returns:
            (episode_rewards, success, final_weights)
        """
        import torch
        
        max_episodes = max_episodes or self.target_episodes * 2
        
        logger.info("=" * 80)
        logger.info(f"PHASE {self.phase_num}: {self.phase_name}")
        logger.info("=" * 80)
        logger.info(f"Environment type: {self.env_type}")
        logger.info(f"Target episodes: {self.target_episodes}")
        logger.info(f"Max episodes: {max_episodes}")
        logger.info(f"Success threshold: {self.success_threshold}")
        logger.info("")
        
        # Create environment
        logger.info("Creating environment...")
        env = sts_prerecorded_battle_env_factory(self.env_type)
        state_shape = env.observation_space['observations'].shape
        num_actions = env.action_space.n
        
        logger.info(f"  State shape: {state_shape}")
        logger.info(f"  Action space: {num_actions}")
        
        # Create trainer
        logger.info("Creating trainer...")
        trainer = SimpleAlphaZeroTrainer(
            env=env,
            num_actions=num_actions,
            state_shape=state_shape,
            hidden_size=128,
            learning_rate=1e-3,
            device='cuda' if torch.cuda.is_available() else 'cpu'
        )
        
        # Load initial weights if provided
        if initial_weights is not None:
            logger.info("Loading weights from previous phase...")
            trainer.network.load_state_dict(initial_weights)
        
        logger.info("")
        logger.info("Starting training loop...")
        logger.info("")
        
        episode_rewards = []
        phase_start_time = time.time()
        
        # Training loop
        episode = 0
        while episode < max_episodes:
            episode += 1
            
            # Play episode
            reward, length = trainer.play_episode()
            episode_rewards.append(reward)
            
            # Log to CSV
            self._log_episode(episode, reward, length)
            
            # Periodic console output
            if episode % 10 == 0:
                recent_rewards = episode_rewards[-10:]
                avg_recent = np.mean(recent_rewards)
                
                elapsed = time.time() - phase_start_time
                rate = episode / elapsed
                
                logger.info(f"Episode {episode:3d} | "
                           f"reward={reward:7.3f} | "
                           f"length={length:3d} | "
                           f"avg_10={avg_recent:7.3f} | "
                           f"rate={rate:.2f}ep/s")
                
                # Update CSV with average
                with open(self.csv_file, 'a') as f:
                    # This is a bit hacky but works for quick updates
                    pass
                
                # Check success criteria
                if episode >= self.target_episodes:
                    if avg_recent >= self.success_threshold:
                        logger.info("")
                        logger.info(f"✓ SUCCESS! Avg reward {avg_recent:.3f} >= "
                                   f"{self.success_threshold:.3f}")
                        break
        
        # Phase complete
        phase_time = time.time() - phase_start_time
        
        logger.info("")
        logger.info("=" * 80)
        logger.info(f"Phase {self.phase_num} Complete")
        logger.info("=" * 80)
        logger.info(f"Episodes: {len(episode_rewards)}")
        logger.info(f"Total reward: {np.sum(episode_rewards):.1f}")
        logger.info(f"Average reward: {np.mean(episode_rewards):.4f}")
        logger.info(f"Max reward: {np.max(episode_rewards):.4f}")
        logger.info(f"Min reward: {np.min(episode_rewards):.4f}")
        logger.info(f"Time: {phase_time:.1f}s ({phase_time/len(episode_rewards):.2f}s/ep)")
        logger.info(f"Log: {self.log_file}")
        logger.info(f"CSV: {self.csv_file}")
        logger.info("")
        
        # Save weights
        weights_path = self.checkpoint_dir / f'phase{self.phase_num}_weights.pt'
        torch.save(trainer.network.state_dict(), weights_path)
        logger.info(f"Weights saved: {weights_path}")
        
        # Cleanup
        env.close() if hasattr(env, 'close') else None
        
        success = (len(episode_rewards) < max_episodes)
        return episode_rewards, success, trainer.network.state_dict()


def run_phase_1():
    """Run Phase 1: Turn Reward."""
    runner = PhaseRunner(
        phase_num=1,
        phase_name="Turn Reward",
        env_type='turn',
        target_episodes=100,
        success_threshold=0.5
    )
    rewards, success, weights = runner.run(max_episodes=200)
    return rewards, success, weights


def run_phase_2(initial_weights=None):
    """Run Phase 2: Block Reward."""
    runner = PhaseRunner(
        phase_num=2,
        phase_name="Block Reward",
        env_type='block',
        target_episodes=150,
        success_threshold=0.0
    )
    rewards, success, weights = runner.run(max_episodes=300, initial_weights=initial_weights)
    return rewards, success, weights


def run_phase_3(initial_weights=None):
    """Run Phase 3: Damage Reward."""
    runner = PhaseRunner(
        phase_num=3,
        phase_name="Damage Reward",
        env_type='damage',
        target_episodes=200,
        success_threshold=0.1
    )
    rewards, success, weights = runner.run(max_episodes=400, initial_weights=initial_weights)
    return rewards, success, weights


def run_full_curriculum():
    """Run full 3-phase curriculum."""
    logger.info("=" * 80)
    logger.info("AlphaZero Curriculum Learning - Full Run")
    logger.info("=" * 80)
    logger.info("")
    
    # Phase 1
    rewards1, success1, weights1 = run_phase_1()
    
    if not success1:
        logger.warning("Phase 1 did not meet success criteria, but continuing...")
    
    logger.info("")
    logger.info("Moving to Phase 2...")
    logger.info("")
    
    # Phase 2
    rewards2, success2, weights2 = run_phase_2(initial_weights=weights1)
    
    if not success2:
        logger.warning("Phase 2 did not meet success criteria, but continuing...")
    
    logger.info("")
    logger.info("Moving to Phase 3...")
    logger.info("")
    
    # Phase 3
    rewards3, success3, weights3 = run_phase_3(initial_weights=weights2)
    
    logger.info("")
    logger.info("=" * 80)
    logger.info("CURRICULUM COMPLETE")
    logger.info("=" * 80)
    logger.info(f"Phase 1: {len(rewards1)} episodes, success={success1}")
    logger.info(f"Phase 2: {len(rewards2)} episodes, success={success2}")
    logger.info(f"Phase 3: {len(rewards3)} episodes, success={success3}")
    logger.info("")


if __name__ == '__main__':
    run_full_curriculum()
