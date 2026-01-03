"""
Unified curriculum training system with TensorBoard logging and progressive environments.

Features:
- TensorBoard logging with hyperparameter tracking
- Progressive environment loading (1 battle -> many battles)
- Organized experiments folder with timestamps
- Weight warm-starting between phases
- Real-time metrics tracking
"""

import logging
import json
import os
import numpy as np
import torch
from pathlib import Path
from datetime import datetime
from typing import Tuple, Dict, Optional, Literal
from torch.utils.tensorboard import SummaryWriter

from stsrl.trainer.simple_alpha_zero import SimpleAlphaZeroTrainer
from environments.battle_env import TurnRewardBattleEnv, BlockRewardBattleEnv, DamageRewardBattleEnv, WinRateBattleEnv, sts_prerecorded_battle_env_factory
from stsrl.environments.battle_env import StsBattleFromSavesEnvironment

logger = logging.getLogger(__name__)
dir_path = os.path.dirname(os.path.realpath(__file__))
logging.basicConfig(filename=os.path.join(dir_path, "../../logs", f"curriculum_trainer.log"),
                    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
                    datefmt="%Y-%m-%d %H:%M:%S",
                    level=logging.INFO)


class CurriculumPhaseTrainer:
    """Trains a single curriculum phase with progressive environments and TensorBoard logging."""

    def __init__(self,
                 phase_num: int,
                 phase_name: str,
                 env_type: Literal['turn', 'block', 'damage', 'win', 'original'] = 'original',
                 num_battles: int = 1,
                 experiment_dir: Path = Path("experiments"),
                 success_threshold: float = 0.5,
                 target_episodes: int = 100,
                 max_episodes: int = 200):
        """
        Initialize curriculum phase trainer.

        Args:
            phase_num: Phase number (1, 2, 3, 4, ...)
            phase_name: Human-readable phase name

            experiment_dir: Root directory for experiments
            success_threshold: Success criterion (avg reward)
            target_episodes: Target episodes to train (min)
            max_episodes: Maximum episodes to allow (fail-safe)
        """
        self.phase_num = phase_num
        self.phase_name = phase_name
        self.success_threshold = success_threshold
        self.target_episodes = target_episodes
        self.max_episodes = max_episodes

        self.env = sts_prerecorded_battle_env_factory(
            env_type=env_type,
            num_battles=num_battles
        )

        # Setup experiment directory with timestamp
        self.timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.experiment_dir = experiment_dir / f"phase{phase_num}_{self.phase_name}_{self.timestamp}"
        self.experiment_dir.mkdir(parents=True, exist_ok=True)

        self.checkpoint_dir = self.experiment_dir / "checkpoints"
        self.checkpoint_dir.mkdir(exist_ok=True)

        self.log_dir = self.experiment_dir / "logs"
        self.log_dir.mkdir(exist_ok=True)

        # Setup TensorBoard
        self.tb_dir = self.experiment_dir / "tensorboard"
        self.tb_dir.mkdir(exist_ok=True)
        self.writer = SummaryWriter(str(self.tb_dir))

        # Setup file logging
        self._setup_file_logging()

        # Log configuration
        self.config = {
            "phase_num": phase_num,
            "phase_name": phase_name,
            "env_type": env_type,
            "num_battles": num_battles,
            "success_threshold": success_threshold,
            "target_episodes": target_episodes,
            "max_episodes": max_episodes,
            "timestamp": self.timestamp
        }

        # Save config
        with open(self.experiment_dir / "config.json", "w") as f:
            json.dump(self.config, f, indent=2)

        logger.info(f"Phase {phase_num} ({phase_name}) initialized")
        logger.info(f"  Experiment dir: {self.experiment_dir}")

    def _setup_file_logging(self):
        """Setup file logging for this phase."""
        log_file = self.log_dir / f"phase{self.phase_num}_{self.timestamp}.log"

        file_handler = logging.FileHandler(log_file)
        file_handler.setLevel(logging.DEBUG)

        formatter = logging.Formatter(
            "%(asctime)s [%(levelname)s] %(name)s: %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S"
        )
        file_handler.setFormatter(formatter)

        root_logger = logging.getLogger()
        root_logger.addHandler(file_handler)

        logger.info(f"File logging to: {log_file}")

    def run(self, initial_weights: Optional[Dict] = None) -> Tuple[list, bool, Dict]:
        """
        Run the curriculum phase.

        Args:
            initial_weights: Pre-trained weights from previous phase

        Returns:
            (episode_rewards, success, final_weights)
        """
        logger.info("=" * 80)
        logger.info(f"PHASE {self.phase_num}: {self.phase_name}")
        logger.info("=" * 80)
        logger.info(f"Target: {self.success_threshold} avg reward (min {self.target_episodes} episodes)")
        logger.info("")

        # Create environment
        logger.info("Creating environment...")
        state_shape = self.env.observation_space['observations'].shape
        num_actions = self.env.action_space.n
        logger.info(f"  State shape: {state_shape}")
        logger.info(f"  Action space: {num_actions}")

        # Create trainer
        logger.info("Creating trainer...")
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        logger.info(f"Using device: {device}")
        
        learning_rate = 1e-3
        hidden_size = 128
        
        trainer = SimpleAlphaZeroTrainer(
            env=self.env,
            num_actions=num_actions,
            state_shape=state_shape,
            hidden_size=hidden_size,
            learning_rate=learning_rate,
            device=device
        )

        # Load initial weights if provided
        if initial_weights is not None:
            logger.info("Loading weights from previous phase...")
            try:
                # Create a temporary state dict on CPU
                cpu_weights = {k: v.cpu() if isinstance(v, torch.Tensor) else v
                              for k, v in initial_weights.items()}
                trainer.network.load_state_dict(cpu_weights)
                logger.info("Weights loaded successfully")
            except Exception as e:
                logger.error(f"Failed to load weights: {e}")

        logger.info("")
        logger.info("Starting training loop...")
        logger.info("")

        # Log hyperparameters to TensorBoard (phase-specific)
        hyperparams = {
            "learning_rate": learning_rate,
            "hidden_size": hidden_size,
            "batch_size": 32,
            **self.config
        }
        self.writer.add_hparams(hyperparams, {})
        
        # Log hyperparameters as scalars (for easy viewing in phase comparison)
        self.writer.add_scalar(f"phase_{self.phase_num}/learning_rate", learning_rate, 0)
        self.writer.add_scalar(f"phase_{self.phase_num}/hidden_size", hidden_size, 0)

        # Training loop
        episode_rewards = []
        episode_lengths = []
        episode = 0

        while episode < self.max_episodes:
            episode += 1

            # Play episode
            reward, length = trainer.play_episode()
            episode_rewards.append(reward)
            episode_lengths.append(length)

            # Log to TensorBoard with phase-specific namespace
            phase_key = f"phase_{self.phase_num}"
            
            # Individual episode metrics
            self.writer.add_scalar(f"{phase_key}/episode_reward", reward, episode)
            self.writer.add_scalar(f"{phase_key}/episode_length", length, episode)
            
            # Cumulative metrics
            self.writer.add_scalar(f"{phase_key}/cumulative_reward", sum(episode_rewards), episode)
            
            # Moving averages
            if len(episode_rewards) >= 10:
                avg_10_reward = np.mean(episode_rewards[-10:])
                avg_10_length = np.mean(episode_lengths[-10:])
                self.writer.add_scalar(f"{phase_key}/avg_reward_10", avg_10_reward, episode)
                self.writer.add_scalar(f"{phase_key}/avg_length_10", avg_10_length, episode)
            
            # Running statistics
            self.writer.add_scalar(f"{phase_key}/running_avg_reward", 
                                 np.mean(episode_rewards), episode)
            self.writer.add_scalar(f"{phase_key}/running_avg_length", 
                                 np.mean(episode_lengths), episode)
            self.writer.add_scalar(f"{phase_key}/running_std_reward", 
                                 np.std(episode_rewards), episode)

            # Periodic console output
            if episode % 10 == 0:
                recent_rewards = episode_rewards[-10:]
                avg_recent = np.mean(recent_rewards)
                std_recent = np.std(recent_rewards)

                logger.info(f"Episode {episode:3d} | "
                           f"reward={reward:7.3f} | "
                           f"length={length:3d} | "
                           f"avg_10={avg_recent:7.3f} +/- {std_recent:5.3f}")

                # Check success criteria
                if episode >= self.target_episodes and avg_recent >= self.success_threshold:
                    logger.info("")
                    logger.info(f"[OK] SUCCESS! Avg reward {avg_recent:.3f} >= {self.success_threshold:.3f}")
                    logger.info("")
                    break

        # Phase complete
        logger.info("=" * 80)
        logger.info(f"Phase {self.phase_num} Complete")
        logger.info("=" * 80)
        logger.info(f"Episodes: {len(episode_rewards)}")
        logger.info(f"Total reward: {np.sum(episode_rewards):.1f}")
        logger.info(f"Average reward: {np.mean(episode_rewards):.4f}")
        logger.info(f"Std reward: {np.std(episode_rewards):.4f}")
        logger.info(f"Max reward: {np.max(episode_rewards):.4f}")
        logger.info(f"Min reward: {np.min(episode_rewards):.4f}")
        logger.info(f"Avg length: {np.mean(episode_lengths):.1f}")
        logger.info(f"Experiment: {self.experiment_dir}")
        logger.info("")

        # Log final phase metrics to TensorBoard
        phase_key = f"phase_{self.phase_num}"
        self.writer.add_scalar(f"{phase_key}/final_total_reward", 
                             np.sum(episode_rewards), 0)
        self.writer.add_scalar(f"{phase_key}/final_avg_reward", 
                             np.mean(episode_rewards), 0)
        self.writer.add_scalar(f"{phase_key}/final_std_reward", 
                             np.std(episode_rewards), 0)
        self.writer.add_scalar(f"{phase_key}/final_max_reward", 
                             np.max(episode_rewards), 0)
        self.writer.add_scalar(f"{phase_key}/final_min_reward", 
                             np.min(episode_rewards), 0)
        self.writer.add_scalar(f"{phase_key}/final_avg_length", 
                             np.mean(episode_lengths), 0)
        self.writer.add_scalar(f"{phase_key}/episodes_completed", 
                             len(episode_rewards), 0)

        # Save weights
        weights_path = self.checkpoint_dir / f"phase{self.phase_num}_weights.pt"
        torch.save(trainer.network.state_dict(), weights_path)
        logger.info(f"Weights saved: {weights_path}")

        # Cleanup
        if hasattr(self.env, 'close'):
            self.env.close()

        success = (len(episode_rewards) < self.max_episodes)

        # Close TensorBoard writer
        self.writer.flush()

        return episode_rewards, success, trainer.network.state_dict()

class ExperimentPhaseConfig:
    """Configuration for a single curriculum phase."""
    def __init__(self,
                 phase_num: int,
                 phase_name: str,
                 env_type: Literal['turn', 'block', 'damage', 'win', 'original'] = 'original',
                 num_battles: int = 1,
                 success_threshold: float = 0.5,
                 target_episodes: int = 100,
                 max_episodes: int = 200):
        """
        Initialize phase configuration.

        Args:
            phase_num: Phase number (1, 2, 3, 4, ...)
            phase_name: Human-readable phase name
            env_type: Type of environment for this phase
            num_battles: Number of battles in the environment
            success_threshold: Success criterion (avg reward)
            target_episodes: Target episodes to train (min)
            max_episodes: Maximum episodes to allow (fail-safe)
        """
        self.phase_num = phase_num
        self.phase_name = phase_name
        self.env_type = env_type
        self.num_battles = num_battles
        self.success_threshold = success_threshold
        self.target_episodes = target_episodes
        self.max_episodes = max_episodes
class ExperimentConfig:
    """Configuration for a full curriculum experiment."""
    def __init__(self,
                 experiment_name: str,
                 phases: list[ExperimentPhaseConfig]):
        """
        Initialize experiment configuration.

        Args:
            experiment_name: Name of the experiment
            phases: List of phase configurations
        """
        self.experiment_name = experiment_name
        self.phases = phases


def run_full_curriculum(experiment_root: Path,
                        experiment_config: ExperimentConfig) -> Dict[str, list]:
    """
    Run a configured full curriculum of training phases.
    """
    logger.info("=" * 80)
    logger.info("AlphaZero Curriculum Learning - Full Progressive Training")
    logger.info("=" * 80)
    logger.info("")

    logger.info(f"Experiment root directory: {experiment_root}")
    experiment_root.mkdir(parents=True, exist_ok=True)
    logger.info(f"Config: {experiment_config}")

    experiment_dir = os.path.join(experiment_root, experiment_config.experiment_name + "_" + datetime.now().strftime("%Y%m%d_%H%M%S"))
    Path(experiment_dir).mkdir(parents=True, exist_ok=True)

    all_weights = None
    all_rewards = {}

    for phase in experiment_config.phases:
        logger.info(f"Running Phase {phase.phase_num}: {phase.phase_name}")
        phase_trainer = CurriculumPhaseTrainer(
            phase_num=phase.phase_num,
            phase_name=phase.phase_name,
            env_type=phase.env_type,
            num_battles=phase.num_battles,
            experiment_dir=Path(experiment_dir),
            success_threshold=phase.success_threshold,
            target_episodes=phase.target_episodes,
            max_episodes=phase.max_episodes
        )
        rewards, success, weights = phase_trainer.run(initial_weights=all_weights)
        all_weights = weights
        all_rewards[f"phase{phase.phase_num}"] = rewards
        if not success:
            logger.warning(f"Phase {phase.phase_num} did not meet success criteria, but continuing...")

        logger.info("")

    return all_rewards


if __name__ == "__main__":
    # load config from json file
    with open(os.path.join(os.path.dirname(__file__), "../../", "resources", "curriculum_experiment.json"), "r") as f:
        config_data = json.load(f)
    experiment_config = ExperimentConfig(
        experiment_name=config_data["experiment_name"],
        phases=[
            ExperimentPhaseConfig(
                phase_num=phase["phase_num"],
                phase_name=phase["phase_name"],
                env_type=phase["env_type"],
                num_battles=phase["num_battles"],
                success_threshold=phase["success_threshold"],
                target_episodes=phase["target_episodes"],
                max_episodes=phase["max_episodes"]
            ) for phase in config_data["phases"]
        ]
    )
    all_rewards = run_full_curriculum(
        experiment_root=Path("experiments"),
        experiment_config=experiment_config
    )
