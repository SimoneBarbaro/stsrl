"""Curriculum learning with ray tune for PPO model on STS battles.

This script implements curriculum learning for STS battles by progressively
increasing environment difficulty across multiple phases:
1. Turn-based rewards (easiest - just stay alive)
2. Block-based rewards (medium - learn to block)
3. Damage-based rewards (medium - learn to damage)
4. Win-based rewards with increasing battle count (hardest - win battles)

The policy is trained on increasingly difficult tasks, with weights carried over
between phases to warm-start learning.
"""

import argparse
import json
import logging
import os
import time
from functools import partial
from pathlib import Path
from typing import Dict, List, Optional, Union

import gymnasium as gym
import ray
from ray import tune, train
from ray.air import session
from ray.rllib.algorithms.algorithm import Algorithm
from ray.rllib.algorithms.ppo import PPOConfig
from ray.rllib.algorithms.ppo.ppo_catalog import PPOCatalog
from ray.rllib.callbacks.callbacks import RLlibCallback
from ray.rllib.core.models.configs import ModelConfig
from ray.rllib.core.rl_module import RLModuleSpec
from ray.rllib.env.base_env import BaseEnv
from ray.rllib.examples.rl_modules.classes.action_masking_rlm import ActionMaskingTorchRLModule
from ray.rllib.policy.policy import Policy
from ray.rllib.utils.metrics.metrics_logger import MetricsLogger

from stsrl.environments.battle_env import sts_prerecorded_battle_env_factory
from stsrl.models.game_embeddings import StsEmbeddingModuleEncoderConfig

logger = logging.getLogger(__name__)
dir_path = os.path.dirname(os.path.realpath(__file__))
logging.basicConfig(
    level=logging.DEBUG,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)

def _env_creator(cfg):
    """Create a battle environment from config."""
    return sts_prerecorded_battle_env_factory(
        env_type=cfg.get("env_type", "original"),
        num_battles=cfg.get("num_battles", None),
    )


class BattleCatalog(PPOCatalog):
    """Custom catalog for STS battle environments with action masking."""

    @classmethod
    def _get_encoder_config(
        cls,
        observation_space: gym.Space,
        model_config_dict: dict,
        action_space: gym.Space = None,
    ) -> ModelConfig:
        if model_config_dict.get("custom_encoding", False):
            return StsEmbeddingModuleEncoderConfig(
                encode_battle=True,
                num_layers=model_config_dict.get("battle_encoder_num_layers", 1),
                output_dim=model_config_dict.get("battle_encoder_output_dim", 256),
            )
        return super()._get_encoder_config(
            observation_space, model_config_dict, action_space
        )


class PhaseConfig:
    """Configuration for a single curriculum phase."""

    def __init__(
        self,
        phase_num: int,
        phase_name: str,
        env_type: str = "turn",
        num_battles: Optional[int] = 1,
        success_threshold: float = 0.5,
        min_episodes: int = 50,
        max_episodes: int = 200,
    ):
        self.phase_num = phase_num
        self.phase_name = phase_name
        self.env_type = env_type
        self.num_battles = num_battles
        self.success_threshold = success_threshold
        self.min_episodes = min_episodes
        self.max_episodes = max_episodes

    def to_dict(self) -> Dict:
        """Convert to dictionary."""
        return {
            "phase_num": self.phase_num,
            "phase_name": self.phase_name,
            "env_type": self.env_type,
            "num_battles": self.num_battles,
            "success_threshold": self.success_threshold,
            "min_episodes": self.min_episodes,
            "max_episodes": self.max_episodes,
        }

def load_phases_from_json(json_path: str) -> List[PhaseConfig]:
    """Load curriculum phases from JSON file."""
    with open(json_path, "r") as f:
        config_data = json.load(f)

    phases = []
    for phase_data in config_data.get("phases", []):
        phase = PhaseConfig(
            phase_num=phase_data["phase_num"],
            phase_name=phase_data["phase_name"],
            env_type=phase_data.get("env_type", "original"),
            num_battles=phase_data.get("num_battles", 1),
            success_threshold=phase_data.get("success_threshold", 0.5),
            min_episodes=phase_data.get("min_episodes", 50),
            max_episodes=phase_data.get("max_episodes", 200),
        )
        phases.append(phase)

    return phases

PHASES = load_phases_from_json("../../resources/ppo_curriculum_phases.json")


class CurriculumCallback(RLlibCallback):
    """Callback that manages curriculum phase transitions."""

    def __init__(self):
        """
        Initialize curriculum callback.
        """
        super().__init__()
        self.phase_idx = 0
        self.episodes_in_phase = 0
        self.phase_start_time = None
        self.phases: List[PhaseConfig] = PHASES

    def on_algorithm_init(self, *, algorithm: Algorithm, **kwargs) -> None:
        """Initialize algorithm with first phase."""
        logger.info("=" * 80)
        logger.info(f"Starting Curriculum Learning with {len(self.phases)} phases")
        logger.info("=" * 80)
        self._update_phase(algorithm, 0)
        # algorithm._counters["current_env_task"] = 0
        self.phases = PHASES

    def on_train_result(
        self,
        *,
        algorithm: Algorithm,
        result: dict,
        **kwargs,
    ) -> None:
        """Update curriculum based on training results."""
        current_phase = self.phases[self.phase_idx]

        current_return = result.get("env_runners", {}).get("episode_return_mean", 0.0)
        episode_len_mean = result.get("env_runners", {}).get("episode_len_mean", 0.0)
        
        # Create phase-specific metric
        phase_prefix = f"phase_{current_phase.phase_num:02d}_{current_phase.phase_name.replace(' ', '_')}"
        
        # Update phase metrics in result with phase-specific keys
        result["phase_num"] = current_phase.phase_num
        result["phase_name"] = current_phase.phase_name
        result["phase_success_threshold"] = current_phase.success_threshold
        result["episode_return_mean"] = current_return
        
        # Add phase-separated metrics to result
        result[f"{phase_prefix}/episode_return_mean"] = current_return
        result[f"{phase_prefix}/episode_len_mean"] = episode_len_mean
        result[f"{phase_prefix}/success_threshold"] = current_phase.success_threshold
        
        # Add additional metrics per phase
        if "env_runners" in result:
            env_runners = result["env_runners"]
            for key in ["episode_reward_max", "episode_reward_min", "num_env_steps_sampled", "num_episodes"]:
                if key in env_runners:
                    result[f"{phase_prefix}/{key}"] = env_runners[key]

        logger.info(
            f"Phase {current_phase.phase_num} ({current_phase.phase_name}): "
            f"Return={current_return:.4f}, "
            f"Threshold={current_phase.success_threshold:.4f}"
        )

        # Check if we should advance to next phase
        if (
            current_return >= current_phase.success_threshold
            and self.phase_idx < len(self.phases) - 1
        ):
            logger.info(
                f"Phase {current_phase.phase_num} succeeded! "
                f"Return {current_return:.4f} >= {current_phase.success_threshold:.4f}. "
                f"Advancing to next phase..."
            )
            self._update_phase(algorithm, self.phase_idx + 1)
            result["phase_advanced"] = True
        else:
            result["phase_advanced"] = False

        # Mark completion if on last phase and threshold met
        if self.phase_idx == len(self.phases) - 1:
            if current_return >= current_phase.success_threshold:
                result["curriculum_complete"] = True
                logger.info(
                    f"Curriculum complete! Final phase achieved "
                    f"return {current_return:.4f}"
                )
            else:
                result["curriculum_complete"] = False

    def on_episode_end(
            self,
            *,
            episode,
            env_runner: Optional["EnvRunner"] = None,
            metrics_logger: Optional[MetricsLogger] = None,
            env: Optional[gym.Env] = None,
            env_index: int = 0,
            rl_module = None,
            worker: Optional["EnvRunner"] = None,
            base_env: Optional[BaseEnv] = None,
            policies: Optional[Dict] = None,
            **kwargs,
    ) -> None:
        """Log episode reward to phase-specific metrics."""
        current_phase = self.phases[self.phase_idx]
        
        # Create phase-specific metric prefix
        phase_prefix = f"phase_{current_phase.phase_num:02d}_{current_phase.phase_name.replace(' ', '_')}"
        
        # Get episode reward
        episode_reward = episode.total_reward if hasattr(episode, 'total_reward') else episode.get_return()
        
        # Log to metrics logger if available (this writes to TensorBoard)
        if metrics_logger is not None:
            metrics_logger.log_value(
                f"{phase_prefix}/episode_reward",
                episode_reward,
                window=None  # Don't use a window, log each episode individually
            )
        
        # Also use algorithm logger if available
        if hasattr(episode, '_dict') and 'env_runner' in dir(episode):
            # Try to get algorithm from environment runner
            try:
                env_runner_obj = env_runner or worker
                if env_runner_obj and hasattr(env_runner_obj, 'config') and hasattr(env_runner_obj.config, 'algorithm'):
                    alg = env_runner_obj.config.algorithm
                    if hasattr(alg, 'logger') and alg.logger:
                        alg.logger.log({
                            f"{phase_prefix}/episode_reward": episode_reward,
                        })
            except Exception:
                pass  # Gracefully handle if algorithm is not accessible

    def _update_phase(self, algorithm: Algorithm, new_phase_idx: int) -> None:
        """Switch to a new phase and update environment."""

        self.phase_idx = new_phase_idx
        phase = self.phases[new_phase_idx]

        # Update environment on all workers
        env_config = {
            "env_type": phase.env_type,
            "num_battles": phase.num_battles,
        }
        def _remote_fn(env_runner):
            # We recreate the entire env object by changing the env_config on the worker,
            # then calling its `make_env()` method.
            env_runner.config.environment(env_config=env_config)
            env_runner.make_env()

        self.episodes_in_phase = 0
        self.phase_start_time = time.time()

        logger.info(
            f"\n{'=' * 80}"
        )
        logger.info(
            f"Phase {phase.phase_num}: {phase.phase_name}"
        )
        logger.info(
            f"  Environment: {phase.env_type} with {phase.num_battles} battles"
        )
        logger.info(
            f"  Success threshold: {phase.success_threshold:.4f}"
        )
        logger.info(
            f"  Min episodes: {phase.min_episodes}, Max episodes: {phase.max_episodes}"
        )
        logger.info(
            f"{'=' * 80}\n"
        )
        algorithm.env_runner_group.foreach_env_runner(
            func=_remote_fn
        )


def load_config_from_json(json_path: str) -> PPOConfig:
    """Load PPO configuration from JSON file."""
    with open(json_path, "r") as f:
        config_data = json.load(f)

    config = PPOConfig()

    # Apply resources
    if "resources" in config_data:
        config = config.resources(**config_data["resources"])

    # Apply framework
    if "framework" in config_data:
        config = config.framework(config_data["framework"])

    # Apply RL module
    if "rl_module" in config_data:
        rl_module_config = config_data["rl_module"]
        config = config.rl_module(
            model_config=rl_module_config.get("model_config", {}),
            rl_module_spec=RLModuleSpec(
                module_class=ActionMaskingTorchRLModule, catalog_class=BattleCatalog
            ),
        )

    # Apply training
    if "training" in config_data:
        training_params = config_data["training"].copy()
        # Remove invalid parameters that aren't supported by training()
        invalid_params = ['gamma', 'lambda', 'gae_lambda']
        for param in invalid_params:
            training_params.pop(param, None)
        config = config.training(**training_params)

    # Apply environment runners
    if "env_runners" in config_data:
        config = config.env_runners(**config_data["env_runners"])

    # Apply debugging
    if "debugging" in config_data:
        config = config.debugging(**config_data["debugging"])

    # Apply fault tolerance
    if "fault_tolerance" in config_data:
        config = config.fault_tolerance(**config_data["fault_tolerance"])

    return config


def main(args):
    """Main training loop."""
    # Initialize Ray
    ray.init(ignore_reinit_error=True)

    # Register environment
    tune.register_env("stsBattleCurriculum", _env_creator)

    # Load configurations
    base_config = load_config_from_json(args.config_file)
    # Setup experiment directory
    experiment_root = Path(args.experiment_dir)
    experiment_root.mkdir(parents=True, exist_ok=True)

    timestamp = time.strftime("%Y%m%d_%H%M%S")
    experiment_dir = (
        experiment_root / f"{args.experiment_name}_{timestamp}"
    )
    experiment_dir.mkdir(parents=True, exist_ok=True)

    # Save curriculum config to experiment directory
    curriculum_config = {
        "experiment_name": args.experiment_name,
        "phases": [phase.to_dict() for phase in PHASES],
    }
    with open(experiment_dir / "curriculum_config.json", "w") as f:
        json.dump(curriculum_config, f, indent=2)

    # Configure the first phase
    first_phase = PHASES[0]
    env_config = {
        "env_type": first_phase.env_type,
        "num_battles": first_phase.num_battles,
    }

    # Build final config
    config = (
        base_config.environment("stsBattleCurriculum", env_config=env_config)
        .callbacks(CurriculumCallback)
    )

    #config.build().train()
    # Create Tune config
    tune_config = tune.TuneConfig(
        trial_name_creator=lambda trial: f"{trial.trainable_name}_{trial.trial_id}",
        trial_dirname_creator=lambda trial: f"{trial.trial_id}",
    )
    # Create tuner
    tuner = tune.Tuner(
        "PPO",
        param_space=config,
        run_config=train.RunConfig(
            storage_path=str(experiment_root),
            name=f"{args.experiment_name}_{timestamp}",
            stop={
                "training_iteration": args.stop_iters,
                "env_steps_sampled": args.stop_timesteps,
            },
            checkpoint_config=train.CheckpointConfig(
                checkpoint_frequency=args.checkpoint_freq,
                checkpoint_at_end=True,
            ),
            failure_config=train.FailureConfig(max_failures=-1),
            verbose=1,
        ),
        tune_config=tune_config,
    )

    logger.info(f"Starting curriculum learning experiment: {args.experiment_name}")
    logger.info(f"Experiment directory: {experiment_dir}")
    logger.info(f"Number of phases: {len(PHASES)}")
    for phase in PHASES:
        logger.info(
            f"  Phase {phase.phase_num}: {phase.phase_name} "
            f"({phase.env_type}, {phase.num_battles} battles)"
        )

    results = tuner.fit()

    # Get best result
    best_result = results.get_best_result(
        metric="env_runners/episode_return_mean", mode="max"
    )

    logger.info(f"\nBest result: {best_result}")

    # Save best model
    if best_result.checkpoint:
        best_checkpoint_dir = experiment_dir / "best_checkpoint"
        best_checkpoint_dir.mkdir(exist_ok=True)
        logger.info(f"Best checkpoint: {best_result.checkpoint.path}")

    ray.shutdown()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        prog="RayTrainCurriculumBattleModel",
        description="Trains a PPO model with curriculum learning on STS battles",
    )
    parser.add_argument(
        "--config-file",
        help="JSON file for PPOConfig parameters",
        type=str,
        required=True,
    )
    parser.add_argument(
        "--experiment-name",
        help="Name of the experiment",
        type=str,
        default="curriculum_battle",
    )
    parser.add_argument(
        "--experiment-dir",
        help="Root directory for experiments",
        type=str,
        default="experiments",
    )
    parser.add_argument(
        "--stop-iters",
        help="Number of training iterations before stopping",
        type=int,
        default=500,
    )
    parser.add_argument(
        "--stop-timesteps",
        help="Number of environment steps before stopping",
        type=int,
        default=1000000,
    )
    parser.add_argument(
        "--checkpoint-freq",
        help="Checkpoint frequency (every N iterations)",
        type=int,
        default=10,
    )

    args = parser.parse_args()

    main(args)
