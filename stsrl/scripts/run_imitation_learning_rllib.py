"""
Imitation Learning with Ray RLib - BC pre-training followed by PPO fine-tuning.

This script demonstrates how to:
    1. Train a behavioral cloning (BC) policy using game logs
    2. Convert the BC policy to a PPO-capable model (with value function)
    3. Fine-tune with PPO on the environment

The approach follows the Ray RLib example:
https://github.com/ray-project/ray/blob/master/rllib/examples/offline_rl/train_w_bc_finetune_w_ppo.py

Usage:
    python run_imitation_learning_rllib.py \
        --logs game_logs/ \
        --config-file configs/ppo_battle_config.json \
        --experiment-name bc_ppo_001 \
        --bc-epochs 50 \
        --train-ratio 0.8 \
        --ppo-train-iterations 100
"""

import argparse
import datetime
import json
import logging
import os
from pathlib import Path
from typing import List, Tuple

import gymnasium as gym
import ray
from ray import tune
from ray.rllib.algorithms.bc import BCConfig
from ray.rllib.algorithms.ppo.ppo_catalog import PPOCatalog
from ray.rllib.core.columns import Columns
from ray.rllib.core.models.configs import ModelConfig
from ray.rllib.core.rl_module import RLModuleSpec
from ray.rllib.examples.rl_modules.classes.action_masking_rlm import ActionMaskingTorchRLModule

from stsrl.environments.battle_env import StsBattleFromSavesEnvironment, StsBattleEnvironment
from stsrl.game_encoding import StsEncodings
from stsrl.imitation import (
    GameLogLoader, GameStateActionPair,
)
from stsrl.models.game_embeddings import BattleEmbeddingModule
from stsrl.models.game_embeddings import StsEmbeddingModuleEncoderConfig

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.DEBUG)

dir_path = os.path.dirname(os.path.realpath(__file__))


# ============================================================================
# Custom RLModule Classes for BC -> PPO transition
# ============================================================================
class BattleCatalog(PPOCatalog):
    @classmethod
    def _get_encoder_config(
            cls,
            observation_space: gym.Space,
            model_config_dict: dict,
            action_space: gym.Space = None,
    ) -> ModelConfig:
        if model_config_dict.get("custom_encoding", "False"):
            return StsEmbeddingModuleEncoderConfig(
                encode_battle=True,
                num_layers=model_config_dict.get("battle_encoder_num_layers", 1),
                output_dim=model_config_dict.get("battle_encoder_output_dim", 256))
        return super()._get_encoder_config(observation_space, model_config_dict, action_space)


class BattleEmbeddingConfig:
    """Config for battle embedding module."""

    def __init__(self, input_dim: int = None, output_dim: int = 256):
        self.input_dim = input_dim or StsEncodings.encodingInstance.obs_space_size
        self.output_dim = output_dim

    def build(self, framework: str = "torch"):
        """Build embedding module."""
        return BattleEmbeddingModule()


# ============================================================================
# Offline Data Conversion
# ============================================================================


class OfflineDataConverter:
    """Convert behavioral cloning dataset to Ray offline format."""

    @staticmethod
    def pairs_to_offline_data(
        pairs: List[GameStateActionPair], output_dir: Path, split_name: str = "train"
    ) -> Path:
        """
        Convert GameStateActionPair objects to Ray offline format (parquet).
        """

        output_dir.mkdir(parents=True, exist_ok=True)
        output_file = output_dir / f"{split_name}_dataset.parquet"

        observations = []
        actions = []
        rewards = []
        dones = []
        action_masks = []
        next_observations = []
        episode_ids = []

        for pair in pairs:
            try:
                state_str = pair.state_str
                episode_ids = json.loads(state_str).get("seed")
                env = StsBattleFromSavesEnvironment([state_str])
                obs, info = env.reset()

                # how is this line even in the logs?
                if env.bc.player.hp == 0:
                    continue
                if len(info["legal_actions"]) == 0:
                    logger.warning(f"Battle state {state_str} is illegal starting state, skip")
                    continue

                action = pair.action
                next_obs, reward, done, truncated, info = env.step(action)
                # Skip useless (lose immediately) actions from demonstrator
                if env.bc.player.hp == 0:
                    continue

                observations.append(obs["observations"])
                actions.append(action)
                rewards.append(reward)
                dones.append(done)
                action_masks.append(obs["action_mask"])
                next_observations.append(next_obs["observations"])
            except Exception as e:
                logger.warning(f"Failed to load state {state_str}", exc_info=e)

        dataset = {
            Columns.EPS_ID: episode_ids,
            Columns.OBS: observations,
            Columns.ACTIONS: actions,
            Columns.REWARDS: rewards,
            Columns.TERMINATEDS: dones,
            "action_mask": action_masks,
            Columns.NEXT_OBS: next_observations,
        }
        import pandas as pd
        df = pd.DataFrame(dataset)
        df.to_parquet(output_file, index=False)
        logger.info(f"Saved {split_name} dataset to {output_file}")
        return output_file

    @staticmethod
    def create_ray_offline_dataset(
        train_pairs: List, val_pairs: List, data_dir: Path
    ) -> Tuple[Path, Path]:
        """Create train and validation offline datasets."""
        train_file = OfflineDataConverter.pairs_to_offline_data(
            train_pairs, data_dir, split_name="train"
        )
        val_file = OfflineDataConverter.pairs_to_offline_data(
            val_pairs, data_dir, split_name="val"
        )
        return train_file, val_file

def _env_creator(cfg):
    """Environment creator function for Ray."""
    return StsBattleFromSavesEnvironment(**cfg)



def main():
    parser = argparse.ArgumentParser(
        description="Imitation Learning with BC pre-training and PPO fine-tuning"
    )

    parser.add_argument("--logs", type=Path, required=True, help="Game logs directory")

    """parser.add_argument(
        "--config-file",
        type=str,
        required=True,
        help="JSON file for PPOConfig parameters",
    )"""
    parser.add_argument(
        "--experiment-dir",
        type=str,
        help="Experiment dir",
    )

    parser.add_argument(
        "--experiment-name",
        type=str,
        default="bc_ppo_imitation",
        help="Experiment name",
    )
    parser.add_argument('--battle-file', help="file where the battles are stored", type=str)

    parser.add_argument(
        "--bc-epochs", type=int, default=50, help="Epochs for BC pre-training"
    )

    parser.add_argument(
        "--train-ratio", type=float, default=0.8, help="Train/val split ratio"
    )

    parser.add_argument(
        "--batch-size", type=int, default=32, help="Batch size for BC training"
    )

    parser.add_argument(
        "--ppo-train-iterations",
        type=int,
        default=100,
        help="Number of PPO training iterations",
    )

    parser.add_argument(
        "--ppo-lr", type=float, default=0.00002, help="PPO learning rate"
    )

    parser.add_argument(
        "--eval-episodes",
        type=int,
        default=10,
        help="Number of episodes for evaluation",
    )

    parser.add_argument(
        "--num-learners",
        type=int,
        default=1,
        help="Number of parallel learners for Ray",
    )

    parser.add_argument(
        "--num-workers",
        type=int,
        default=1,
        help="Number of env workers for Ray",
    )

    args = parser.parse_args()

    # Create experiment directory
    experiment_path = (
        Path(dir_path)
        / "../../experiments"
        / args.experiment_name
        / datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    )
    experiment_path.mkdir(parents=True, exist_ok=True)
    logger.info(f"Experiment path: {experiment_path}")

    # ========================================================================
    # STEP 1: Load and prepare data
    # ========================================================================
    logger.info("Loading game logs...")
    converter = OfflineDataConverter()
    loader = GameLogLoader()
    all_pairs = loader.load_from_json(args.logs)
    logger.info(f"Loaded {len(all_pairs)} game state-action pairs.")
    # Split into train and validation sets
    train_dataset, val_dataset = loader.split_dataset(all_pairs, train_ratio=args.train_ratio, split_by_seed=True)
    logger.info(f"Train pairs: {len(train_dataset)}, Val pairs: {len(val_dataset)}")
    # Convert to Ray offline dataset format
    data_dir = experiment_path / "data"
    train_file, val_file = converter.create_ray_offline_dataset(
        train_dataset, val_dataset, data_dir
    )
    # ========================================================================
    # STEP 2: Behavioral Cloning Pre-training
    # ========================================================================
    logger.info("Starting Behavioral Cloning pre-training...")
    tune.register_env('stsBattle', _env_creator)
    with open(args.battle_file) as f:
        battles = f.readlines()

    env = StsBattleEnvironment()

    config = (
        BCConfig()
        #.api_stack(enable_rl_module_and_learner=False, enable_env_runner_and_connector_v2=False)
        .environment("stsBattle", env_config={"battles": battles},
                     action_space=env.action_space,
                     observation_space=env.observation_space
                     )
        .offline_data(input_=[str(train_file)], dataset_num_iters_per_learner=10)
        .framework("torch")
        .training(
            lr=5e-5,
            gamma=0.99,
        )
        .resources(num_gpus=1)
        .rl_module(
            rl_module_spec=RLModuleSpec(
                module_class=ActionMaskingTorchRLModule,
                action_space=env.action_space,
                observation_space=env.observation_space,
                catalog_class=BattleCatalog))
        .env_runners(num_env_runners=0)
    )
    # train BC policy with ray tune
    bc_trainer = config.build_algo()
    for epoch in range(args.bc_epochs):
        bc_trainer.train()


    ray.shutdown()


if __name__ == "__main__":
    main()
