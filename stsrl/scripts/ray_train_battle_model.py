"""Training with ray tune for a PPO model without any tree search"""
import argparse
import logging
import os
import time

import gymnasium as gym
import ray
from ray import tune, train
from ray.rllib.algorithms.algorithm import Algorithm
from ray.rllib.algorithms.ppo import PPOConfig
from ray.rllib.algorithms.ppo.ppo_catalog import PPOCatalog
from ray.rllib.core.models.configs import ModelConfig
from ray.rllib.core.rl_module import RLModuleSpec
from ray.rllib.examples.rl_modules.classes.action_masking_rlm import ActionMaskingTorchRLModule

from stsrl.environments.battle_env import StsBattleFromSavesEnvironment
from stsrl.models.game_embeddings import StsEmbeddingModuleEncoderConfig

import json
logger = logging.getLogger(__name__)
dir_path = os.path.dirname(os.path.realpath(__file__))
logging.basicConfig(#filename=os.path.join(dir_path, "../../logs", f"ray_train_battle_model.log"),
                    level=logging.DEBUG,
                    filemode="w")


def _env_creator(cfg):
    return StsBattleFromSavesEnvironment(**cfg)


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


def load_config_from_json(json_path):
    with open(json_path, "r") as f:
        config_data = json.load(f)

    # Build PPOConfig dynamically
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
                module_class=ActionMaskingTorchRLModule,
                catalog_class=BattleCatalog
            )
        )

    # Apply training
    if "training" in config_data:
        config = config.training(**config_data["training"])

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
    with open(args.battle_file) as f:
        battles = f.readlines()

    ray.init()

    tune.register_env('stsBattle', _env_creator)

    config = load_config_from_json(args.config_file)
    config = config.environment(
            "stsBattle",
            action_mask_key="action_mask",
            env_config={"battles": battles}
    )
    #config.env_runners(num_env_runners=0).build().training_step()

    path = os.path.join(dir_path, "../../experiments", "ray_tune")
    experiment_dir = os.path.join(path, args.experiment_name)
    tune_config = tune.TuneConfig(
        trial_name_creator=lambda trial: f"{trial.trainable_name}_{trial.trial_id}",
        trial_dirname_creator=lambda trial: f"{trial.trial_id}",
    )

    if not tune.Tuner.can_restore(experiment_dir):
        tuner = tune.Tuner(
            "PPO",
            param_space=config,
            run_config=train.RunConfig(
                stop={"env_runners/episode_return_mean": 1.0},
                storage_path=path, name=args.experiment_name,
                checkpoint_config=train.CheckpointConfig(
                    checkpoint_frequency=10, checkpoint_at_end=True
                ),
                failure_config=train.FailureConfig(max_failures=-1)
            ),
            tune_config=tune_config
        )
        tuner.fit()
    else:
        tuner = tune.Tuner.restore(
            experiment_dir, "PPO",
            param_space=config,
            restart_errored=True
        )
        tuner.fit()
    algo = Algorithm.from_checkpoint(
        tuner.get_results()
        .get_best_result(
            metric="env_runners/episode_return_mean", mode="max")
        .checkpoint.path)
    ray.shutdown()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        prog='RayTrainBattleModel',
        description='Runs a ray tune job on the stored battles passed in the file given as argument',
    )
    parser.add_argument('--battle-file', help="file where the battles are stored", type=str)
    parser.add_argument('--config-file', help="JSON file for PPOConfig parameters", type=str, required=True)
    parser.add_argument('--experiment-name', help="Name of the experiment we are running", type=str, required=True)

    args = parser.parse_args()

    main(args)
