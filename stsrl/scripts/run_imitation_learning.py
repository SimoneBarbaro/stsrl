"""
Imitation Learning Bootstrap for Curriculum Training.

This script demonstrates how to use behavioral cloning to initialize
a policy with a value function.

The action space dimension is automatically retrieved from the environment.

Usage:
    python run_imitation_learning.py \
        --logs game_logs/ \
        --experiment-dir experiments/ \
        --experiment-name imitation_curriculum_001 \
        --bc-epochs 50 \
        --train-ratio 0.8
"""

import datetime
import json
import argparse
import logging
import os
from pathlib import Path
from typing import Optional, Dict, Tuple, List
import torch
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
import numpy as np

from stsrl.imitation import (
    GameLogLoader,
    GameLogDataset,
    BehavioralCloningPolicy,
    BehavioralCloningTrainer
)
from stsrl.environments.battle_env import StsBattleFromSavesEnvironment

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)


def load_and_prepare_data(logs_dir: Path, train_ratio: float = 0.8, split_by_seed: bool = True):
    """Load game logs and prepare datasets.
    
    Args:
        logs_dir: Path to log file or directory
        train_ratio: Ratio for train split
        split_by_seed: If True, split by unique seeds (model evaluates on unseen seeds)
                      If False, split randomly by pairs
    """
    logger.info(f"Loading game logs from {logs_dir}")
    
    if logs_dir.is_dir():
        pairs = GameLogLoader.load_from_directory(logs_dir)
    else:
        pairs = GameLogLoader.load_from_json(logs_dir)
    
    logger.info(f"Loaded {len(pairs)} state-action pairs")
    
    # Split into train/val by seed (ensures model generalizes to unseen seeds)
    train_pairs, val_pairs = GameLogLoader.split_dataset(pairs, train_ratio, split_by_seed=split_by_seed)
    logger.info(f"Train set: {len(train_pairs)}, Val set: {len(val_pairs)}")
    
    return train_pairs, val_pairs


def train_behavioral_cloning(
    train_pairs, val_pairs,
    state_dim: int = 100,
    action_dim: int = 10,
    num_epochs: int = 100,
    batch_size: int = 32,
    learning_rate: float = 1e-3,
    device: str = 'cuda',
    experiment_path: Path = None,
    policy_loss_weight: float = 1.0,
    value_loss_weight: float = 0.5
) -> Tuple[BehavioralCloningPolicy, Dict]:
    """Train behavioral cloning policy with value function."""
    
    logger.info("=" * 80)
    logger.info("BEHAVIORAL CLONING TRAINING")
    logger.info("=" * 80)
    
    # Create TensorBoard writer
    tb_writer = SummaryWriter(log_dir=str(experiment_path / 'tensorboard'))
    
    # Create datasets
    train_dataset = GameLogDataset(train_pairs)
    val_dataset = GameLogDataset(val_pairs)
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0
    )
    
    # Create policy
    policy = BehavioralCloningPolicy(
        state_dim=state_dim,
        action_dim=action_dim,
        hidden_sizes=[512, 256, 128]
    )
    
    # Train
    trainer = BehavioralCloningTrainer(
        policy,
        learning_rate=learning_rate,
        device=device,
        policy_loss_weight=policy_loss_weight,
        value_loss_weight=value_loss_weight
    )
    
    logger.info(f"Training with {len(train_loader)} batches")
    results = trainer.train(
        train_loader,
        val_loader=val_loader,
        num_epochs=num_epochs,
        patience=15
    )
    
    # Log metrics to TensorBoard
    for epoch, (policy_loss, value_loss, total_loss, accuracy) in enumerate(
        zip(results['metrics']['policy_loss'], 
            results['metrics']['value_loss'],
            results['metrics']['total_loss'],
            results['metrics']['accuracy'])
    ):
        tb_writer.add_scalar('train/policy_loss', policy_loss, epoch)
        tb_writer.add_scalar('train/value_loss', value_loss, epoch)
        tb_writer.add_scalar('train/total_loss', total_loss, epoch)
        tb_writer.add_scalar('train/accuracy', accuracy, epoch)
    
    tb_writer.close()
    
    # Save checkpoint
    checkpoint_path = experiment_path / 'bc_policy.pt'
    torch.save({
        'model_state_dict': policy.state_dict(),
        'state_dim': state_dim,
        'action_dim': action_dim,
        'metrics': results['metrics']
    }, checkpoint_path)
    logger.info(f"Saved policy checkpoint to {checkpoint_path}")
    
    logger.info("=" * 80)
    logger.info("BEHAVIORAL CLONING COMPLETE")
    logger.info("=" * 80)
    logger.info(f"Final train policy loss: {results['final_train_policy_loss']:.4f}")
    logger.info(f"Final train value loss: {results['final_train_value_loss']:.4f}")
    logger.info(f"Final train accuracy: {results['final_train_accuracy']:.4f}")
    logger.info("")
    
    return policy, results


def load_battle_json_strings(logs_dir: Path) -> List[str]:
    """Load raw battle JSON strings from log files for environment evaluation."""
    battle_jsons = []
    
    if logs_dir.is_dir():
        for json_file in logs_dir.glob('*.json'):
            try:
                with open(json_file, 'r') as f:
                    for line in f:
                        try:
                            line = line.strip()
                            if line:
                                entry = json.loads(line)
                                if isinstance(entry, list):
                                    # Handle batched format
                                    for item in entry:
                                        if 'state' in item:
                                            battle_jsons.append(json.dumps(item['state']))
                                elif isinstance(entry, dict) and 'state' in entry:
                                    # Handle single entry format
                                    battle_jsons.append(json.dumps(entry['state']))
                        except json.JSONDecodeError:
                            pass
            except Exception as e:
                logger.warning(f"Could not read battle file {json_file}: {e}")
    else:
        # Single file
        try:
            with open(logs_dir, 'r') as f:
                for line in f:
                    try:
                        line = line.strip()
                        if line:
                            entry = json.loads(line)
                            if isinstance(entry, list):
                                for item in entry:
                                    if 'state' in item:
                                        battle_jsons.append(json.dumps(item['state']))
                            elif isinstance(entry, dict) and 'state' in entry:
                                battle_jsons.append(json.dumps(entry['state']))
                    except json.JSONDecodeError:
                        pass
        except Exception as e:
            logger.warning(f"Could not read battle file {logs_dir}: {e}")
    
    logger.info(f"Loaded {len(battle_jsons)} battle JSON strings for evaluation")
    return battle_jsons


def evaluate_policy_on_environment(
    policy: BehavioralCloningPolicy,
    battles: List[str],
    num_episodes: int = 10,
    device: str = 'cuda'
) -> Dict[str, float]:
    """Evaluate policy on environment using validation battle logs.
    
    Args:
        policy: Trained BC policy
        battles: List of battle JSON strings
        num_episodes: Number of episodes to evaluate
        device: Device to run on
    
    Returns:
        Dictionary with evaluation metrics
    """
    logger.info("=" * 80)
    logger.info("POLICY EVALUATION")
    logger.info("=" * 80)
    
    policy.eval()
    policy.to(device)
    
    env = StsBattleFromSavesEnvironment(battles=battles)
    
    # Validate action space match on first reset
    test_obs, _ = env.reset()
    env_action_space_size = test_obs['action_mask'].shape[0]
    
    if env_action_space_size != policy.action_dim:
        logger.error(
            f"Action space mismatch! Environment has {env_action_space_size} actions "
            f"but policy was trained with {policy.action_dim} actions. "
            f"The policy cannot generalize to this environment. "
            f"Ensure the training data includes all action types from the environment."
        )
        return {}
    
    logger.info(f"Environment action space: {env_action_space_size}, Policy action space: {policy.action_dim}")
    
    episode_returns = []
    episode_lengths = []
    action_values = []
    
    for episode in range(min(num_episodes, len(battles))):
        if episode > 0:  # Already reset once for validation
            test_obs, _ = env.reset()
        else:
            test_obs = test_obs  # Use the obs from validation
        
        obs = test_obs
        episode_return = 0.0
        episode_length = 0
        done = False
        truncated = False
        
        while not (done or truncated) and episode_length < 500:
            # Get action from policy
            obs_tensor = torch.tensor(obs['observations'], dtype=torch.float32, device=device)
            action_mask = torch.tensor(obs['action_mask'], dtype=torch.bool, device=device)
            
            with torch.no_grad():
                logits, value = policy(obs_tensor.unsqueeze(0))
                # Apply action mask: set invalid actions to very negative logits
                logits = logits.clone()
                logits[0, ~action_mask] = float('-inf')
                probs = torch.softmax(logits, dim=-1)
                action = torch.multinomial(probs, 1)[0].item()
                action_value = value[0].item()
            
            # Take action
            obs, reward, done, truncated, info = env.step(action)
            episode_return += reward
            episode_length += 1
            action_values.append(action_value)
        
        episode_returns.append(episode_return)
        episode_lengths.append(episode_length)
        logger.info(f"Episode {episode + 1}: return={episode_return:.2f}, length={episode_length}")
    
    metrics = {
        'mean_return': float(np.mean(episode_returns)) if episode_returns else 0.0,
        'std_return': float(np.std(episode_returns)) if episode_returns else 0.0,
        'mean_length': float(np.mean(episode_lengths)) if episode_lengths else 0.0,
        'mean_value': float(np.mean(action_values)) if action_values else 0.0
    }
    
    logger.info(f"Mean return: {metrics['mean_return']:.4f} +/- {metrics['std_return']:.4f}")
    logger.info(f"Mean episode length: {metrics['mean_length']:.1f}")
    logger.info(f"Mean value estimate: {metrics['mean_value']:.4f}")
    logger.info("=" * 80)
    
    return metrics


def main():
    parser = argparse.ArgumentParser(
        description="Imitation learning + curriculum training"
    )
    
    parser.add_argument(
        '--logs',
        type=Path,
        required=True,
        help='File or dir containing game logs'
    )

    parser.add_argument(
        '--experiment-dir',
        type=str,
        required=True,
        help='Experiment dir'
    )

    parser.add_argument(
        '--experiment-name',
        type=str,
        default='imitation',
        help='Experiment name'
    )
    parser.add_argument(
        '--continue-experiment-dir',
        help='Continue an existing experiment'
    )
    parser.add_argument(
        '--bc-epochs',
        type=int,
        default=50,
        help='Epochs for behavioral cloning training'
    )
    
    parser.add_argument(
        '--train-ratio',
        type=float,
        default=0.8,
        help='Train/val split ratio'
    )
    
    parser.add_argument(
        '--batch-size',
        type=int,
        default=32,
        help='Batch size for BC training'
    )
    
    parser.add_argument(
        '--eval-episodes',
        type=int,
        default=10,
        help='Number of episodes for policy evaluation'
    )
    
    parser.add_argument(
        '--policy-loss-weight',
        type=float,
        default=1.0,
        help='Weight for policy loss in combined objective'
    )
    
    parser.add_argument(
        '--value-loss-weight',
        type=float,
        default=0.5,
        help='Weight for value loss in combined objective'
    )
    
    args = parser.parse_args()
    if args.continue_experiment_dir:
        experiment_path = Path(args.continue_experiment_dir)
    else:
        # Create experiment directory
        experiment_path = Path(args.experiment_dir) / args.experiment_name / datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        os.makedirs(experiment_path, exist_ok=True)
        logger.info(f"Experiment path: {experiment_path}")

        # Load data
        train_pairs, val_pairs = load_and_prepare_data(args.logs, args.train_ratio)
        
    battle_jsons = load_battle_json_strings(args.logs)
    if not battle_jsons:
        logger.error("Could not load battle data. Exiting.")
        return

    test_env = StsBattleFromSavesEnvironment(battles=battle_jsons)
    action_dim = test_env.action_space.shape[0]
    logger.info(f"Environment action space size: {action_dim}")
    
    # Infer state_dim from data
    sample_state = train_pairs[0].state
    state_dim = len(sample_state)
    logger.info(f"Inferred state_dim={state_dim} from training data")
    
    # Train behavioral cloning with value function
    bc_policy, bc_results = train_behavioral_cloning(
        train_pairs,
        val_pairs,
        state_dim=state_dim,
        action_dim=action_dim,
        num_epochs=args.bc_epochs,
        batch_size=args.batch_size,
        device="cuda" if torch.cuda.is_available() else "cpu",
        experiment_path=experiment_path,
        policy_loss_weight=args.policy_loss_weight,
        value_loss_weight=args.value_loss_weight
    )
    
    # Load battle JSON strings for environment evaluation
    battle_jsons = load_battle_json_strings(args.logs)
    
    try:
        eval_metrics = evaluate_policy_on_environment(
            bc_policy,
            battles=battle_jsons,
            num_episodes=args.eval_episodes,
            device="cuda" if torch.cuda.is_available() else "cpu"
        )
        
        # Save evaluation metrics
        with open(experiment_path / 'eval_metrics.json', 'w') as f:
            json.dump(eval_metrics, f, indent=2)
    except Exception as e:
        logger.warning(f"Could not evaluate on environment: {e}")
        eval_metrics = {}
    
    # Save summary
    summary = {
        'bc_training': bc_results,
        'evaluation': eval_metrics,
        'config': {
            'state_dim': state_dim,
            'action_dim': action_dim,
            'bc_epochs': args.bc_epochs,
            'train_ratio': args.train_ratio,
            'batch_size': args.batch_size,
            'policy_loss_weight': args.policy_loss_weight,
            'value_loss_weight': args.value_loss_weight
        }
    }
    
    with open(experiment_path / 'summary.json', 'w') as f:
        json.dump(summary, f, indent=2, default=str)
    
    logger.info(f"Experiment completed. Results saved to {experiment_path}")

if __name__ == "__main__":
    main()
