"""
Imitation Learning Bootstrap for Curriculum Training.

This script demonstrates how to use behavioral cloning to initialize
a policy, then fine-tune with curriculum learning.

Usage:
    python run_imitation_bootstrap_curriculum.py \
        --logs-dir game_logs/ \
        --output-name imitation_curriculum_001 \
        --epochs 50 \
        --train-ratio 0.8
"""

import json
import argparse
import logging
from pathlib import Path
from typing import Optional, Dict
import torch
from torch.utils.data import DataLoader

from stsrl.imitation import (
    GameLogLoader,
    GameLogDataset,
    BehavioralCloningPolicy,
    BehavioralCloningTrainer
)
from stsrl.trainer.curriculum_phase_trainer import CurriculumPhaseTrainer, ExperimentConfig, ExperimentPhaseConfig

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)


def load_and_prepare_data(logs_dir: Path, train_ratio: float = 0.8):
    """Load game logs and prepare datasets."""
    logger.info(f"Loading game logs from {logs_dir}")
    
    if logs_dir.is_dir():
        pairs = GameLogLoader.load_from_directory(logs_dir)
    else:
        pairs = GameLogLoader.load_from_json(logs_dir)
    
    logger.info(f"Loaded {len(pairs)} state-action pairs")
    
    # Split into train/val
    train_pairs, val_pairs = GameLogLoader.split_dataset(pairs, train_ratio)
    logger.info(f"Train set: {len(train_pairs)}, Val set: {len(val_pairs)}")
    
    return train_pairs, val_pairs


def train_behavioral_cloning(
    train_pairs, val_pairs,
    state_dim: int = 100,
    action_dim: int = 10,
    num_epochs: int = 100,
    batch_size: int = 32,
    learning_rate: float = 1e-3,
    device: str = 'cuda'
) -> BehavioralCloningPolicy:
    """Train behavioral cloning policy."""
    
    logger.info("=" * 80)
    logger.info("BEHAVIORAL CLONING TRAINING")
    logger.info("=" * 80)
    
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
        device=device
    )
    
    logger.info(f"Training with {len(train_loader)} batches")
    results = trainer.train(
        train_loader,
        val_loader=val_loader,
        num_epochs=num_epochs,
        patience=15
    )
    
    logger.info("=" * 80)
    logger.info("BEHAVIORAL CLONING COMPLETE")
    logger.info("=" * 80)
    logger.info(f"Final train loss: {results['final_train_loss']:.4f}")
    logger.info(f"Final train accuracy: {results['final_train_accuracy']:.4f}")
    logger.info("")
    
    return policy


def load_curriculum_config(config_path: Path) -> ExperimentConfig:
    """Load curriculum configuration from JSON."""
    with open(config_path, 'r') as f:
        config_data = json.load(f)
    
    phases = [
        ExperimentPhaseConfig(**phase)
        for phase in config_data['phases']
    ]
    
    return ExperimentConfig(
        experiment_name=config_data['experiment_name'],
        phases=phases
    )


def run_curriculum_with_imitation(
    bc_policy: BehavioralCloningPolicy,
    curriculum_config: ExperimentConfig,
    experiment_name: str,
    experiment_dir: Path = Path("experiments")
) -> Dict:
    """Run curriculum training initialized with BC policy."""
    
    logger.info("=" * 80)
    logger.info("CURRICULUM TRAINING WITH IMITATION INITIALIZATION")
    logger.info("=" * 80)
    logger.info(f"Experiment: {experiment_name}")
    logger.info(f"Phases: {len(curriculum_config.phases)}")
    logger.info("")
    
    # Get initial weights from BC policy
    initial_weights = bc_policy.state_dict()
    
    # Track results across phases
    phase_results = []
    
    for phase_config in curriculum_config.phases:
        logger.info("")
        logger.info(f"Starting Phase {phase_config.phase_num}: {phase_config.phase_name}")
        logger.info("")
        
        # Create phase trainer
        phase_trainer = CurriculumPhaseTrainer(
            phase_num=phase_config.phase_num,
            phase_name=phase_config.phase_name,
            env_type=phase_config.env_type,
            num_battles=phase_config.num_battles,
            experiment_dir=experiment_dir,
            success_threshold=phase_config.success_threshold,
            target_episodes=phase_config.target_episodes,
            max_episodes=phase_config.max_episodes
        )
        
        # Run phase with BC-initialized weights
        episode_rewards, success, final_weights = phase_trainer.run(
            initial_weights=initial_weights
        )
        
        # Store results
        phase_results.append({
            'phase_num': phase_config.phase_num,
            'phase_name': phase_config.phase_name,
            'success': success,
            'avg_reward': sum(episode_rewards) / len(episode_rewards),
            'max_reward': max(episode_rewards),
            'episodes': len(episode_rewards)
        })
        
        # Use final weights as initialization for next phase
        initial_weights = final_weights
    
    logger.info("")
    logger.info("=" * 80)
    logger.info("CURRICULUM TRAINING COMPLETE")
    logger.info("=" * 80)
    
    # Print summary
    successful = sum(1 for r in phase_results if r['success'])
    logger.info(f"Success rate: {successful}/{len(phase_results)}")
    logger.info("")
    
    for result in phase_results:
        status = "PASS" if result['success'] else "FAIL"
        logger.info(f"Phase {result['phase_num']}: {status} "
                   f"(avg_reward={result['avg_reward']:.4f}, "
                   f"episodes={result['episodes']})")
    
    return {
        'bc_policy': bc_policy,
        'phase_results': phase_results,
        'success_rate': successful / len(phase_results)
    }


def main():
    parser = argparse.ArgumentParser(
        description="Imitation learning + curriculum training"
    )
    
    parser.add_argument(
        '--logs-dir',
        type=Path,
        required=True,
        help='Directory containing game logs in JSON format'
    )
    
    parser.add_argument(
        '--curriculum-config',
        type=Path,
        default=Path('resources/curriculum_experiment.json'),
        help='Curriculum config JSON file'
    )
    
    parser.add_argument(
        '--output-name',
        type=str,
        default='imitation_curriculum_bootstrap',
        help='Experiment name'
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
        '--device',
        type=str,
        default='cuda' if torch.cuda.is_available() else 'cpu',
        help='Device (cuda or cpu)'
    )
    
    args = parser.parse_args()
    
    # Load data
    train_pairs, val_pairs = load_and_prepare_data(args.logs_dir, args.train_ratio)
    
    # Infer dimensions from data
    sample_state, sample_action = train_pairs[0].state, train_pairs[0].action
    state_dim = len(GameLogDataset._default_encoder(sample_state))
    action_dim = max(p.action for p in train_pairs) + 1
    
    logger.info(f"Inferred state_dim={state_dim}, action_dim={action_dim}")
    
    # Train behavioral cloning
    bc_policy = train_behavioral_cloning(
        train_pairs,
        val_pairs,
        state_dim=state_dim,
        action_dim=action_dim,
        num_epochs=args.bc_epochs,
        batch_size=args.batch_size,
        device=args.device
    )
    
    # Load curriculum config
    curriculum_config = load_curriculum_config(args.curriculum_config)
    
    # Run curriculum with BC initialization
    results = run_curriculum_with_imitation(
        bc_policy,
        curriculum_config,
        experiment_name=args.output_name
    )
    
    logger.info("")
    logger.info(f"Final success rate: {results['success_rate']:.1%}")
    logger.info("")


if __name__ == "__main__":
    main()
