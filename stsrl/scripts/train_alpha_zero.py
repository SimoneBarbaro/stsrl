"""
Advanced training script for AlphaZero with savefile support.

Features:
- Train on prerecorded battle savefiles
- TensorBoard monitoring with hyperparameter tracking
- Encoder-based networks for better feature learning
- Async MCTS for parallel search
- Progressive difficulty curriculum

Usage:
    # Basic training on savefiles
    python stsrl/scripts/train_alpha_zero.py --mode train
    
    # Hyperparameter search
    python stsrl/scripts/train_alpha_zero.py --mode tune --trials 30
    
    # Curriculum learning (easy to hard)
    python stsrl/scripts/train_alpha_zero.py --mode curriculum
"""

import logging
import sys
import json
from pathlib import Path
from typing import List, Optional

import torch

from stsrl.trainer.alpha_zero_trainer import AlphaZeroTrainer, TrainingConfig
from stsrl.environments.battle_env import StsBattleEnvironment, StsBattleFromSavesEnvironment
from stsrl.trainer.hyperparameter_tuner import HyperparameterTuner, HyperparameterSpace

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('../../logs/training.log'),
        logging.StreamHandler(sys.stdout)
    ]
)

logger = logging.getLogger(__name__)


def create_savefile_environment(savefile_dir: Path) -> Optional[StsBattleFromSavesEnvironment]:
    """Create environment from savefiles.
    
    Args:
        savefile_dir: Directory containing battle savefiles
    
    Returns:
        StsBattleFromSavesEnvironment or None if no savefiles found
    """
    if not savefile_dir.exists():
        logger.warning(f"Savefile directory {savefile_dir} does not exist")
        return None
    
    # Load savefiles
    save_files = list(savefile_dir.glob("*.log"))
    if not save_files:
        logger.warning(f"No savefiles found in {savefile_dir}")
        return None
    
    logger.info(f"Found {len(save_files)} savefiles")
    
    # Load battle data
    battles = []
    for save_file in save_files:
        try:
            with open(save_file) as f:
                battle_data = f.readlines()
                for battle in battle_data:
                    battles.append(battle)
        except Exception as e:
            logger.warning(f"Failed to load {save_file}: {e}")
    
    if not battles:
        logger.warning("No valid battles loaded")
        return None
    
    logger.info(f"Loaded {len(battles)} battles")
    return StsBattleFromSavesEnvironment(battles)


def train_on_savefiles(savefile_dir: Path,
                       num_iterations: int = 50,
                       num_episodes: int = 32,
                       device: str = "cuda" if torch.cuda.is_available() else "cpu",
                       checkpoint: Optional[Path] = None):
    """Train AlphaZero on prerecorded battles from savefiles.
    
    Args:
        savefile_dir: Directory containing battle savefiles
        num_iterations: Number of training iterations
        num_episodes: Episodes per iteration
        device: Device to train on
    """
    logger.info("=" * 80)
    logger.info("AlphaZero Training on Savefiles")
    logger.info("=" * 80)
    
    # Create environment from savefiles
    env = create_savefile_environment(savefile_dir)
    if env is None:
        logger.error("Failed to create savefile environment")
        return
    
    # Create config
    config = TrainingConfig(
        # Training
        num_iterations=num_iterations,
        num_episodes_per_iteration=num_episodes,
        num_simulations_per_state=500,  # Reasonable for savefiles
        batch_size=32,
        updates_per_iteration=100,  # More training updates
        learning_rate=1e-3,
        weight_decay=1e-4,
        
        # Network - reasonable size for battle domain
        hidden_size=256,
        num_layers=3,  # Reduced from 16 to avoid vanishing gradients
        dropout=0.1,  # Lower dropout for better learning
        
        # MCTS
        c_puct=1.25,
        temperature=1.0,
        use_progressive_widening=True,
        
        # Data
        max_replay_buffer_size=100000,
        
        # Checkpointing
        checkpoint_dir=Path("./data/checkpoints/savefiles"),
        save_interval=10,
        
        # TensorBoard
        tb_log_dir=Path("./data/runs/savefiles"),
        tb_experiment_name="savefile_training",
        
        # Device
        device=device,
        
        # Evaluation
        eval_episodes=10,
        eval_interval=5,
        
        # Data source
        use_savefiles=True,
        savefile_dir=savefile_dir
    )
    
    logger.info(f"Configuration:")
    logger.info(f"  Iterations: {config.num_iterations}")
    logger.info(f"  Episodes/iteration: {config.num_episodes_per_iteration}")
    logger.info(f"  Simulations: {config.num_simulations_per_state}")
    logger.info(f"  Device: {device}")
    logger.info(f"  Savefiles: {savefile_dir}")
    
    # Create trainer
    trainer = AlphaZeroTrainer(config, env)
    
    # Try to recover from checkpoint
    checkpoint_dir = config.checkpoint_dir
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    
    # Use explicit checkpoint if provided, otherwise find latest
    checkpoint_to_load = checkpoint
    
    if checkpoint_to_load is None:
        # Find the latest checkpoint
        checkpoints = list(checkpoint_dir.glob("model_iteration_*.pth"))
        if checkpoints:
            # Sort by iteration number and get the latest
            checkpoint_to_load = sorted(checkpoints, key=lambda p: int(p.stem.split('_')[-1]))[-1]
    
    if checkpoint_to_load and checkpoint_to_load.exists():
        logger.info(f"Found checkpoint: {checkpoint_to_load}")
        logger.info(f"Resuming from checkpoint...")
        try:
            trainer.load_checkpoint(checkpoint_to_load)
            logger.info(f"Successfully loaded checkpoint from iteration {trainer.iteration}")
        except Exception as e:
            logger.warning(f"Could not load checkpoint: {e}")
            logger.info("Starting fresh training...")
    else:
        logger.info("No checkpoint found, starting fresh training...")
    
    # Start training
    try:
        trainer.train()
    except KeyboardInterrupt:
        logger.info("Training interrupted by user")
        trainer._save_checkpoint(trainer.iteration)
    except Exception as e:
        logger.error(f"Training failed: {e}", exc_info=True)
        raise
    
    logger.info("=" * 80)
    logger.info("Training completed!")
    logger.info("=" * 80)


def hyperparameter_search(savefile_dir: Path,
                         n_trials: int = 30,
                         device: str = "cuda" if torch.cuda.is_available() else "cpu"):
    """Run hyperparameter search on savefiles.
    
    Args:
        savefile_dir: Directory containing battle savefiles
        n_trials: Number of trials
        device: Device to train on
    """
    logger.info("=" * 80)
    logger.info("Hyperparameter Search on Savefiles")
    logger.info("=" * 80)
    
    # Create environment
    env = create_savefile_environment(savefile_dir)
    if env is None:
        logger.error("Failed to create savefile environment")
        return
    
    # Base config
    base_config = TrainingConfig(
        num_iterations=15,  # Short evaluation runs
        num_episodes_per_iteration=16,
        num_simulations_per_state=200,
        batch_size=32,
        updates_per_iteration=50,
        hidden_size=256,
        num_layers=3,
        checkpoint_dir=Path("./data/checkpoints/hparam_search"),
        tb_log_dir=Path("./data/runs/hparam_search"),
        device=device,
        use_savefiles=True,
        savefile_dir=savefile_dir
    )
    
    # Search space
    space = HyperparameterSpace(
        learning_rate=(1e-4, 5e-3),
        batch_size=(16, 64),
        dropout=(0.0, 0.3),
        hidden_size=(128, 512),
        num_layers=(2, 4),
        c_puct=(1.0, 1.5),
        num_simulations=(100, 500),
        temperature=(0.5, 1.5)
    )
    
    # Create tuner
    tuner = HyperparameterTuner(space, base_config, n_trials=n_trials)
    
    # Run optimization
    try:
        best_trial = tuner.optimize()
        
        logger.info(f"\nBest trial: {best_trial.number}")
        logger.info(f"Value: {best_trial.value:.4f}")
        logger.info("Best hyperparameters:")
        for key, value in best_trial.params.items():
            logger.info(f"  {key}: {value}")
        
        # Save results
        tuner.save_study(Path("./hparam_search_results.db"))
    
    except Exception as e:
        logger.error(f"Hyperparameter search failed: {e}", exc_info=True)
        raise


def curriculum_training(savefile_dir: Path,
                       device: str = "cuda" if torch.cuda.is_available() else "cpu"):
    """Progressive curriculum training starting with easy savefiles.
    
    Args:
        savefile_dir: Directory containing battle savefiles
        device: Device to train on
    """
    logger.info("=" * 80)
    logger.info("Curriculum Training on Savefiles")
    logger.info("=" * 80)
    
    # Load all savefiles
    save_files = list(savefile_dir.glob("*.json"))
    if not save_files:
        logger.error(f"No savefiles found in {savefile_dir}")
        return
    
    logger.info(f"Found {len(save_files)} savefiles")
    
    # Sort by name (name convetions: battle_logs_Ai where i is ascention level)
    save_files = sorted(save_files)
    
    # Progressive curriculum: start with 25%, 50%, 75%, 100%
    batch_sizes = [
        max(1, len(save_files) // 4),
        max(1, len(save_files) // 2),
        max(1, (3 * len(save_files)) // 4),
        len(save_files)
    ]
    
    checkpoint_path = None
    
    for stage, batch_size in enumerate(batch_sizes, 1):
        logger.info(f"\n=== Curriculum Stage {stage}: {batch_size}/{len(save_files)} savefiles ===")
        
        # Select subset
        selected_files = save_files[:batch_size]
        
        # Load battles
        battles = []
        for save_file in selected_files:
            try:
                with open(save_file) as f:
                    battles.append(json.load(f))
            except Exception as e:
                logger.warning(f"Failed to load {save_file}: {e}")
        
        # Create environment
        env = StsBattleFromSavesEnvironment(battles)
        
        # Create config
        config = TrainingConfig(
            num_iterations=20,
            num_episodes_per_iteration=32,
            num_simulations_per_state=500,
            batch_size=32,
            updates_per_iteration=100,
            learning_rate=1e-3,
            hidden_size=256,
            num_layers=3,
            dropout=0.1,
            checkpoint_dir=Path(f"./data/checkpoints/curriculum_stage{stage}"),
            tb_log_dir=Path("./data/runs/curriculum"),
            tb_experiment_name=f"stage_{stage}",
            device=device,
            use_savefiles=True,
            savefile_dir=savefile_dir
        )
        
        # Create trainer
        trainer = AlphaZeroTrainer(config, env)
        
        # Load previous checkpoint if available
        if checkpoint_path:
            try:
                checkpoint = torch.load(checkpoint_path)
                trainer.network.load_state_dict(checkpoint['model_state_dict'])
                logger.info(f"Loaded checkpoint from {checkpoint_path}")
            except Exception as e:
                logger.warning(f"Could not load checkpoint: {e}")
        
        # Train
        trainer.train()
        
        # Save best checkpoint
        checkpoint_path = config.checkpoint_dir / f"model_iteration_{trainer.iteration}.pth"
        logger.info(f"Saved stage {stage} checkpoint to {checkpoint_path}")
    
    logger.info("=" * 80)
    logger.info("Curriculum training completed!")
    logger.info("=" * 80)


def main():
    """Main entry point."""
    import argparse
    
    parser = argparse.ArgumentParser(description="AlphaZero training script")
    parser.add_argument('--mode', default='train',
                       choices=['train', 'tune', 'curriculum'],
                       help='Training mode')
    parser.add_argument('--savefiles', type=Path, default=Path("../../resources/record_battles/"),
                       help='Directory containing battle savefiles')
    parser.add_argument('--iterations', type=int, default=2500,
                       help='Number of training iterations')
    parser.add_argument('--episodes', type=int, default=64,
                       help='Episodes per iteration')
    parser.add_argument('--trials', type=int, default=300,
                       help='Hyperparameter search trials')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu',
                       help='Device to train on')
    parser.add_argument('--checkpoint', type=Path, default=None,
                       help='Checkpoint to load and resume from')
    
    args = parser.parse_args()
    
    if args.mode == 'train':
        train_on_savefiles(args.savefiles, args.iterations, args.episodes, args.device, args.checkpoint)
    elif args.mode == 'tune':
        hyperparameter_search(args.savefiles, args.trials, args.device)
    elif args.mode == 'curriculum':
        curriculum_training(args.savefiles, args.device)


if __name__ == "__main__":
    main()
