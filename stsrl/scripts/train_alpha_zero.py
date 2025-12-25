"""
AlphaZero Training Script for Slay the Spire

Trains an AlphaZero agent to play Slay the Spire battles using MCTS + neural networks.

Usage:
    python -m stsrl.trainer.train_alpha_zero
"""

import logging
import sys
from pathlib import Path

import torch

from stsrl.trainer.alpha_zero_trainer import AlphaZeroTrainer, TrainingConfig
from stsrl.environments.battle_env import StsBattleEnvironment

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('training.log'),
        logging.StreamHandler(sys.stdout)
    ]
)

logger = logging.getLogger(__name__)


def main():
    """Main training function."""
    logger.info("=" * 80)
    logger.info("Starting AlphaZero Training for Slay the Spire")
    logger.info("=" * 80)
    
    # Configuration
    config = TrainingConfig(
        # Training loop
        num_iterations=100,
        num_episodes_per_iteration=32,
        num_simulations_per_state=1000,
        batch_size=32,
        updates_per_iteration=100,
        learning_rate=1e-3,
        weight_decay=1e-4,
        
        # Network
        hidden_size=512,
        num_layers=4,
        dropout=0.2,
        
        # MCTS
        c_puct=1.25,
        temperature=1.0,
        use_progressive_widening=True,
        
        # Data
        max_replay_buffer_size=100000,
        
        # Checkpointing
        checkpoint_dir=Path("./alpha_zero_checkpoints"),
        save_interval=5,
        
        # Evaluation
        eval_episodes=10,
        eval_interval=5,
        
        # Device
        device="cuda" if torch.cuda.is_available() else "cpu"
    )
    
    logger.info(f"Configuration: {config}")
    logger.info(f"Device: {config.device}")
    logger.info(f"CUDA available: {torch.cuda.is_available()}")
    
    # Create environment
    logger.info("Initializing battle environment...")
    env = StsBattleEnvironment()
    
    # Create trainer
    logger.info("Initializing trainer...")
    trainer = AlphaZeroTrainer(config, env)
    
    # Start training
    try:
        trainer.train()
    except KeyboardInterrupt:
        logger.info("Training interrupted by user")
        trainer._save_checkpoint(trainer.iteration)
    except Exception as e:
        logger.error(f"Training failed with error: {e}", exc_info=True)
        raise
    
    logger.info("=" * 80)
    logger.info("Training completed!")
    logger.info("=" * 80)


if __name__ == "__main__":
    main()
