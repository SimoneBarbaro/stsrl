#!/usr/bin/env python3
"""
Quick example of using AlphaZero MCTS agent.

This script demonstrates:
1. Creating and training an AlphaZero agent
2. Evaluating on battles
3. Comparing with other agents
"""

import logging
import sys
from pathlib import Path

import torch

from stsrl.environments.battle_env import StsBattleEnvironment
from stsrl.trainer.alpha_zero_trainer import AlphaZeroTrainer, TrainingConfig
from stsrl.models.alpha_zero_value_network import BattleValueNetwork
from stsrl.agents.alpha_zero_agent import AlphaZeroBattleAgent
from stsrl.evaluation.alpha_zero_evaluation import BattleEvaluator, AgentComparison
from stsrl.game_encoding import StsEncodings

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)

logger = logging.getLogger(__name__)


def example_quick_training():
    """Quick training example."""
    logger.info("=" * 80)
    logger.info("Example: Quick Training")
    logger.info("=" * 80)
    
    config = TrainingConfig(
        num_iterations=5,  # Very small for demo
        num_episodes_per_iteration=4,
        num_simulations_per_state=100,
        batch_size=16,
        updates_per_iteration=10,
        checkpoint_dir=Path("./demo_checkpoints"),
        eval_episodes=5,
        device="cuda" if torch.cuda.is_available() else "cpu"
    )
    
    logger.info(f"Configuration: {config}")
    
    env = StsBattleEnvironment()
    trainer = AlphaZeroTrainer(config, env)
    
    logger.info("Starting training...")
    trainer.train()
    
    logger.info("Training complete!")
    return trainer


def example_inference():
    """Example of inference with trained agent."""
    logger.info("=" * 80)
    logger.info("Example: Inference")
    logger.info("=" * 80)
    
    # Create network
    obs_size = 256
    action_size = StsEncodings.encodingInstance.battle_action_space_size
    
    network = BattleValueNetwork(
        input_size=obs_size,
        num_actions=action_size,
        hidden_size=256,
        num_layers=3,
        device="cuda" if torch.cuda.is_available() else "cpu"
    )
    
    logger.info(f"Created network with {action_size} actions")
    
    # Create agent
    agent = AlphaZeroBattleAgent(network, num_simulations=500)
    logger.info("Created AlphaZero agent")
    
    # Play a few battles
    env = StsBattleEnvironment()
    wins = 0
    
    for episode in range(3):
        obs, _ = env.reset()
        
        while True:
            action = agent.get_action(env.bc, greedy=True)
            obs, reward, done, _, _ = env.step(action)
            
            if done:
                if env.bc.outcome == __import__('stsrl.slaythespire', fromlist=['BattleOutcome']).BattleOutcome.PLAYER_VICTORY:
                    wins += 1
                    logger.info(f"Episode {episode + 1}: WIN")
                else:
                    logger.info(f"Episode {episode + 1}: LOSS")
                break
    
    logger.info(f"Win rate: {wins}/3")


def example_evaluation():
    """Example of agent evaluation."""
    logger.info("=" * 80)
    logger.info("Example: Evaluation")
    logger.info("=" * 80)
    
    # Create network
    network = BattleValueNetwork(
        input_size=256,
        num_actions=StsEncodings.encodingInstance.battle_action_space_size,
        hidden_size=256,
        num_layers=3,
        device="cuda" if torch.cuda.is_available() else "cpu"
    )
    
    agent = AlphaZeroBattleAgent(network, num_simulations=500)
    
    # Evaluate
    env = StsBattleEnvironment()
    evaluator = BattleEvaluator(env)
    
    logger.info("Evaluating agent on 10 battles...")
    results = evaluator.evaluate(agent, num_episodes=10, greedy=True)
    print(results)


def main():
    """Run examples."""
    import argparse
    
    parser = argparse.ArgumentParser(description="AlphaZero examples")
    parser.add_argument(
        'example',
        choices=['training', 'inference', 'evaluation'],
        help='Which example to run'
    )
    
    args = parser.parse_args()
    
    if args.example == 'training':
        example_quick_training()
    elif args.example == 'inference':
        example_inference()
    elif args.example == 'evaluation':
        example_evaluation()
    
    logger.info("Done!")


if __name__ == '__main__':
    main()
