"""
AlphaZero Training Loop for Slay the Spire

Handles:
- Self-play data generation with MCTS
- Network training with policy and value losses
- Support for both battle-only and full game training
- Logging and evaluation
"""

import logging
import random
import time
from typing import List, Tuple, Dict, Optional
from dataclasses import dataclass
from pathlib import Path
from collections import deque

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

import stsrl.slaythespire as sts
from stsrl.environments.battle_env import StsBattleEnvironment, StsBattleFromSavesEnvironment
from stsrl.game_encoding import StsEncodings
from stsrl.mcts.alpha_zero_mcts import AlphaZeroMCTS, MCTSConfig
from stsrl.models.alpha_zero_value_network import BattleValueNetwork

logger = logging.getLogger(__name__)


@dataclass
class TrainingConfig:
    """Configuration for training loop."""
    # Training parameters
    num_iterations: int = 100
    num_episodes_per_iteration: int = 32
    num_simulations_per_state: int = 1000
    batch_size: int = 32
    updates_per_iteration: int = 100
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    
    # Network parameters
    hidden_size: int = 512
    num_layers: int = 4
    dropout: float = 0.2
    
    # MCTS parameters
    c_puct: float = 1.25
    temperature: float = 1.0
    use_progressive_widening: bool = True
    
    # Data parameters
    max_replay_buffer_size: int = 100000
    replay_buffer_sample_ratio: float = 0.8
    
    # Checkpointing
    checkpoint_dir: Path = Path("./checkpoints")
    save_interval: int = 5
    
    # Device
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    
    # Evaluation
    eval_episodes: int = 10
    eval_interval: int = 5


@dataclass
class TrajectoryStep:
    """Single step in a trajectory."""
    state: np.ndarray
    policy: np.ndarray
    action: int
    value_target: float


class AlphaZeroTrainer:
    """Trainer for AlphaZero agents."""
    
    def __init__(self, config: TrainingConfig, env: Optional[StsBattleEnvironment] = None):
        """
        Initialize trainer.
        
        Args:
            config: Training configuration
            env: Battle environment (created if None)
        """
        self.config = config
        self.config.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        self.env = env or StsBattleEnvironment()
        
        # Get state and action dimensions
        obs, _ = self.env.reset()
        state_dim = obs["observations"].shape[0]
        action_dim = StsEncodings.encodingInstance.battle_action_space_size
        
        logger.info(f"State dimension: {state_dim}, Action dimension: {action_dim}")
        
        # Initialize network and optimizer
        self.network = BattleValueNetwork(
            input_size=state_dim,
            num_actions=action_dim,
            hidden_size=config.hidden_size,
            num_layers=config.num_layers,
            dropout=config.dropout,
            device=config.device
        )
        
        self.optimizer = torch.optim.Adam(
            self.network.parameters(),
            lr=config.learning_rate,
            weight_decay=config.weight_decay
        )
        
        self.mcts_config = MCTSConfig(
            num_simulations=config.num_simulations_per_state,
            c_puct=config.c_puct,
            temperature=config.temperature,
            use_progressive_widening=config.use_progressive_widening,
            seed=random.randint(0, 10000)
        )
        
        self.mcts = AlphaZeroMCTS(self.network, self.mcts_config)
        
        # Replay buffer
        self.replay_buffer: deque = deque(maxlen=config.max_replay_buffer_size)
        
        # Training stats
        self.iteration = 0
        self.total_steps = 0
        self.training_stats = {
            'policy_loss': [],
            'value_loss': [],
            'total_loss': [],
            'win_rate': [],
            'avg_episode_length': [],
        }
        
        logger.info(f"Initialized AlphaZeroTrainer with device={config.device}")
    
    def train(self):
        """Main training loop."""
        logger.info(f"Starting training for {self.config.num_iterations} iterations")
        
        for iteration in range(self.iteration, self.config.num_iterations):
            self.iteration = iteration
            
            # 1. Self-play data generation
            logger.info(f"\n=== Iteration {iteration + 1}/{self.config.num_iterations} ===")
            logger.info("Generating self-play data...")
            
            episode_data = self._generate_self_play_data()
            
            # Add to replay buffer
            for trajectory in episode_data:
                self.replay_buffer.extend(trajectory)
            
            logger.info(f"Generated {len(episode_data)} episodes, buffer size: {len(self.replay_buffer)}")
            
            # 2. Train network
            logger.info("Training network...")
            train_stats = self._train_network()
            
            # Log statistics
            self.training_stats['policy_loss'].append(train_stats['policy_loss'])
            self.training_stats['value_loss'].append(train_stats['value_loss'])
            self.training_stats['total_loss'].append(train_stats['total_loss'])
            
            logger.info(
                f"Training: policy_loss={train_stats['policy_loss']:.4f}, "
                f"value_loss={train_stats['value_loss']:.4f}, "
                f"total_loss={train_stats['total_loss']:.4f}"
            )
            
            # 3. Evaluation
            if (iteration + 1) % self.config.eval_interval == 0:
                logger.info("Evaluating...")
                eval_stats = self._evaluate()
                self.training_stats['win_rate'].append(eval_stats['win_rate'])
                self.training_stats['avg_episode_length'].append(eval_stats['avg_length'])
                
                logger.info(
                    f"Evaluation: win_rate={eval_stats['win_rate']:.2%}, "
                    f"avg_length={eval_stats['avg_length']:.1f}"
                )
            
            # 4. Checkpointing
            if (iteration + 1) % self.config.save_interval == 0:
                self._save_checkpoint(iteration)
    
    def _generate_self_play_data(self) -> List[List[TrajectoryStep]]:
        """Generate self-play episodes using MCTS."""
        episode_trajectories = []
        episode_stats = {
            'lengths': [],
            'wins': 0,
            'losses': 0,
            'avg_episode_value': 0.0
        }
        
        for ep_idx in range(self.config.num_episodes_per_iteration):
            trajectory = self._play_episode()
            episode_trajectories.append(trajectory)
            
            episode_stats['lengths'].append(len(trajectory))
            
            # Track wins/losses from final value
            if trajectory:
                final_value = trajectory[-1].value_target
                if final_value > 0.5:
                    episode_stats['wins'] += 1
                else:
                    episode_stats['losses'] += 1
                episode_stats['avg_episode_value'] += final_value / self.config.num_episodes_per_iteration
            
            if (ep_idx + 1) % max(1, self.config.num_episodes_per_iteration // 5) == 0:
                logger.debug(
                    f"Episode {ep_idx + 1}/{self.config.num_episodes_per_iteration}, "
                    f"length={len(trajectory)}"
                )
        
        logger.info(
            f"Self-play stats: "
            f"wins={episode_stats['wins']}, losses={episode_stats['losses']}, "
            f"avg_length={np.mean(episode_stats['lengths']):.1f}"
        )
        
        return episode_trajectories
    
    def _play_episode(self) -> List[TrajectoryStep]:
        """Play one episode using MCTS."""
        obs, info = self.env.reset()
        trajectory = []
        step_count = 0
        
        while True:
            # Extract state and get legal actions
            state = obs["observations"]
            action_mask = obs["action_mask"]
            legal_actions = info["legal_actions"]
            
            if not legal_actions:
                break
            
            # Run MCTS
            bc = self.env.bc
            policy, root = self.mcts.search(bc, self.config.num_simulations_per_state)
            
            # Sample action with temperature
            action_idx = self._sample_action(policy, action_mask, self.config.temperature)
            
            # Store trajectory step
            step = TrajectoryStep(
                state=state.copy(),
                policy=policy.copy(),
                action=action_idx,
                value_target=0.0  # Will be filled in after episode ends
            )
            trajectory.append(step)
            
            # Execute action
            obs, reward, terminated, truncated, info = self.env.step(action_idx)
            step_count += 1
            
            # Update MCTS root for next state
            action = StsEncodings.decode_battle_action(action_idx)
            if root and action in root.children:
                self.mcts.root = root.children[action]
            else:
                self.mcts.root = None
            
            if terminated or truncated:
                # Episode finished - compute final reward
                final_reward = reward
                
                # Fill in value targets (simple bootstrapping)
                for step in trajectory:
                    step.value_target = final_reward
                    final_reward *= 0.99  # Discount
                
                break
        
        logger.debug(f"Episode finished: length={step_count}")
        return trajectory
    
    def _sample_action(self, policy: np.ndarray, action_mask: np.ndarray, temperature: float) -> int:
        """Sample action from policy with temperature."""
        # Apply mask
        masked_policy = policy * action_mask
        masked_policy = masked_policy / (masked_policy.sum() + 1e-8)
        
        if temperature == 0:
            return np.argmax(masked_policy)
        
        # Apply temperature
        masked_policy = masked_policy ** (1.0 / temperature)
        masked_policy = masked_policy / (masked_policy.sum() + 1e-8)
        
        return np.random.choice(len(masked_policy), p=masked_policy)
    
    def _train_network(self) -> Dict[str, float]:
        """Train network on replay buffer."""
        if len(self.replay_buffer) < self.config.batch_size:
            logger.warning("Replay buffer too small for training")
            return {'policy_loss': 0.0, 'value_loss': 0.0, 'total_loss': 0.0}
        
        total_policy_loss = 0.0
        total_value_loss = 0.0
        total_loss = 0.0
        num_updates = 0
        
        for update_idx in range(self.config.updates_per_iteration):
            # Sample batch
            batch = random.sample(self.replay_buffer, self.config.batch_size)
            
            states = np.array([step.state for step in batch])
            target_policies = np.array([step.policy for step in batch])
            target_values = np.array([step.value_target for step in batch])
            
            # Convert to tensors
            states_tensor = torch.FloatTensor(states).to(self.config.device)
            target_policies_tensor = torch.FloatTensor(target_policies).to(self.config.device)
            target_values_tensor = torch.FloatTensor(target_values).to(self.config.device)
            
            # Forward pass
            policy_pred, value_pred = self.network(states_tensor)
            
            # Compute losses
            policy_loss = F.kl_div(
                torch.log(policy_pred + 1e-8),
                target_policies_tensor,
                reduction='batchmean'
            )
            
            value_loss = F.mse_loss(value_pred, target_values_tensor)
            
            total_loss = policy_loss + value_loss
            
            # Optimize
            self.optimizer.zero_grad()
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.network.parameters(), 1.0)
            self.optimizer.step()
            
            total_policy_loss += policy_loss.item()
            total_value_loss += value_loss.item()
            total_loss += total_loss.item()
            num_updates += 1
        
        avg_policy_loss = total_policy_loss / max(num_updates, 1)
        avg_value_loss = total_value_loss / max(num_updates, 1)
        avg_total_loss = total_loss / max(num_updates, 1)
        
        return {
            'policy_loss': avg_policy_loss,
            'value_loss': avg_value_loss,
            'total_loss': avg_total_loss
        }
    
    def _evaluate(self) -> Dict[str, float]:
        """Evaluate the current model."""
        wins = 0
        episode_lengths = []
        
        for _ in range(self.config.eval_episodes):
            obs, info = self.env.reset()
            episode_length = 0
            
            while True:
                state = obs["observations"]
                action_mask = obs["action_mask"]
                
                # Greedy action selection
                bc = self.env.bc
                policy, _ = self.mcts.search(bc, self.config.num_simulations_per_state // 2)
                
                action_idx = np.argmax(policy * action_mask)
                action = StsEncodings.decode_battle_action(action_idx)
                
                obs, reward, terminated, truncated, info = self.env.step(action)
                episode_length += 1
                
                if terminated or truncated:
                    if reward > 0:
                        wins += 1
                    break
            
            episode_lengths.append(episode_length)
        
        win_rate = wins / self.config.eval_episodes
        avg_length = np.mean(episode_lengths)
        
        return {
            'win_rate': win_rate,
            'avg_length': avg_length
        }
    
    def _save_checkpoint(self, iteration: int):
        """Save model checkpoint."""
        checkpoint_path = self.config.checkpoint_dir / f"model_iteration_{iteration}.pth"
        
        torch.save({
            'iteration': iteration,
            'model_state_dict': self.network.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'config': self.config,
            'training_stats': self.training_stats,
        }, checkpoint_path)
        
        logger.info(f"Saved checkpoint: {checkpoint_path}")
    
    def load_checkpoint(self, checkpoint_path: Path):
        """Load model from checkpoint."""
        checkpoint = torch.load(checkpoint_path, map_location=self.config.device)
        
        self.network.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.iteration = checkpoint['iteration']
        self.training_stats = checkpoint.get('training_stats', {})
        
        logger.info(f"Loaded checkpoint from {checkpoint_path}")
