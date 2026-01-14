"""
Behavioral Cloning for Imitation Learning.

This module implements supervised learning from game logs to bootstrap
a policy that can then be fine-tuned with RL.
"""

import json
import torch
import torch.nn as nn
import torch.optim as optim
from stsrl.models.game_embeddings import BattleEmbeddingModule
from stsrl.game_encoding import StsEncodings
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
from typing import List, Tuple, Dict, Optional
import logging
from tqdm import tqdm
import stsrl.slaythespire as sts


logger = logging.getLogger(__name__)


class GameStateActionPair:
    """Single state-action pair from game logs."""
    
    def __init__(self, state_dict: Dict, action_idx: int, seed: Optional[int] = None):
        """
        Args:
            state_dict: Encoded game state from JSON
            action_idx: Index of executed action (0 to num_actions-1)
            seed: Random seed for the game (extracted from state_dict if available)
        """
        self.state_str = json.dumps(state_dict)
        gc = sts.GameContext()
        gc.init_from_json(self.state_str)
        bc = sts.BattleContext()
        bc.init_from_json(gc, self.state_str)

        self.state = StsEncodings.encode_battle(gc, bc)
        self.action = action_idx
        # Extract seed from state dict if available
        self.seed = seed if seed is not None else state_dict.get('seed')
    def get_state_as_battle_context(self) -> sts.BattleContext:
        """Reconstruct BattleContext from state."""
        gc = sts.GameContext()
        gc.init_from_json(self.state_str)
        bc = sts.BattleContext()
        bc.init_from_json(gc, self.state_str)
        return bc
    @staticmethod
    def from_log_entry(state_dict: Dict, action_idx: int) -> 'GameStateActionPair':
        """Create from log entry."""
        seed = state_dict.get('seed')
        return GameStateActionPair(state_dict, action_idx, seed=seed)


class GameLogDataset(Dataset):
    """PyTorch Dataset for game logs."""
    
    def __init__(self, state_action_pairs: List[GameStateActionPair]):
        """
        Args:
            state_action_pairs: List of GameStateActionPair objects
        """
        self.pairs = state_action_pairs

    def __len__(self) -> int:
        return len(self.pairs)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        pair = self.pairs[idx]
        action = pair.action
        return torch.tensor(pair.state), action

class BehavioralCloningPolicy(nn.Module):
    """Neural network policy trained via behavioral cloning."""
    
    def __init__(self, state_dim: int, action_dim: int, 
                 hidden_sizes: List[int] = None):
        """
        Args:
            state_dim: Dimension of state representation
            action_dim: Number of possible actions
            hidden_sizes: List of hidden layer sizes
        """
        super().__init__()
        
        if hidden_sizes is None:
            hidden_sizes = [512, 256, 128]
        
        self.state_dim = state_dim
        self.action_dim = action_dim
        embedding = BattleEmbeddingModule()
        
        # Shared layers
        shared_layers = [embedding]
        prev_size = embedding.embedding_size
        
        for hidden_size in hidden_sizes:
            shared_layers.append(nn.Linear(prev_size, hidden_size))
            shared_layers.append(nn.ReLU())
            shared_layers.append(nn.Dropout(0.1))
            prev_size = hidden_size
        
        self.shared_net = nn.Sequential(*shared_layers)
        
        # Policy head
        self.policy_head = nn.Linear(prev_size, action_dim)
        
        # Value head
        self.value_head = nn.Linear(prev_size, 1)
    
    def forward(self, state: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            state: Batch of states [batch_size, state_dim]
        
        Returns:
            Tuple of (action logits, value estimates)
        """
        shared = self.shared_net(state)
        logits = self.policy_head(shared)
        values = self.value_head(shared).squeeze(-1)
        return logits, values
    
    def get_action_probabilities(self, state: torch.Tensor) -> torch.Tensor:
        """Get softmax probabilities for actions."""
        # Move state to same device as model
        state = state.to(next(self.parameters()).device)
        logits, _ = self.forward(state)
        return torch.softmax(logits, dim=-1)
    
    def get_value(self, state: torch.Tensor) -> torch.Tensor:
        """Get value estimate for state(s)."""
        state = state.to(next(self.parameters()).device)
        _, values = self.forward(state)
        return values
    
    def get_action(self, state: torch.Tensor, 
                  deterministic: bool = False) -> int:
        """Get single action from single state."""
        with torch.no_grad():
            if state.dim() == 1:
                state = state.unsqueeze(0)
            
            probs = self.get_action_probabilities(state)
            
            if deterministic:
                action = probs.argmax(dim=-1)[0].item()
            else:
                action = torch.multinomial(probs, 1)[0].item()
        
        return action


class BehavioralCloningTrainer:
    """Trainer for behavioral cloning with value function."""
    
    def __init__(self, policy: BehavioralCloningPolicy, 
                 learning_rate: float = 1e-3,
                 device: str = 'cuda' if torch.cuda.is_available() else 'cpu',
                 policy_loss_weight: float = 1.0,
                 value_loss_weight: float = 0.5):
        """
        Args:
            policy: BehavioralCloningPolicy network
            learning_rate: Learning rate for optimizer
            device: 'cuda' or 'cpu'
            policy_loss_weight: Weight for policy (action) loss
            value_loss_weight: Weight for value function loss
        """
        self.policy = policy.to(device)
        self.device = device
        
        self.optimizer = optim.Adam(policy.parameters(), lr=learning_rate)
        self.policy_criterion = nn.CrossEntropyLoss()
        self.value_criterion = nn.MSELoss()
        self.learning_rate = learning_rate
        self.policy_loss_weight = policy_loss_weight
        self.value_loss_weight = value_loss_weight
        
        self.metrics = {
            'policy_loss': [],
            'value_loss': [],
            'total_loss': [],
            'accuracy': [],
            'learning_rate': []
        }
    
    def train_epoch(self, dataloader: DataLoader, value_targets: Optional[torch.Tensor] = None) -> Dict[str, float]:
        """Train for one epoch.
        
        Args:
            dataloader: DataLoader with (states, actions) pairs
            value_targets: Optional tensor of value targets for each state
        
        Returns:
            Dictionary with epoch metrics
        """
        self.policy.train()
        
        total_policy_loss = 0.0
        total_value_loss = 0.0
        total_loss = 0.0
        total_correct = 0
        total_samples = 0
        
        for batch_idx, (states, actions) in enumerate(dataloader):
            states = states.to(self.device)
            actions = actions.to(self.device)
            
            # Forward pass
            logits, values = self.policy(states)
            
            # Policy (action) loss
            policy_loss = self.policy_criterion(logits, actions)
            
            # Value loss: use rewards derived from game outcomes or battle success
            # For now, use 0 as baseline if no targets provided
            if value_targets is not None:
                batch_value_targets = value_targets[total_samples:total_samples + len(actions)].to(self.device)
            else:
                batch_value_targets = torch.zeros_like(values)
            
            value_loss = self.value_criterion(values, batch_value_targets)
            
            # Combined loss
            total = self.policy_loss_weight * policy_loss + self.value_loss_weight * value_loss
            
            # Backward pass
            self.optimizer.zero_grad()
            total.backward()
            self.optimizer.step()
            
            # Metrics
            total_policy_loss += policy_loss.item() * len(actions)
            total_value_loss += value_loss.item() * len(actions)
            total_loss += total.item() * len(actions)
            
            predictions = logits.argmax(dim=1)
            total_correct += (predictions == actions).sum().item()
            total_samples += len(actions)
        
        epoch_policy_loss = total_policy_loss / total_samples
        epoch_value_loss = total_value_loss / total_samples
        epoch_loss = total_loss / total_samples
        epoch_accuracy = total_correct / total_samples
        
        self.metrics['policy_loss'].append(epoch_policy_loss)
        self.metrics['value_loss'].append(epoch_value_loss)
        self.metrics['total_loss'].append(epoch_loss)
        self.metrics['accuracy'].append(epoch_accuracy)
        self.metrics['learning_rate'].append(self.learning_rate)
        
        return {
            'policy_loss': epoch_policy_loss,
            'value_loss': epoch_value_loss,
            'total_loss': epoch_loss,
            'accuracy': epoch_accuracy
        }
    
    def train(self, train_loader: DataLoader, 
              val_loader: Optional[DataLoader] = None,
              num_epochs: int = 100,
              patience: int = 10,
              value_targets: Optional[torch.Tensor] = None) -> Dict:
        """Train with early stopping.
        
        Args:
            train_loader: Training data loader
            val_loader: Validation data loader
            num_epochs: Number of epochs to train
            patience: Early stopping patience
            value_targets: Optional value targets for training
        
        Returns:
            Dictionary with training results and metrics
        """
        
        best_val_loss = float('inf')
        patience_counter = 0
        
        for epoch in tqdm(range(num_epochs), desc="Training"):
            train_metrics = self.train_epoch(train_loader, value_targets)
            
            if val_loader is not None:
                val_metrics = self.evaluate(val_loader)
                
                if val_metrics['total_loss'] < best_val_loss:
                    best_val_loss = val_metrics['total_loss']
                    patience_counter = 0
                else:
                    patience_counter += 1
                
                if patience_counter >= patience:
                    logger.info(f"Early stopping at epoch {epoch}")
                    break
                
                logger.info(
                    f"Epoch {epoch}: "
                    f"train_policy_loss={train_metrics['policy_loss']:.4f}, "
                    f"train_value_loss={train_metrics['value_loss']:.4f}, "
                    f"train_acc={train_metrics['accuracy']:.4f}, "
                    f"val_policy_loss={val_metrics['policy_loss']:.4f}, "
                    f"val_value_loss={val_metrics['value_loss']:.4f}, "
                    f"val_acc={val_metrics['accuracy']:.4f}"
                )
            else:
                logger.info(
                    f"Epoch {epoch}: "
                    f"policy_loss={train_metrics['policy_loss']:.4f}, "
                    f"value_loss={train_metrics['value_loss']:.4f}, "
                    f"accuracy={train_metrics['accuracy']:.4f}"
                )
        
        return {
            'metrics': self.metrics,
            'final_train_policy_loss': train_metrics['policy_loss'],
            'final_train_value_loss': train_metrics['value_loss'],
            'final_train_accuracy': train_metrics['accuracy']
        }
    
    def evaluate(self, dataloader: DataLoader) -> Dict[str, float]:
        """Evaluate on validation set."""
        self.policy.eval()
        
        total_policy_loss = 0.0
        total_value_loss = 0.0
        total_loss = 0.0
        total_correct = 0
        total_samples = 0
        
        with torch.no_grad():
            for states, actions in dataloader:
                states = states.to(self.device)
                actions = actions.to(self.device)
                
                logits, values = self.policy(states)
                policy_loss = self.policy_criterion(logits, actions)
                value_loss = self.value_criterion(values, torch.zeros_like(values))
                total = self.policy_loss_weight * policy_loss + self.value_loss_weight * value_loss
                
                total_policy_loss += policy_loss.item() * len(actions)
                total_value_loss += value_loss.item() * len(actions)
                total_loss += total.item() * len(actions)
                
                predictions = logits.argmax(dim=1)
                total_correct += (predictions == actions).sum().item()
                total_samples += len(actions)
        
        return {
            'policy_loss': total_policy_loss / total_samples,
            'value_loss': total_value_loss / total_samples,
            'total_loss': total_loss / total_samples,
            'accuracy': total_correct / total_samples
        }


class GameLogLoader:
    """Load game logs from JSON files."""
    
    @staticmethod
    def load_from_json(log_file: Path) -> List[GameStateActionPair]:
        """
        Load state-action pairs from log file.
        
        Expected JSON format:
          {"state": {...}, "action_idx": 0},
          {"state": {...}, "action_idx": 2},
          ...
        """
        with open(log_file, 'r') as f:
            lines = f.readlines()
            #data = json.load(f)
        
        pairs = []
        for line in lines:
            try:
                entry = json.loads(line)
                if isinstance(entry, list):
                    for item in entry:
                        if 'state' in item and 'action_idx' in item:
                            pair = GameStateActionPair.from_log_entry(
                                state_dict=item['state'],
                                action_idx=item['action_idx']
                            )
                            pairs.append(pair)
                elif isinstance(entry, dict) and 'state' in entry and 'action_idx' in entry:
                    pair = GameStateActionPair.from_log_entry(
                        state_dict=entry['state'],
                        action_idx=entry['action_idx']
                    )
                    pairs.append(pair)
            except Exception as e:
                logger.error(f"Failed to load line {line} with error {e}", exc_info=e)
        
        return pairs
    
    @staticmethod
    def load_from_directory(log_dir: Path) -> List[GameStateActionPair]:
        """Load all JSON files from directory."""
        pairs = []
        for json_file in log_dir.glob('*.json'):
            pairs.extend(GameLogLoader.load_from_json(json_file))
        
        logger.info(f"Loaded {len(pairs)} state-action pairs from {log_dir}")
        return pairs
    
    @staticmethod
    def split_dataset(pairs: List[GameStateActionPair], 
                     train_ratio: float = 0.8,
                     split_by_seed: bool = True) -> Tuple[List, List]:
        """Split into train and validation.
        
        Args:
            pairs: List of state-action pairs
            train_ratio: Ratio for train split (0.0-1.0)
            split_by_seed: If True, split by unique game seeds (ensures validation on unseen seeds)
                          If False, split randomly by pairs
        
        Returns:
            Tuple of (train_pairs, val_pairs)
        """
        if split_by_seed:
            # Extract unique seeds and split by seed
            seeds_to_pairs = {}
            for pair in pairs:
                seed = pair.seed if pair.seed is not None else 'unknown'
                if seed not in seeds_to_pairs:
                    seeds_to_pairs[seed] = []
                seeds_to_pairs[seed].append(pair)
            
            # If only one unique seed (or all unknown), fall back to random split
            if len(seeds_to_pairs) <= 1:
                logger.warning(f"Only {len(seeds_to_pairs)} unique seed(s) found. Falling back to random split.")
                split_idx = max(1, int(len(pairs) * train_ratio))
                return pairs[:split_idx], pairs[split_idx:]
            
            # Sort seeds for reproducibility
            sorted_seeds = sorted(seeds_to_pairs.keys())
            
            # Split seeds
            split_idx = max(1, int(len(sorted_seeds) * train_ratio))
            train_seeds = sorted_seeds[:split_idx]
            val_seeds = sorted_seeds[split_idx:]
            
            # Collect pairs from each split
            train_pairs = []
            val_pairs = []
            for seed in train_seeds:
                train_pairs.extend(seeds_to_pairs[seed])
            for seed in val_seeds:
                val_pairs.extend(seeds_to_pairs[seed])
            
            logger.info(f"Split by seed: {len(train_seeds)} train seeds, {len(val_seeds)} val seeds")
            return train_pairs, val_pairs
        else:
            # Original random split by pairs
            split_idx = max(1, int(len(pairs) * train_ratio))  # Ensure at least 1 item in training
            return pairs[:split_idx], pairs[split_idx:]
