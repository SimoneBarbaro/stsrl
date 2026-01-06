"""
Behavioral Cloning for Imitation Learning.

This module implements supervised learning from game logs to bootstrap
a policy that can then be fine-tuned with RL.
"""

import json
import torch
import torch.nn as nn
import torch.optim as optim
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
    
    def __init__(self, state_dict: Dict, action_idx: int):
        """
        Args:
            state_dict: Encoded game state from JSON
            action_idx: Index of executed action (0 to num_actions-1)
        """
        state_str = json.dumps(state_dict)
        gc = sts.GameContext()
        gc.init_from_json(state_str)
        bc = sts.BattleContext()
        bc.init_from_json(gc, state_str)
        self.state = StsEncodings.encode_battle(gc, bc)
        self.action = action_idx
    
    @staticmethod
    def from_log_entry(state_dict: Dict, action_idx: int) -> 'GameStateActionPair':
        """Create from log entry."""
        return GameStateActionPair(state_dict, action_idx)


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
        
        layers = []
        prev_size = state_dim
        
        for hidden_size in hidden_sizes:
            layers.append(nn.Linear(prev_size, hidden_size))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(0.1))
            prev_size = hidden_size
        
        layers.append(nn.Linear(prev_size, action_dim))
        
        self.net = nn.Sequential(*layers)
    
    def forward(self, state: torch.Tensor) -> torch.Tensor:
        """
        Args:
            state: Batch of states [batch_size, state_dim]
        
        Returns:
            Action logits [batch_size, action_dim]
        """
        return self.net(state)
    
    def get_action_probabilities(self, state: torch.Tensor) -> torch.Tensor:
        """Get softmax probabilities for actions."""
        # Move state to same device as model
        state = state.to(next(self.parameters()).device)
        logits = self.forward(state)
        return torch.softmax(logits, dim=-1)
    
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
    """Trainer for behavioral cloning."""
    
    def __init__(self, policy: BehavioralCloningPolicy, 
                 learning_rate: float = 1e-3,
                 device: str = 'cuda' if torch.cuda.is_available() else 'cpu'):
        """
        Args:
            policy: BehavioralCloningPolicy network
            learning_rate: Learning rate for optimizer
            device: 'cuda' or 'cpu'
        """
        self.policy = policy.to(device)
        self.device = device
        
        self.optimizer = optim.Adam(policy.parameters(), lr=learning_rate)
        self.criterion = nn.CrossEntropyLoss()
        self.learning_rate = learning_rate
        
        self.metrics = {
            'loss': [],
            'accuracy': [],
            'learning_rate': []
        }
    
    def train_epoch(self, dataloader: DataLoader) -> Dict[str, float]:
        """Train for one epoch."""
        self.policy.train()
        
        total_loss = 0.0
        total_correct = 0
        total_samples = 0
        
        for states, actions in dataloader:
            states = states.to(self.device)
            actions = actions.to(self.device)
            
            # Forward pass
            logits = self.policy(states)
            loss = self.criterion(logits, actions)
            
            # Backward pass
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            
            # Metrics
            total_loss += loss.item() * len(actions)
            
            predictions = logits.argmax(dim=1)
            total_correct += (predictions == actions).sum().item()
            total_samples += len(actions)
        
        epoch_loss = total_loss / total_samples
        epoch_accuracy = total_correct / total_samples
        
        self.metrics['loss'].append(epoch_loss)
        self.metrics['accuracy'].append(epoch_accuracy)
        self.metrics['learning_rate'].append(self.learning_rate)
        
        return {
            'loss': epoch_loss,
            'accuracy': epoch_accuracy
        }
    
    def train(self, train_loader: DataLoader, 
              val_loader: Optional[DataLoader] = None,
              num_epochs: int = 100,
              patience: int = 10) -> Dict:
        """Train with early stopping."""
        
        best_val_loss = float('inf')
        patience_counter = 0
        
        for epoch in tqdm(range(num_epochs), desc="Training"):
            train_metrics = self.train_epoch(train_loader)
            
            if val_loader is not None:
                val_metrics = self.evaluate(val_loader)
                
                if val_metrics['loss'] < best_val_loss:
                    best_val_loss = val_metrics['loss']
                    patience_counter = 0
                else:
                    patience_counter += 1
                
                if patience_counter >= patience:
                    logger.info(f"Early stopping at epoch {epoch}")
                    break
                
                logger.info(
                    f"Epoch {epoch}: "
                    f"train_loss={train_metrics['loss']:.4f}, "
                    f"train_acc={train_metrics['accuracy']:.4f}, "
                    f"val_loss={val_metrics['loss']:.4f}, "
                    f"val_acc={val_metrics['accuracy']:.4f}"
                )
            else:
                logger.info(
                    f"Epoch {epoch}: "
                    f"loss={train_metrics['loss']:.4f}, "
                    f"accuracy={train_metrics['accuracy']:.4f}"
                )
        
        return {
            'metrics': self.metrics,
            'final_train_loss': train_metrics['loss'],
            'final_train_accuracy': train_metrics['accuracy']
        }
    
    def evaluate(self, dataloader: DataLoader) -> Dict[str, float]:
        """Evaluate on validation set."""
        self.policy.eval()
        
        total_loss = 0.0
        total_correct = 0
        total_samples = 0
        
        with torch.no_grad():
            for states, actions in dataloader:
                states = states.to(self.device)
                actions = actions.to(self.device)
                
                logits = self.policy(states)
                loss = self.criterion(logits, actions)
                
                total_loss += loss.item() * len(actions)
                
                predictions = logits.argmax(dim=1)
                total_correct += (predictions == actions).sum().item()
                total_samples += len(actions)
        
        return {
            'loss': total_loss / total_samples,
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
                if "combat_state" not in line:
                    continue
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
                     train_ratio: float = 0.8) -> Tuple[List, List]:
        """Split into train and validation."""
        split_idx = max(1, int(len(pairs) * train_ratio))  # Ensure at least 1 item in training
        return pairs[:split_idx], pairs[split_idx:]
