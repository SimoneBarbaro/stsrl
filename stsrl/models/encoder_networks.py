"""AlphaZero networks using custom game embeddings for feature learning"""
import torch
import torch.nn as nn
from stsrl.models.game_embeddings import BattleEmbeddingModule, GameEmbeddingModule


class BattleEncoderNetwork(nn.Module):
    """Battle-specific value network using BattleEmbeddingModule for feature extraction.
    
    Architecture:
        Input → BattleEmbeddingModule → Trunk (FC layers) → Policy & Value Heads
    
    Args:
        num_actions: Number of possible actions
        hidden_size: Size of trunk layers (default: 256)
        num_trunk_layers: Number of trunk fully-connected layers (default: 2)
        dropout: Dropout probability (default: 0.2)
        device: Device to place model on (default: 'cpu')
    """
    
    def __init__(
        self,
        num_actions: int,
        hidden_size: int = 256,
        num_trunk_layers: int = 2,
        dropout: float = 0.2,
        device: str = 'cpu'
    ):
        super().__init__()
        self.device = device
        self.num_actions = num_actions
        
        # Feature embedding using custom battle encoding
        self.embedding = BattleEmbeddingModule()
        embedding_size = self.embedding.embedding_size
        
        # Trunk: shared representation layers
        trunk_layers = []
        in_features = embedding_size
        
        for i in range(num_trunk_layers):
            trunk_layers.append(nn.Linear(in_features, hidden_size))
            trunk_layers.append(nn.LayerNorm(hidden_size))
            trunk_layers.append(nn.ReLU())
            trunk_layers.append(nn.Dropout(dropout))
            in_features = hidden_size
        
        self.trunk = nn.Sequential(*trunk_layers)
        
        # Policy head: outputs action logits
        self.policy_head = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, num_actions)
        )
        
        # Value head: outputs scalar value estimate
        self.value_head = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, 1),
            nn.Tanh()
        )
        
        self.to(device)
    
    def forward(self, battle_state: torch.Tensor):
        """Forward pass through the network.
        
        Args:
            battle_state: Battle encoding tensor of shape (batch_size, embedding_size)
        
        Returns:
            policy: Action probabilities of shape (batch_size, num_actions)
            value: Value estimates of shape (batch_size,)
        """
        # Extract features using embedding module
        embedded = self.embedding(battle_state)
        
        # Pass through shared trunk
        trunk_out = self.trunk(embedded)
        
        # Generate policy and value outputs
        policy_logits = self.policy_head(trunk_out)
        policy = torch.nn.functional.softmax(policy_logits, dim=-1)
        
        value = self.value_head(trunk_out).squeeze(-1)
        
        return policy, value


class GameEncoderNetwork(nn.Module):
    """Game-state value network using GameEmbeddingModule for feature extraction.
    
    Architecture:
        Input → GameEmbeddingModule → Trunk (FC layers) → Policy & Value Heads
    
    Designed for full game state encoding (larger input than BattleEncoderNetwork).
    
    Args:
        num_actions: Number of possible actions
        hidden_size: Size of trunk layers (default: 512)
        num_trunk_layers: Number of trunk fully-connected layers (default: 3)
        dropout: Dropout probability (default: 0.2)
        device: Device to place model on (default: 'cpu')
    """
    
    def __init__(
        self,
        num_actions: int,
        hidden_size: int = 512,
        num_trunk_layers: int = 3,
        dropout: float = 0.2,
        device: str = 'cpu'
    ):
        super().__init__()
        self.device = device
        self.num_actions = num_actions
        
        # Feature embedding using custom game encoding
        self.embedding = GameEmbeddingModule()
        embedding_size = self.embedding.embedding_size
        
        # Trunk: shared representation layers
        trunk_layers = []
        in_features = embedding_size
        
        for i in range(num_trunk_layers):
            trunk_layers.append(nn.Linear(in_features, hidden_size))
            trunk_layers.append(nn.LayerNorm(hidden_size))
            trunk_layers.append(nn.ReLU())
            trunk_layers.append(nn.Dropout(dropout))
            in_features = hidden_size
        
        self.trunk = nn.Sequential(*trunk_layers)
        
        # Policy head: outputs action logits
        self.policy_head = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, num_actions)
        )
        
        # Value head: outputs scalar value estimate
        self.value_head = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, 1),
            nn.Tanh()
        )
        
        self.to(device)
    
    def forward(self, game_state: torch.Tensor):
        """Forward pass through the network.
        
        Args:
            game_state: Game encoding tensor of shape (batch_size, encoding_size)
        
        Returns:
            policy: Action probabilities of shape (batch_size, num_actions)
            value: Value estimates of shape (batch_size,)
        """
        # Extract features using embedding module
        embedded = self.embedding(game_state)
        
        # Pass through shared trunk
        trunk_out = self.trunk(embedded)
        
        # Generate policy and value outputs
        policy_logits = self.policy_head(trunk_out)
        policy = torch.nn.functional.softmax(policy_logits, dim=-1)
        
        value = self.value_head(trunk_out).squeeze(-1)
        
        return policy, value
