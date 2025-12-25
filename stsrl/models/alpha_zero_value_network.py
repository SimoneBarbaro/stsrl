"""
AlphaZero Value Network for Slay the Spire battle states.

The network outputs:
- Policy head: probability distribution over actions
- Value head: scalar value estimate of the state
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple
import logging

logger = logging.getLogger(__name__)


class BattleValueNetwork(nn.Module):
    """
    Neural network for MCTS guidance in Slay the Spire battles.
    
    Outputs:
    - policy: distribution over legal actions
    - value: value estimate of current state
    """
    
    def __init__(self, 
                 input_size: int,
                 num_actions: int,
                 hidden_size: int = 512,
                 num_layers: int = 4,
                 dropout: float = 0.2,
                 device: str = 'cpu'):
        """
        Initialize value network.
        
        Args:
            input_size: Dimension of state observation
            num_actions: Number of possible actions
            hidden_size: Hidden layer dimension
            num_layers: Number of hidden layers
            dropout: Dropout rate
            device: Device to run on ('cpu' or 'cuda')
        """
        super().__init__()
        
        self.input_size = input_size
        self.num_actions = num_actions
        self.hidden_size = hidden_size
        self.device_str = device
        
        # Build shared trunk
        layers = []
        layers.append(nn.Linear(input_size, hidden_size))
        layers.append(nn.ReLU())
        layers.append(nn.Dropout(dropout))
        
        for _ in range(num_layers - 1):
            layers.append(nn.Linear(hidden_size, hidden_size))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
        
        self.trunk = nn.Sequential(*layers)
        
        # Policy head
        self.policy_head = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size // 2, num_actions),
            nn.Softmax(dim=-1)
        )
        
        # Value head
        self.value_head = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size // 2, 1),
            nn.Tanh()
        )
        
        self.to(device)
        logger.info(
            f"Initialized BattleValueNetwork: "
            f"input={input_size}, actions={num_actions}, hidden={hidden_size}, "
            f"layers={num_layers}, device={device}"
        )
    
    def forward(self, state: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass.
        
        Args:
            state: Tensor of shape (batch_size, input_size)
        
        Returns:
            Tuple of (policy, value)
            - policy: (batch_size, num_actions)
            - value: (batch_size, 1)
        """
        # Ensure state is on correct device
        state = state.to(self.device_str)
        
        # Shared trunk
        features = self.trunk(state)
        
        # Policy and value outputs
        policy = self.policy_head(features)
        value = self.value_head(features)
        
        return policy, value.squeeze(-1)
    
    @property
    def device(self):
        """Get device."""
        return torch.device(self.device_str)
    
    def get_action_value(self, state: torch.Tensor, action_idx: int) -> torch.Tensor:
        """Get value for a specific action."""
        policy, value = self.forward(state)
        action_value = policy[:, action_idx] * value
        return action_value


class DualHeadValueNetwork(nn.Module):
    """
    Dual-head architecture for game and battle states.
    
    Can switch between game and battle encodings with shared trunk.
    """
    
    def __init__(self,
                 game_input_size: int,
                 battle_input_size: int,
                 num_game_actions: int,
                 num_battle_actions: int,
                 hidden_size: int = 512,
                 num_layers: int = 4,
                 dropout: float = 0.2,
                 device: str = 'cpu'):
        """Initialize dual-head network."""
        super().__init__()
        
        self.game_input_size = game_input_size
        self.battle_input_size = battle_input_size
        self.num_game_actions = num_game_actions
        self.num_battle_actions = num_battle_actions
        self.hidden_size = hidden_size
        self.device_str = device
        
        # Input projections
        self.game_projection = nn.Linear(game_input_size, hidden_size)
        self.battle_projection = nn.Linear(battle_input_size, hidden_size)
        
        # Shared trunk after projection
        trunk_layers = []
        trunk_layers.append(nn.ReLU())
        trunk_layers.append(nn.Dropout(dropout))
        
        for _ in range(num_layers - 1):
            trunk_layers.append(nn.Linear(hidden_size, hidden_size))
            trunk_layers.append(nn.ReLU())
            trunk_layers.append(nn.Dropout(dropout))
        
        self.trunk = nn.Sequential(*trunk_layers)
        
        # Game heads
        self.game_policy = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size // 2, num_game_actions),
            nn.Softmax(dim=-1)
        )
        
        self.game_value = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size // 2, 1),
            nn.Tanh()
        )
        
        # Battle heads
        self.battle_policy = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size // 2, num_battle_actions),
            nn.Softmax(dim=-1)
        )
        
        self.battle_value = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size // 2, 1),
            nn.Tanh()
        )
        
        self.to(device)
        logger.info(f"Initialized DualHeadValueNetwork on {device}")
    
    def forward_game(self, state: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass for game state."""
        state = state.to(self.device_str)
        features = self.game_projection(state)
        features = self.trunk(features)
        policy = self.game_policy(features)
        value = self.game_value(features).squeeze(-1)
        return policy, value
    
    def forward_battle(self, state: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass for battle state."""
        state = state.to(self.device_str)
        features = self.battle_projection(state)
        features = self.trunk(features)
        policy = self.battle_policy(features)
        value = self.battle_value(features).squeeze(-1)
        return policy, value
    
    @property
    def device(self):
        """Get device."""
        return torch.device(self.device_str)
