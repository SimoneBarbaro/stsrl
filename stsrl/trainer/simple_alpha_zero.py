"""
Simplified AlphaZero trainer for testing with simple environments.

This is a minimal version that works with basic Gymnasium environments,
removing dependencies on Slay the Spire specific code.
"""

import logging
import random
import numpy as np
import torch
import torch.nn.functional as F
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass
from pathlib import Path
from collections import deque
from copy import deepcopy

from stsrl.trainer.base_trainer import BaseTrainer

logger = logging.getLogger(__name__)


@dataclass
class SimpleTrajectoryStep:
    """Single step in a trajectory."""
    state: np.ndarray
    policy: np.ndarray
    action: int
    reward: float
    value_target: float


class SimpleValueNetwork(torch.nn.Module):
    """Simple neural network for value and policy."""
    
    def __init__(self, input_size: int, num_actions: int, hidden_size: int = 128):
        super().__init__()
        self.trunk = torch.nn.Sequential(
            torch.nn.Linear(input_size, hidden_size),
            torch.nn.ReLU(),
            torch.nn.Linear(hidden_size, hidden_size),
            torch.nn.ReLU(),
        )
        
        self.policy_head = torch.nn.Sequential(
            torch.nn.Linear(hidden_size, num_actions),
            torch.nn.Softmax(dim=-1)
        )
        
        self.value_head = torch.nn.Sequential(
            torch.nn.Linear(hidden_size, 1),
            torch.nn.Tanh()
        )
        
        self.num_actions = num_actions
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass returns (policy, value)."""
        features = self.trunk(x)
        policy = self.policy_head(features)
        value = self.value_head(features).squeeze(-1)
        
        # Validate outputs
        if torch.isnan(policy).any():
            print(f"WARNING: NaN in policy output. Replacing with uniform.")
            policy = torch.ones_like(policy) / self.num_actions
        if torch.isnan(value).any():
            print(f"WARNING: NaN in value output. Replacing with 0.")
            value = torch.zeros_like(value)
            
        return policy, value


class SimpleMCTSNode:
    """Simple MCTS node."""
    
    _counter = 0
    
    def __init__(self):
        self.node_id = SimpleMCTSNode._counter
        SimpleMCTSNode._counter += 1
        
        self.children: Dict[int, 'SimpleMCTSNode'] = {}
        self.parent: Optional['SimpleMCTSNode'] = None
        
        self.visit_count = 0
        self.value_sum = 0.0
        self.action_visits: Dict[int, int] = {}
        self.action_values: Dict[int, float] = {}
        
        self.policy_prior: Optional[np.ndarray] = None
        self.value_prior: Optional[float] = None
        self.depth = 0
    
    def get_policy_vector(self) -> np.ndarray:
        """Get normalized visit-count based policy."""
        num_actions = len(self.policy_prior) if self.policy_prior is not None else 1
        policy = np.zeros(num_actions)
        
        for action, visits in self.action_visits.items():
            if action < num_actions:
                policy[action] = visits
        
        if policy.sum() > 0:
            policy = policy / policy.sum()
        else:
            policy = np.ones(num_actions) / num_actions
        
        return policy


class SimpleAlphaZeroMCTS:
    """Simplified MCTS for basic environments."""
    
    def __init__(self, network: SimpleValueNetwork, num_simulations: int = 100, 
                 c_puct: float = 1.0):
        self.network = network
        self.num_simulations = num_simulations
        self.c_puct = c_puct  # Increased for better exploration
        self.root = None
        self.num_actions = network.num_actions
        # Get device from network parameters
        self.device = next(network.parameters()).device
    
    def search(self, env, state: np.ndarray) -> Tuple[np.ndarray, SimpleMCTSNode]:
        """Run MCTS search."""
        self.root = SimpleMCTSNode()
        self.num_actions = env.action_space.n
        
        # Initialize root with network
        self._init_node(self.root, state)
        
        # Run simulations
        for _ in range(self.num_simulations):
            self._simulate(env, state, self.root)
        
        # Return policy based on visit counts
        policy = self.root.get_policy_vector()
        return policy, self.root
    
    def _init_node(self, node: SimpleMCTSNode, state):
        """Initialize node with network priors.
        
        Args:
            node: MCTS node to initialize
            state: Observation (can be numpy array or dict with 'observations')
        """
        if node.policy_prior is not None:
            return
        
        # Extract observations if dict
        if isinstance(state, dict):
            obs_array = state['observations']
        else:
            obs_array = state
            
        state_tensor = torch.FloatTensor(obs_array).unsqueeze(0).to(self.device)
        with torch.no_grad():
            policy, value = self.network(state_tensor)
        
        node.policy_prior = policy[0].cpu().numpy()
        node.value_prior = float(value[0].cpu().numpy())
    
    def _simulate(self, env, init_state, root: SimpleMCTSNode):
        """Run one simulation by stepping through environment.
        
        Args:
            env: Gymnasium environment
            init_state: Initial observation (can be numpy array or dict)
            root: MCTS root node
        """
        node = root
        path = [node]
        
        # Create fresh environment for this simulation
        env_copy = deepcopy(env)
        obs, info = env_copy.reset()
        
        # Use the init_state (already at the right state point)
        obs = init_state.copy()
        
        # Update info based on obs if it's a dict
        if isinstance(obs, dict) and 'action_mask' in obs:
            info['action_mask'] = obs['action_mask'].copy()
        
        depth = 0
        terminal = False
        reward = 0.0
        
        # Selection and expansion
        while not terminal and depth < 50:
            depth += 1
            
            # Get action mask from environment
            if isinstance(obs, dict):
                action_mask = obs.get('action_mask', np.ones(self.num_actions, dtype=bool))
            else:
                action_mask = info.get("action_mask", np.ones(self.num_actions, dtype=bool))
            
            # Try to select an expanded action first using PUCT
            action = self._select_action_puct(node, action_mask)
            logger.debug(f"Depth {depth}: Selected action {action} with PUCT at node {node.node_id}")
            # With probability epsilon, explore an unexpanded action instead
            # This ensures we don't get stuck in local branches
            epsilon = 0.1  # 10% chance to explore unexpanded (reduced from 25%)
            if np.random.random() < epsilon or action is None:
                unexpanded_legal = [
                    a for a in range(self.num_actions)
                    if action_mask[a] and a not in node.children
                ]
                
                if unexpanded_legal:
                    # Sample from policy prior for unexpanded actions
                    priorities = np.array([
                        node.policy_prior[a] if a < len(node.policy_prior) else 1e-8
                        for a in unexpanded_legal
                    ])
                    # Handle NaN values
                    priorities = np.nan_to_num(priorities, nan=1e-8)
                    priorities = np.maximum(priorities, 1e-10)  # Ensure positive
                    priorities = priorities / (priorities.sum() + 1e-10)
                    # Ensure probabilities sum to 1
                    priorities = priorities / priorities.sum()
                    action = np.random.choice(unexpanded_legal, p=priorities)
                    logger.debug(f"Depth {depth}: Selected action {action} with epsilon greedy at node {node.node_id}")

            # If still no action found, sample from policy
            if action is None:
                # First mask invalid actions
                masked_policy = node.policy_prior.copy()
                masked_policy[~action_mask] = 0.0
                masked_policy = masked_policy / masked_policy.sum()
                action = np.random.choice(
                    self.num_actions,
                    p=masked_policy
                )
                logger.debug(f"Depth {depth}: Selected action {action} by sampling policy at node {node.node_id}")
            # Take action in environment
            next_obs, reward, terminated, truncated, info = env_copy.step(action)
            terminal = terminated or truncated
            
            # Get or create child node
            if action not in node.children:
                node.children[action] = SimpleMCTSNode()
                node.children[action].parent = node
                node.children[action].depth = node.depth + 1
                
                # Initialize new node with network inference
                self._init_node(node.children[action], next_obs)
                
                # Evaluate leaf
                if terminal:
                    leaf_value = reward
                else:
                    leaf_value = node.children[action].value_prior
                
                # Backup
                self._backup(path + [node.children[action]], leaf_value)
                return
            
            node = node.children[action]
            path.append(node)
            obs = next_obs
        
        # Terminal node or max depth - backup with reward
        leaf_value = reward if terminal else node.value_prior
        self._backup(path, leaf_value)
    
    def _select_action_puct(self, node: SimpleMCTSNode, action_mask: np.ndarray) -> Optional[int]:
        """Select action using PUCT."""
        best_score = -float('inf')
        best_action = None
        
        total_visits = max(node.visit_count, 1)
        
        for action in range(len(action_mask)):
            if not action_mask[action]:
                continue
            
            if action not in node.children:
                # Don't select unexpanded actions in PUCT
                continue
            
            child = node.children[action]
            
            # Q-value (average value of this action)
            q_val = (node.action_values.get(action, 0.0) / 
                    max(node.action_visits.get(action, 1), 1))
            
            # Policy prior
            prior = node.policy_prior[action] if action < len(node.policy_prior) else 1e-8
            
            # PUCT formula: higher c_puct for more exploration
            # Q + c_puct * P * sqrt(N) / (1 + n)
            exploration = self.c_puct * prior * np.sqrt(total_visits) / (1 + node.action_visits.get(action, 0))
            score = q_val + exploration
            
            if score > best_score:
                best_score = score
                best_action = action
        
        return best_action
    
    def _backup(self, path: List[SimpleMCTSNode], value: float):
        """Backup value through path."""
        # Update all nodes in the path
        for i in range(len(path)):
            node = path[i]
            node.visit_count += 1
            node.value_sum += value
            
            # Update parent-action statistics if not root
            if i > 0:
                parent_node = path[i - 1]
                # Find action leading to this node
                action = None
                for a, child in parent_node.children.items():
                    if child == node:
                        action = a
                        break
                
                if action is not None:
                    parent_node.action_visits[action] = parent_node.action_visits.get(action, 0) + 1
                    parent_node.action_values[action] = parent_node.action_values.get(action, 0.0) + value


class SimpleAlphaZeroTrainer(BaseTrainer):
    """Simplified trainer for basic environments."""
    
    def __init__(self, env, num_actions: int, state_shape: Tuple, 
                 hidden_size: int = 128, learning_rate: float = 1e-3,
                 device: str = 'cpu'):
        super().__init__(env, num_actions, state_shape, hidden_size, learning_rate)
        self.num_actions = num_actions  # For backward compatibility
        self.device = device
        
        # Network
        input_size = int(np.prod(state_shape))
        self.network = SimpleValueNetwork(input_size, num_actions, hidden_size).to(device)
        self.optimizer = torch.optim.Adam(self.network.parameters(), lr=learning_rate)
        
        # MCTS
        self.mcts = SimpleAlphaZeroMCTS(self.network, num_simulations=50, c_puct=1.4)
        
        # Replay buffer
        self.replay_buffer = deque(maxlen=10000)
        
        # MCTS
        self.mcts = SimpleAlphaZeroMCTS(self.network, num_simulations=50, c_puct=1.4)
    
    def _play_episode_trajectory(self) -> List[SimpleTrajectoryStep]:
        """Play one episode and return trajectory (for testing)."""
        obs, info = self.env.reset()
        trajectory = []
        episode_reward = 0.0
        step_rewards = []  # Track immediate rewards
        
        # Extract observations if dict (for real battle envs with action_mask)
        if isinstance(obs, dict):
            state_for_storage = obs['observations'].copy()
            action_mask = obs.get('action_mask', np.ones(self.num_actions, dtype=bool))
        else:
            state_for_storage = obs.copy()
            action_mask = np.ones(self.num_actions, dtype=bool)
        
        self.network.eval()
        with torch.no_grad():
            while True:
                # Run MCTS
                policy, _ = self.mcts.search(self.env, obs if isinstance(obs, dict) else obs)
                
                # Sample action from legal actions only
                legal_actions = np.where(action_mask)[0]
                if len(legal_actions) > 0:
                    action = np.random.choice(legal_actions, p=policy[legal_actions] / policy[legal_actions].sum())
                else:
                    action = np.random.choice(self.num_actions, p=policy)
                
                # Store step
                step = SimpleTrajectoryStep(
                    state=state_for_storage.copy(),
                    policy=policy.copy(),
                    action=action,
                    reward=0.0,
                    value_target=0.0
                )
                trajectory.append(step)
                
                # Execute action
                obs, reward, terminated, truncated, info = self.env.step(action)
                episode_reward += reward
                step_rewards.append(reward)
                
                # Update state for next iteration
                if isinstance(obs, dict):
                    state_for_storage = obs['observations'].copy()
                    action_mask = obs.get('action_mask', np.ones(self.num_actions, dtype=bool))
                else:
                    state_for_storage = obs.copy()
                    action_mask = np.ones(self.num_actions, dtype=bool)
                
                if terminated or truncated:
                    # Backfill rewards and values with discounted return
                    # In episodic setting: compute discounted returns going backward
                    discount_factor = 0.99
                    accumulated_reward = 0.0
                    
                    # Go backward through trajectory
                    for i in range(len(trajectory) - 1, -1, -1):
                        # Add immediate reward from this step
                        accumulated_reward = step_rewards[i] + discount_factor * accumulated_reward
                        trajectory[i].value_target = min(max(accumulated_reward, -1.0), 1.0)
                        trajectory[i].reward = step_rewards[i]
                    
                    break
        
        return trajectory
    
    def play_episode(self, max_steps: int = 1000) -> Tuple[float, int]:
        """Play one episode and return (episode_reward, episode_length)."""
        trajectory = self._play_episode_trajectory()
        
        # Extract stats from trajectory
        episode_reward = sum(step.reward for step in trajectory) if trajectory else 0.0
        step_count = len(trajectory)
        
        # Add to replay buffer
        for step in trajectory:
            self.replay_buffer.append(step)
        
        # Train network after episode
        if len(self.replay_buffer) > 32:
            self._train_network()
        
        return float(episode_reward), step_count
    
    def _train_network(self) -> Dict[str, float]:
        """Train network on replay buffer."""
        batch = random.sample(self.replay_buffer, min(32, len(self.replay_buffer)))
        
        states = np.array([step.state for step in batch])
        policies = np.array([step.policy for step in batch])
        values = np.array([step.value_target for step in batch])
        
        states = torch.FloatTensor(states).to(self.device)
        policies = torch.FloatTensor(policies).to(self.device)
        values = torch.FloatTensor(values).to(self.device)
        
        self.network.train()
        
        # Forward
        pred_policies, pred_values = self.network(states)
        
        # Normalize predictions
        pred_policies = pred_policies / (pred_policies.sum(dim=-1, keepdim=True) + 1e-8)
        policies = policies / (policies.sum(dim=-1, keepdim=True) + 1e-8)
        
        # Losses - use KL divergence for policy instead of cross-entropy
        policy_loss = F.kl_div(
            torch.log(pred_policies + 1e-8),
            policies,
            reduction='batchmean'
        )
        
        value_loss = F.mse_loss(pred_values, values)
        
        total_loss = policy_loss + value_loss
        
        # Backward
        self.optimizer.zero_grad()
        total_loss.backward()
        self.optimizer.step()
        
        return {
            'policy_loss': float(policy_loss.item()),
            'value_loss': float(value_loss.item()),
            'total_loss': float(total_loss.item())
        }
