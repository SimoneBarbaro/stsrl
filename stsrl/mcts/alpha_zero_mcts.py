"""
AlphaZero-style MCTS with Open-Loop Stochastic UCT, Progressive Widening, and Value Network

This module implements an advanced Monte Carlo Tree Search algorithm for Slay the Spire battles,
combining:
- Open-loop stochastic UCT for handling stochastic environments
- Progressive widening to limit tree growth
- Neural network priors (policy and value) to guide search
- Efficient tree management and backup
"""

import logging
import math
import random
import time
from typing import Optional, Dict, List, Tuple, Any
from dataclasses import dataclass
from collections import defaultdict

import numpy as np
import torch
import stsrl.slaythespire as sts
from stsrl.game_encoding import StsEncodings
from stsrl.models.battle_policy_value_network import masked_softmax

logger = logging.getLogger(__name__)


@dataclass
class MCTSConfig:
    """Configuration for AlphaZero MCTS search."""
    num_simulations: int = 10000
    c_puct: float = 1.0  # UCB exploration constant
    k_pw: float = 1.0  # Progressive widening constant
    alpha_pw: float = 0.5  # Progressive widening exponent
    temperature: float = 1.0  # Action sampling temperature
    use_progressive_widening: bool = True
    max_depth: int = 100
    seed: int = 0
    batch_inference_size: int = 32  # For parallel batch inference
    min_visit_threshold: int = 1  # Minimum visits before expanding new actions


@dataclass
class MCTSStatistics:
    """Statistics from MCTS search."""
    simulations_run: int = 0
    nodes_created: int = 0
    leaf_evaluations: int = 0
    search_time: float = 0.0
    average_playout_depth: float = 0.0
    max_tree_depth: int = 0
    win_count: int = 0
    loss_count: int = 0


class MinMaxStats:
    """Tracks min/max values for normalization across MCTS trajectory."""
    
    def __init__(self):
        self.maximum = -float('inf')
        self.minimum = float('inf')
    
    def update(self, value: float):
        """Update with a new value."""
        self.maximum = max(self.maximum, value)
        self.minimum = min(self.minimum, value)
    
    def normalize(self, value: float) -> float:
        """Normalize value to [0, 1] range."""
        if self.maximum > self.minimum:
            return (value - self.minimum) / (self.maximum - self.minimum)
        return 0.0


class Node:
    """
    MCTS node representing a game state.
    
    For decision nodes: stores policy priors from neural network
    For chance nodes: stores outcome samples and expectations
    """
    
    _node_counter = 0
    
    def __init__(self, is_chance: bool = False):
        self.node_id = Node._node_counter
        Node._node_counter += 1
        
        self.is_chance = is_chance
        self.children: Dict[Any, 'Node'] = {}  # action -> child node
        self.parent: Optional['Node'] = None
        self.parent_action: Optional[Any] = None
        
        # Statistics
        self.visit_count = 0
        self.value_sum = 0.0
        
        # For decision nodes
        self.action_visits: Dict[Any, int] = defaultdict(int)
        self.action_value_sum: Dict[Any, float] = defaultdict(float)
        self.policy_prior: Optional[np.ndarray] = None
        self.value_prior: Optional[float] = None
        
        # Depth tracking
        self.depth = 0
    
    def __repr__(self):
        avg_val = (self.value_sum / self.visit_count) if self.visit_count > 0 else 0.0
        return (f"Node(id={self.node_id}, visits={self.visit_count}, "
                f"value={avg_val:.3f}, children={len(self.children)})")
    
    def is_expanded(self) -> bool:
        """Check if node has been initialized with policy/value."""
        return self.policy_prior is not None
    
    def get_q_value(self, action: Any) -> float:
        """Get Q-value for an action."""
        visits = self.action_visits.get(action, 0)
        if visits == 0:
            return 0.0
        return self.action_value_sum[action] / visits
    
    def increment_visit(self, value: float):
        """Increment visit count and value sum."""
        self.visit_count += 1
        self.value_sum += value
    
    def update_action(self, action: Any, value: float):
        """Update action-specific statistics."""
        self.action_visits[action] += 1
        self.action_value_sum[action] += value
    def get_best_action(self) -> Optional[Any]:
        """Get action with highest visit count. `children`/`action_visits` are
        keyed by `action.value` (see `AlphaZeroMCTS._select_action_puct`'s
        docstring); returns the real `SearchAction` via the winning child's
        `parent_action` so callers can execute it directly."""
        if not self.children:
            return None
        best_key = max(self.children.keys(), key=lambda k: self.action_visits[k])
        return self.children[best_key].parent_action

    def get_action_with_temperature(self, temperature: float) -> Optional[Any]:
        """Sample action proportional to visits with temperature."""
        if not self.children:
            return None

        visits = np.array([self.action_visits[k] for k in self.children.keys()])

        if temperature == 0:
            best_key = max(self.children.keys(), key=lambda k: self.action_visits[k])
            return self.children[best_key].parent_action

        # Apply temperature
        visits = visits ** (1.0 / temperature)
        visits = visits / (visits.sum() + 1e-8)

        key_list = list(self.children.keys())
        idx = np.random.choice(len(key_list), p=visits)
        return self.children[key_list[idx]].parent_action

class AlphaZeroMCTS:
    """
    AlphaZero-style MCTS searcher with open-loop stochastic UCT.
    
    This class handles:
    - Tree construction with progressive widening
    - PUCT-based action selection
    - Neural network guidance via policy and value heads
    - Efficient value backup through the tree
    """
    
    def __init__(self, value_network, config: MCTSConfig = None):
        """
        Initialize MCTS searcher.
        
        Args:
            value_network: Neural network that outputs (policy, value) predictions
            config: MCTSConfig for search parameters
        """
        self.value_network = value_network
        self.network = value_network  # Alias for compatibility
        # Inference during search must be deterministic: leaving the network
        # in train() mode leaves dropout active, so repeated evaluations of
        # the same state would return different priors/values within one
        # search tree, corrupting PUCT selection and value backups.
        if hasattr(self.value_network, "eval"):
            self.value_network.eval()
        self.config = config or MCTSConfig()
        self.rand_gen = random.Random(self.config.seed)
        np.random.seed(self.config.seed)
        
        self.root: Optional[Node] = None
        self.root_state: Optional[sts.BattleContext] = None
        
        self.statistics = MCTSStatistics()
        self.min_max_stats = MinMaxStats()
        self.pending_nodes = []  # For batch evaluation
        self.game_context: Optional[sts.GameContext] = None

        logger.debug(f"Initialized AlphaZeroMCTS with config: {self.config}")

    def search(self, battle_context: sts.BattleContext, num_simulations: int = None,
              game_context: Optional[sts.GameContext] = None) -> Tuple[np.ndarray, Node]:
        """
        Run MCTS search from the given battle state.

        Args:
            battle_context: Current battle context
            num_simulations: Number of simulations to run (uses config default if None)
            game_context: The battle's `sts.GameContext` (holds relics/deck, which
                `encodeBattle` reads separately from `battle_context`). Required for
                network evaluations during search to match what BC training saw —
                without it, every leaf evaluation sees a relic-blind encoding.

        Returns:
            Tuple of (policy_vector, root_node)
            - policy_vector: Visit-count based policy over legal actions
            - root_node: Root node of search tree
        """
        num_simulations = num_simulations or self.config.num_simulations

        if game_context is None:
            logger.warning(
                "AlphaZeroMCTS.search() called without game_context: relics will be "
                "encoded as empty for every network evaluation in this search, which "
                "does not match what the network saw during BC training."
            )
        self.game_context = game_context

        start_time = time.time()
        self.statistics = MCTSStatistics()
        self.min_max_stats = MinMaxStats()

        # Initialize root
        self.root_state = sts.BattleContext(battle_context)
        self.root = Node(is_chance=False)
        self.root.depth = 0

        if self._is_terminal(self.root_state):
            logger.debug("Root state is terminal, returning immediate evaluation")
            return self._get_policy_vector(self.root), self.root
        
        # Initialize root node with network priors
        self._initialize_node(self.root, self.root_state)
        
        # Run simulations
        for sim_idx in range(num_simulations):
            if sim_idx % max(1, num_simulations // 10) == 0 and sim_idx > 0:
                logger.debug(
                    f"Simulation {sim_idx}/{num_simulations}, "
                    f"nodes: {self.statistics.nodes_created}, "
                    f"time: {time.time() - start_time:.2f}s"
                )
            
            self._run_simulation()
        
        search_time = time.time() - start_time
        self.statistics.search_time = search_time
        self.statistics.simulations_run = num_simulations
        
        logger.debug(
            f"MCTS search completed: sims={num_simulations}, time={search_time:.2f}s, "
            f"nodes_created={self.statistics.nodes_created}, "
            f"avg_time_per_sim={search_time/num_simulations*1000:.2f}ms, "
            f"max_depth={self.statistics.max_tree_depth}"
        )
        
        # Return policy based on visit counts
        policy = self._get_policy_vector(self.root)
        return policy, self.root
    
    def _run_simulation(self):
        """Run a single MCTS simulation from root to leaf."""
        # Clone root state for this simulation
        sim_state = sts.BattleContext(self.root_state)
        sim_path = [self.root]
        action_key_path = []  # action.value ints, parallel to sim_path[1:]

        node = self.root
        depth = 0

        # Selection and expansion
        while not self._is_terminal(sim_state) and depth < self.config.max_depth:
            depth += 1

            if not node.is_expanded():
                # Leaf node - initialize with network priors and evaluate
                self._initialize_node(node, sim_state)
                leaf_value = node.value_prior or 0.0
                self.statistics.leaf_evaluations += 1
                break

            # Decision node: select via PUCT
            if self.config.use_progressive_widening and len(node.children) < self._get_max_children(node):
                # Can expand - try to add a new action
                action = self._sample_unexpanded_action(node, sim_state)
                if action is not None:
                    sim_state.execute(action)
                    child_node = Node(is_chance=False)
                    child_node.depth = node.depth + 1
                    node.children[action.value] = child_node
                    child_node.parent = node
                    child_node.parent_action = action
                    sim_path.append(child_node)
                    action_key_path.append(action.value)
                    self.statistics.nodes_created += 1

                    # Initialize child node
                    self._initialize_node(child_node, sim_state)
                    leaf_value = child_node.value_prior or 0.0
                    self.statistics.leaf_evaluations += 1
                    break

            # Otherwise, select best child via PUCT
            action = self._select_action_puct(node, sim_state)
            if action is None:
                break

            sim_state.execute(action)
            next_node = node.children[action.value]
            sim_path.append(next_node)
            action_key_path.append(action.value)
            node = next_node
        
        # Terminal node evaluation
        if self._is_terminal(sim_state):
            leaf_value = self._evaluate_terminal_state(sim_state)
            self.statistics.leaf_evaluations += 1
            
            if sim_state.outcome == sts.BattleOutcome.PLAYER_VICTORY:
                self.statistics.win_count += 1
            else:
                self.statistics.loss_count += 1
        else:
            # Max depth reached
            leaf_value = 0.0
        
        # Update max depth
        self.statistics.max_tree_depth = max(self.statistics.max_tree_depth, depth)
        
        # Backup value through the path
        self._backup(sim_path, action_key_path, leaf_value)
    
    def _initialize_node(self, node: Node, state: sts.BattleContext):
        """Initialize node with network priors.

        The network (`BattlePolicyValueNetwork`) returns raw policy **logits**,
        not probabilities — masking then renormalizing raw logits (the old
        behavior here) is mathematically wrong for values that can be negative.
        A masked softmax over legal actions is the correct way to turn logits
        into a prior distribution.
        """
        if node.is_expanded():
            return

        # Get state vector
        obs = self._get_state_vector(state)
        legal_mask = np.asarray(state.get_valid_actions_mask(), dtype=bool)

        # Network inference
        with torch.no_grad():
            device = self.value_network.device if hasattr(self.value_network, 'device') else 'cpu'
            obs_tensor = torch.FloatTensor(obs).unsqueeze(0).to(device)
            mask_tensor = torch.from_numpy(legal_mask).unsqueeze(0).to(device)
            logits, value = self.value_network(obs_tensor)
            policy = masked_softmax(logits, mask_tensor)[0].cpu().numpy()
            value = value[0].item()

        if policy.sum() <= 0:
            # Fallback: uniform over legal actions (e.g. all-illegal edge case).
            policy = legal_mask.astype(np.float32) / (legal_mask.sum() + 1e-8)

        node.policy_prior = policy
        node.value_prior = float(np.clip(value, -1.0, 1.0))
    
    def _get_state_vector(self, state: sts.BattleContext) -> np.ndarray:
        """Extract normalized state vector for network inference.

        `encode_battle` reads relics from the *game* context (`gc.relics`),
        separately from the battle context. Use the real one set by `search()`
        so leaf evaluations see the player's actual relics, matching what BC
        training encoded — a dummy `GameContext()` here would silently encode
        every state as "no relics equipped".
        """
        gc = self.game_context if self.game_context is not None else sts.GameContext()
        obs = StsEncodings.encode_battle(gc, state)
        # Convert to numpy array if it's a list
        if isinstance(obs, list):
            obs = np.array(obs, dtype=np.float32)
        max_vals = StsEncodings.nniInstance.getBattleObservationMaximums()
        # Convert max_vals to numpy array if it's a list
        if isinstance(max_vals, list):
            max_vals = np.array(max_vals, dtype=np.float32)
        return obs / (max_vals + 1e-8)
    
    def _select_action_puct(self, node: Node, state: sts.BattleContext) -> Optional[Any]:
        """Select action using PUCT formula.

        `sts.SearchAction` has no `__eq__`/`__hash__` binding, so it hashes by
        Python object identity. `state.get_available_actions()` constructs a
        fresh action object on every call, meaning even the logically same
        action never compares equal across simulations — every tree lookup
        keyed on the action object itself was silently missing. The fix is to
        key everything on `action.value` (the underlying int bitmask, stable
        across simulations for "the same" open-loop decision) and only use
        the freshly-fetched action *object* for things that must execute
        against this simulation's concrete state.
        """
        if not node.children:
            return None

        legal_actions = state.get_available_actions()

        best_score = -float('inf')
        best_action = None

        total_visits = node.visit_count + 1e-8

        for action in legal_actions:
            key = action.value
            if key not in node.children:
                continue

            q_value = node.get_q_value(key)
            action_visits = node.action_visits[key]

            # Get policy prior for this action
            action_idx = StsEncodings.encode_battle_action(action)
            prior = node.policy_prior[action_idx] if action_idx < len(node.policy_prior) else 1e-8

            # PUCT formula: Q + c_puct * P * sqrt(N) / (1 + n)
            exploration = self.config.c_puct * prior * math.sqrt(total_visits) / (1.0 + action_visits)
            score = q_value + exploration

            if score > best_score:
                best_score = score
                best_action = action

        return best_action

    def _sample_unexpanded_action(self, node: Node, state: sts.BattleContext) -> Optional[Any]:
        """Sample an unexpanded action proportional to policy prior."""
        legal_actions = state.get_available_actions()
        unexpanded = [a for a in legal_actions if a.value not in node.children]

        if not unexpanded:
            return None

        # Sample from policy prior
        if node.policy_prior is not None:
            priorities = np.zeros(len(unexpanded))
            for i, action in enumerate(unexpanded):
                action_idx = StsEncodings.encode_battle_action(action)
                if action_idx < len(node.policy_prior):
                    priorities[i] = node.policy_prior[action_idx]

            if priorities.sum() > 0:
                priorities = priorities / priorities.sum()
                idx = self.rand_gen.choices(range(len(unexpanded)), weights=priorities, k=1)[0]
                return unexpanded[idx]

        # Fallback to uniform
        return self.rand_gen.choice(unexpanded)
    
    def _is_terminal(self, state: sts.BattleContext) -> bool:
        """Check if state is terminal."""
        return state.outcome != sts.BattleOutcome.UNDECIDED
    
    def _evaluate_terminal_state(self, state: sts.BattleContext) -> float:
        """Evaluate a terminal state.

        Matches `stsrl.imitation.trajectories.trajectory_value` (the target the
        value network is trained against) so real terminal backups and
        network-predicted `value_prior`s sit on the same [-1, 1] scale: -1 on
        a loss, HP preserved otherwise.
        """
        if state.outcome == sts.BattleOutcome.PLAYER_VICTORY:
            hp_ratio = state.player.hp / max(state.player.max_hp, 1.0)
            return float(min(1.0, hp_ratio))
        else:
            return -1.0
    
    def _backup(self, path: List[Node], action_key_path: List[int], value: float):
        """Backup value through the path with proper action statistics."""
        self.min_max_stats.update(value)

        # Update nodes and edge statistics
        # Include all nodes in the path (not just interior nodes)
        for i in range(len(path)):
            node = path[i]

            node.increment_visit(value)

            # Update action statistics for nodes that have incoming edges
            if i < len(action_key_path):
                node.update_action(action_key_path[i], value)

    def _get_policy_vector(self, node: Node) -> np.ndarray:
        """Get policy vector based on visit counts. `node.action_visits` is
        keyed by `action.value` (see `_select_action_puct`'s docstring); decode
        each key back to a real `SearchAction` via the child's `parent_action`
        to get the encoded action index."""
        policy = np.zeros(StsEncodings.encodingInstance.battle_action_space_size)

        if node.visit_count == 0:
            return policy

        total_visits = node.visit_count

        for action_key, visits in node.action_visits.items():
            child = node.children.get(action_key)
            if child is None or child.parent_action is None:
                continue
            action_idx = StsEncodings.encode_battle_action(child.parent_action)
            if action_idx < len(policy):
                policy[action_idx] = visits / total_visits

        # Ensure policy sums to approximately 1 for visited actions
        policy_sum = policy.sum()
        if policy_sum > 0 and abs(policy_sum - 1.0) > 1e-5:
            # Renormalize if needed (due to floating point errors or missing actions)
            policy = policy / policy_sum

        return policy

    def _get_max_children(self, node: Node) -> int:
        """Get max children for progressive widening."""
        if not self.config.use_progressive_widening:
            return float('inf')

        visits = max(node.visit_count, 1)
        max_children = max(1, int(self.config.k_pw * (visits ** self.config.alpha_pw)))
        return max_children

    def update_root(self, action: Any):
        """Update root after taking an action in the actual game."""
        key = action.value if hasattr(action, "value") else action
        if key in self.root.children:
            self.root = self.root.children[key]
            logger.debug(
                f"Root updated with action {action}, "
                f"new subtree: visits={self.root.visit_count}, children={len(self.root.children)}"
            )
        else:
            logger.warning(f"Root update action {action} not in tree, resetting")
            self.root = None

    def get_best_action(self) -> Optional[Any]:
        """Get the action with highest visit count (greedy). Returns the real
        `SearchAction` object (via the winning child's `parent_action`), not
        the internal `action.value` key, so callers can execute it directly."""
        if not self.root or not self.root.children:
            return None

        best_key = max(self.root.children.keys(),
                       key=lambda k: self.root.action_visits[k])
        return self.root.children[best_key].parent_action

    def get_action_with_temperature(self, temperature: float = 1.0) -> Optional[Any]:
        """Sample action proportional to visits with temperature. Returns a
        real `SearchAction` object (see `get_best_action`)."""
        if not self.root or not self.root.children:
            return None

        visits = np.array([self.root.action_visits[k] for k in self.root.children.keys()])

        if temperature == 0:
            best_key = max(self.root.children.keys(), key=lambda k: self.root.action_visits[k])
            return self.root.children[best_key].parent_action

        # Apply temperature
        visits = visits ** (1.0 / temperature)
        visits = visits / (visits.sum() + 1e-8)

        key_list = list(self.root.children.keys())
        idx = self.rand_gen.choices(range(len(key_list)), weights=visits, k=1)[0]
        return self.root.children[key_list[idx]].parent_action
