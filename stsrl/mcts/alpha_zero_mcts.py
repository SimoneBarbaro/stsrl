"""
AlphaZero-style MCTS with Decision/Chance Node Alternation, Progressive Widening, and Value Network

This module implements an advanced Monte Carlo Tree Search algorithm for Slay the Spire battles,
combining:
- Stochastic-MuZero-style decision/chance node alternation for RNG-consuming transitions
  (card draws, shuffles, enemy intent rolls) — see the "Chance nodes" section below
- Progressive widening to limit tree growth, on both decision AND chance branching
- Neural network priors (policy and value) to guide search, at decision nodes only
- Efficient tree management and backup

## Chance nodes

Regression note: for a while this file's search was purely open-loop over
DECISION nodes only, with no chance-node handling at all — `Node.is_chance`
existed on the class but was never set to `True` anywhere, and every
simulation cloned `sim_state` from the shared `root_state` and called
`action.execute(...)` directly. Empirically, this meant every simulation that
replayed the same action from the same root state saw the *identical* "random"
outcome (same drawn hand, same enemy intents) — the search could see through
supposedly-random future events rather than averaging over them, because
`sts.BattleContext`'s RNG state is a deterministic function of the state it
was cloned from plus the actions executed on it.

The fix (matching the sibling heuristic searcher, `battle_scrum.py`, which
already did this correctly) is standard chance-node MCTS, in the vein of
Stochastic MuZero's decision/afterstate/chance formalism — except here we have
a real simulator (not a learned world model), so chance outcomes are sampled
directly from the true C++ RNG rather than a learned codebook:

1. **Detection.** When a decision node expands a new action, probe whether
   executing it is stochastic: clone the state, fully execute the action on
   the clone, and compare RNG counters (`is_same_rng_counters`) against the
   original. If they differ, the action consumed randomness.
2. **Deferred resolution.** A stochastic action is `submit()`-ted (queued,
   not resolved) rather than `execute()`-ed, and its resulting child is a
   *chance* node rather than a decision node.
3. **Sampling.** Visiting a chance node calls `randomize_rng_counters(offset)`
   (which also queues a fresh draw-pile shuffle) followed by `execute_actions()`
   to resolve the deferred action against a freshly-randomized RNG state,
   keyed by `offset` so the same sample can be deterministically replayed on
   a later visit. Chance children are selected uniformly at random (not via
   PUCT — they are i.i.d. draws from the true outcome distribution, not
   strategic choices), with progressive widening (`chance_sampling_breadth`)
   controlling how many distinct outcomes get sampled before reuse kicks in —
   this is "double progressive widening" (Couëtoux et al. 2011), the standard
   way to handle a chance branching factor too large to enumerate.
4. **No network evaluation at chance nodes.** The network only evaluates
   decision-node leaves; a chance node's value is just the ordinary backed-up
   average over its sampled children, exactly like any other node.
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
    # Max distinct outcomes sampled per chance node before reuse kicks in
    # (double progressive widening on the chance side; see module docstring).
    # Matches battle_scrum.py's chance_sampling_breath default.
    chance_sampling_breadth: int = 4
    # Deploy-time HP-aware leaf-value blend (0.0 = off, original behavior). In
    # deep battles most MCTS leaves hit the depth cutoff and are valued by the
    # net's value head, which (per this project's stratified analysis) reaches
    # win-parity with the C++ base but undervalues HP-preserving lines — so the
    # net wins as often but takes ~0.12 more damage. When >0, each non-terminal
    # leaf value becomes (1-w)*net_value + w*hp_leaf_value(state).
    #
    # Two static-heuristic variants of hp_leaf_value were tried and both made
    # things WORSE at every weight on a full-sample (n=124) boss eval: a
    # hand-crafted HP+block+enemy-hp blend, and cpp's own evaluateEndState
    # (exposed via sts.BattleAgent.evaluate_end_state). The latter's failure is
    # diagnostic: its non-terminal branch has NO player-HP term at all (only
    # enemy-hp-ratio/alive-count/energy/turn) — cpp preserves HP not because its
    # state evaluator is HP-aware mid-battle, but because its own search plays
    # rollouts to real terminal victories, where the curHp-dominated *victory*
    # branch fires for real. A static snapshot at a depth-cutoff leaf can't
    # substitute for that. So hp_leaf_value now (when leaf_rollout_sims > 0)
    # resolves the leaf via a short cpp BattleAgent rollout toward a real (or
    # closer-to-real) terminal state before scoring it, instead of scoring the
    # raw cutoff state directly. No retraining required either way: this only
    # changes how the existing net's search evaluates leaves.
    hp_leaf_weight: float = 0.0
    # Simulation budget for the leaf-resolving cpp rollout described above
    # (0 = score the raw leaf state directly, the now-known-bad static mode).
    leaf_rollout_sims: int = 0
    # Forced playouts + policy target pruning (Wu 2019, "Accelerating
    # Self-Play Learning in Go" §3.3), applied at the ROOT only (0 = off,
    # original behavior). PUCT allocates visits by prior, so a child whose
    # prior is slightly underrated relative to its true value can get
    # starved of visits early in search; even once its backed-up Q pulls
    # ahead of the current visit leader, it may not have accumulated enough
    # visits to win argmax(visits) before the simulation budget runs out —
    # the actual exploitation rule at temperature 0 (see
    # `get_action_with_temperature`) picks by visits, not Q. Forced playouts
    # guarantee every root child at least sqrt(forced_playout_c * P(a) * N)
    # visits so its Q gets a fair chance to be measured; `Node._get_pruned_visits`
    # then strips back any visits a child received via that floor but didn't
    # earn by Q, so neither the final move choice nor the self-play policy
    # training target imitates unjustified forced exploration. A child whose
    # own Q ends up beating the leader's full utility is never pruned — that
    # is a genuinely better move, not forced-exploration noise.
    forced_playout_c: float = 0.0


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

        # PUCT constants for forced playouts / policy-target pruning (Wu 2019
        # §3.3, see `MCTSConfig.forced_playout_c`). `forced_playout_c` is left
        # at its default 0.0 (disabled) for every node except a search's root
        # — see `AlphaZeroMCTS.search`/`search_batched` — since the root is
        # the only node whose visit distribution ever becomes a final move
        # choice or a self-play policy training target.
        self.c_puct: float = 1.0
        self.forced_playout_c: float = 0.0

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
    def _get_pruned_visits(self) -> Dict[Any, int]:
        """Policy-target pruning (Wu 2019, "Accelerating Self-Play Learning
        in Go" §3.3) — corrects for forced playouts (see
        `AlphaZeroMCTS._select_action_puct`) before this node's visit counts
        are used for a final move choice or a self-play policy training
        target. No-op (returns raw visits) when `self.forced_playout_c <= 0`
        — the default for every node except a search root that opted in via
        `MCTSConfig.forced_playout_c`.

        For every child other than the current visit leader, find the
        smallest visit count it could retain and still have a PUCT utility
        (Q + exploration bonus) at or below the leader's utility. Visits
        beyond that point could only have come from the forced-playout
        floor, not from genuine uncertainty, so they're stripped. A child
        whose raw Q alone already beats the leader's full utility is left
        untouched: that's a genuinely better move the search found, not
        forced-exploration noise, and it should be free to win outright.
        """
        if self.forced_playout_c <= 0 or len(self.children) <= 1:
            return dict(self.action_visits)

        total_visits = self.visit_count + 1e-8
        keys = list(self.children.keys())
        best_key = max(keys, key=lambda k: self.action_visits[k])
        best_visits = self.action_visits[best_key]
        best_q = self.get_q_value(best_key)
        best_action_idx = StsEncodings.encode_battle_action(self.children[best_key].parent_action)
        best_prior = (self.policy_prior[best_action_idx]
                      if self.policy_prior is not None and best_action_idx < len(self.policy_prior) else 0.0)
        leader_utility = best_q + self.c_puct * best_prior * math.sqrt(total_visits) / (1.0 + best_visits)

        pruned = dict(self.action_visits)
        for key in keys:
            if key == best_key:
                continue
            n = self.action_visits[key]
            if n == 0:
                continue
            q = self.get_q_value(key)
            if q > leader_utility:
                continue  # genuinely better move found, not forced-exploration noise
            action_idx = StsEncodings.encode_battle_action(self.children[key].parent_action)
            prior = (self.policy_prior[action_idx]
                     if self.policy_prior is not None and action_idx < len(self.policy_prior) else 0.0)
            margin = leader_utility - q
            if margin <= 0:
                continue
            n_needed = max(0, math.ceil(self.c_puct * prior * math.sqrt(total_visits) / margin - 1.0))
            pruned[key] = min(n, n_needed)
        return pruned

    def get_best_action(self) -> Optional[Any]:
        """Get action with highest (pruned) visit count. `children`/`action_visits`
        are keyed by `action.value` (see `AlphaZeroMCTS._select_action_puct`'s
        docstring); returns the real `SearchAction` via the winning child's
        `parent_action` so callers can execute it directly."""
        if not self.children:
            return None
        visits = self._get_pruned_visits()
        best_key = max(self.children.keys(), key=lambda k: visits[k])
        return self.children[best_key].parent_action

    def get_action_with_temperature(self, temperature: float) -> Optional[Any]:
        """Sample action proportional to (pruned) visits with temperature."""
        if not self.children:
            return None

        pruned = self._get_pruned_visits()
        key_list = list(self.children.keys())
        visits = np.array([pruned[k] for k in key_list], dtype=np.float64)

        if temperature == 0:
            best_key = max(key_list, key=lambda k: pruned[k])
            return self.children[best_key].parent_action

        # Apply temperature
        visits = visits ** (1.0 / temperature)
        visits = visits / (visits.sum() + 1e-8)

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

        # getBattleObservationMaximums() is a fixed constant of the C++ build;
        # profiling showed re-fetching and re-converting it from a Python list
        # on every single leaf evaluation cost ~27% of total search time.
        max_vals = StsEncodings.nniInstance.getBattleObservationMaximums()
        self._obs_max_vals = np.array(max_vals, dtype=np.float32) if isinstance(max_vals, list) else max_vals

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
        # Forced playouts / policy-target pruning (Wu 2019 §3.3) are scoped
        # to the root by only ever setting these on the root node — see
        # `MCTSConfig.forced_playout_c` and `Node._get_pruned_visits`.
        self.root.c_puct = self.config.c_puct
        self.root.forced_playout_c = self.config.forced_playout_c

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
    
    # Standard AlphaZero leaf-parallelization trick: while a leaf is queued
    # for batch network evaluation, temporarily charge its path a pessimistic
    # placeholder value so concurrent simulations *within the same batch*
    # don't all collapse onto the identical PUCT-best path. Corrected back out
    # to the real value once the batch's network call returns.
    VIRTUAL_LOSS = -1.0

    def search_batched(self, battle_context: sts.BattleContext, num_simulations: int = None,
                       game_context: Optional[sts.GameContext] = None, batch_size: int = 16) -> Tuple[np.ndarray, Node]:
        """Same search as `search()`, but leaf network evaluations are batched
        across up to `batch_size` concurrent simulations instead of one
        unbatched forward pass per simulation.

        Profiling `search()` showed ~87% of search time going to per-simulation
        network calls (500 sims = 500 separate single-row forward passes,
        dominated by PyTorch's per-`nn.Module` Python dispatch overhead, not
        FLOPs) — batching amortizes that dispatch cost across the batch. Tree
        semantics (PUCT, progressive widening, action-value keying) are
        unchanged from `search()`; only how leaves get their network prior is
        different (batched, with virtual loss to diversify the batch).
        """
        num_simulations = num_simulations or self.config.num_simulations

        if game_context is None:
            logger.warning(
                "AlphaZeroMCTS.search_batched() called without game_context: relics will be "
                "encoded as empty for every network evaluation in this search."
            )
        self.game_context = game_context

        start_time = time.time()
        self.statistics = MCTSStatistics()
        self.min_max_stats = MinMaxStats()

        self.root_state = sts.BattleContext(battle_context)
        self.root = Node(is_chance=False)
        self.root.depth = 0
        # Forced playouts / policy-target pruning (Wu 2019 §3.3) are scoped
        # to the root by only ever setting these on the root node — see
        # `MCTSConfig.forced_playout_c` and `Node._get_pruned_visits`.
        self.root.c_puct = self.config.c_puct
        self.root.forced_playout_c = self.config.forced_playout_c

        if self._is_terminal(self.root_state):
            return self._get_policy_vector(self.root), self.root

        self._initialize_node(self.root, self.root_state)

        sims_done = 0
        while sims_done < num_simulations:
            n = min(batch_size, num_simulations - sims_done)
            batch_items = [self._select_leaf() for _ in range(n)]
            self._process_leaf_batch(batch_items)
            sims_done += n

        search_time = time.time() - start_time
        self.statistics.search_time = search_time
        self.statistics.simulations_run = num_simulations
        logger.debug(
            f"Batched MCTS search completed: sims={num_simulations}, time={search_time:.2f}s, "
            f"nodes_created={self.statistics.nodes_created}"
        )

        return self._get_policy_vector(self.root), self.root

    def _select_leaf(self) -> Dict[str, Any]:
        """Traverse root -> leaf via PUCT/progressive widening at decision
        nodes and sampling/widening at chance nodes (see module docstring),
        apply virtual loss along the traversed path, and return either a
        resolved terminal/max-depth value or a pending network-evaluation
        request for `_process_leaf_batch`."""
        sim_state = sts.BattleContext(self.root_state)
        sim_path = [self.root]
        action_key_path: List[Any] = []

        node = self.root
        depth = 0

        while not self._is_terminal(sim_state) and depth < self.config.max_depth:
            depth += 1

            if node.is_chance:
                child_node = self._select_chance_child(node, sim_state)
                if child_node is None:
                    break
                sim_path.append(child_node)
                action_key_path.append(child_node.parent_action)
                node = child_node
                continue

            if not node.is_expanded():
                break

            if self.config.use_progressive_widening and len(node.children) < self._get_max_children(node):
                action = self._sample_unexpanded_action(node, sim_state)
                if action is not None:
                    child_node = self._expand_decision_child(node, sim_state, action)
                    sim_path.append(child_node)
                    action_key_path.append(action.value)
                    self.statistics.nodes_created += 1
                    node = child_node
                    if node.is_chance:
                        continue  # resolve a sampled outcome before this counts as a leaf
                    break

            action = self._select_action_puct(node, sim_state)
            if action is None:
                break

            next_node = node.children[action.value]
            if next_node.is_chance:
                # Defer resolution: the chance node's own sampling step below
                # applies `randomize_rng_counters` then `execute_actions()`.
                action.submit(sim_state)
            else:
                sim_state.execute(action)
            sim_path.append(next_node)
            action_key_path.append(action.value)
            node = next_node

        self._apply_virtual_loss(sim_path, action_key_path)
        self.statistics.max_tree_depth = max(self.statistics.max_tree_depth, depth)

        if self._is_terminal(sim_state):
            value = self._evaluate_terminal_state(sim_state)
            self.statistics.leaf_evaluations += 1
            if sim_state.outcome == sts.BattleOutcome.PLAYER_VICTORY:
                self.statistics.win_count += 1
            else:
                self.statistics.loss_count += 1
            return {"needs_eval": False, "sim_path": sim_path, "action_key_path": action_key_path, "value": value}

        if not node.is_expanded():
            obs = self._get_state_vector(sim_state)
            legal_mask = np.asarray(sim_state.get_valid_actions_mask(), dtype=bool)
            return {
                "needs_eval": True, "sim_path": sim_path, "action_key_path": action_key_path,
                "node": node, "obs": obs, "legal_mask": legal_mask,
                # Kept only when the HP-aware leaf blend is active, so the net
                # value can be combined with a heuristic on this exact state.
                "sim_state": sim_state if self.config.hp_leaf_weight > 0 else None,
            }

        # Max search depth reached at an already-expanded node: reuse its
        # existing value prior rather than queuing a redundant re-evaluation.
        value = node.value_prior if node.value_prior is not None else 0.0
        self.statistics.leaf_evaluations += 1
        return {"needs_eval": False, "sim_path": sim_path, "action_key_path": action_key_path, "value": value}

    def _expand_decision_child(self, node: Node, sim_state: sts.BattleContext, action: Any) -> Node:
        """Create and return the child reached by `action` from a decision
        `node`, detecting whether the transition is stochastic and resolving
        `sim_state` accordingly.

        Detection: clone `sim_state`, fully execute `action` on the clone,
        and compare RNG counters against the original — if they differ, the
        action consumed randomness (card draw, shuffle, enemy intent roll,
        etc.) and the resulting child must be a chance node, not resolved
        here. The action is `submit()`-ted (queued) rather than `execute()`-d
        so `_select_chance_child` can resolve it against a freshly-randomized
        RNG state instead of replaying whatever the clone's RNG stream would
        have deterministically produced.
        """
        probe = sts.BattleContext(sim_state)
        action.execute(probe)
        triggers_chance = not sim_state.is_same_rng_counters(probe)

        if triggers_chance:
            action.submit(sim_state)
            child_node = Node(is_chance=True)
        else:
            sim_state.execute(action)
            child_node = Node(is_chance=False)

        child_node.depth = node.depth + 1
        child_node.parent = node
        child_node.parent_action = action
        node.children[action.value] = child_node
        return child_node

    def _select_chance_child(self, node: Node, sim_state: sts.BattleContext) -> Optional[Node]:
        """Resolve a visit to a chance node: sample a fresh outcome (up to
        `chance_sampling_breadth` distinct samples — double progressive
        widening on the chance side) or replay an existing sample.

        Chance children are keyed by the integer RNG-counter offset used to
        produce them (not by action — a chance node's edges are outcomes of
        the single action deferred by its parent, not further choices), and
        selected **uniformly at random**, not via PUCT: they are i.i.d. draws
        from the true outcome distribution, and visiting existing samples
        uniformly is what makes the empirical average converge to the true
        expectation. `randomize_rng_counters(offset)` is a deterministic
        function of `offset` and the pre-call RNG state, so replaying the
        same `offset` against the same (deterministically-reproduced) prefix
        state reproduces the same sampled outcome as when it was first drawn.
        """
        if len(node.children) < self.config.chance_sampling_breadth:
            # `Random::setCounter` (Random.h) advances its RNG one step per
            # unit of the target counter via a while-loop, not a jump-ahead —
            # it is not a cheap seek. `miscRng`'s counter is inherited from
            # the game-level RNG stream (BattleContext.cpp: `miscRng =
            # gc.miscRng`) and is already large by mid-battle, so a large
            # offset here forces millions of wasted RNG steps per call (this
            # caused a ~1s-per-call blowup in testing). A small offset, as
            # `battle_scrum.py` uses, keeps `setCounter` a cheap near-no-op;
            # outcome diversity still comes from the unconditional
            # `nextLong(1000)` calls immediately after in
            # `randomizeRngCounters`, which mutate RNG state regardless of
            # whether `setCounter` advanced anything.
            offset = self.rand_gen.randint(1, 100)
            sim_state.randomize_rng_counters(offset)
            sim_state.execute_actions()
            child_node = Node(is_chance=False)
            child_node.depth = node.depth + 1
            child_node.parent = node
            child_node.parent_action = offset
            node.children[offset] = child_node
            self.statistics.nodes_created += 1
            return child_node

        offset = self.rand_gen.choice(list(node.children.keys()))
        sim_state.randomize_rng_counters(offset)
        sim_state.execute_actions()
        return node.children[offset]

    def _apply_virtual_loss(self, sim_path: List[Node], action_key_path: List[int]):
        for i, node in enumerate(sim_path):
            node.visit_count += 1
            node.value_sum += self.VIRTUAL_LOSS
            if i < len(action_key_path):
                key = action_key_path[i]
                node.action_visits[key] += 1
                node.action_value_sum[key] += self.VIRTUAL_LOSS

    def _correct_virtual_loss(self, sim_path: List[Node], action_key_path: List[int], real_value: float):
        """Replace the placeholder `VIRTUAL_LOSS` charged by `_apply_virtual_loss`
        with `real_value`, without re-touching visit counts (already correct
        from the virtual-loss application)."""
        correction = real_value - self.VIRTUAL_LOSS
        for i, node in enumerate(sim_path):
            node.value_sum += correction
            if i < len(action_key_path):
                key = action_key_path[i]
                node.action_value_sum[key] += correction
        self.min_max_stats.update(real_value)

    def _process_leaf_batch(self, batch_items: List[Dict[str, Any]]):
        """Run one network forward pass over every `needs_eval` item in the
        batch, then correct every item's virtual loss back to its real value."""
        pending = [item for item in batch_items if item["needs_eval"]]
        if pending:
            obs_batch = np.stack([item["obs"] for item in pending])
            mask_batch = np.stack([item["legal_mask"] for item in pending])
            device = self.value_network.device if hasattr(self.value_network, "device") else "cpu"
            with torch.no_grad():
                obs_tensor = torch.FloatTensor(obs_batch).to(device)
                mask_tensor = torch.from_numpy(mask_batch).to(device)
                logits, values = self.value_network(obs_tensor)
                policies = masked_softmax(logits, mask_tensor).cpu().numpy()
                values = values.cpu().numpy()

            w = self.config.hp_leaf_weight
            for item, policy, value in zip(pending, policies, values):
                if policy.sum() <= 0:
                    policy = item["legal_mask"].astype(np.float32) / (item["legal_mask"].sum() + 1e-8)
                node = item["node"]
                node.policy_prior = policy
                net_value = float(np.clip(value, -1.0, 1.0))
                if w > 0 and item.get("sim_state") is not None:
                    # Blend the net value with the HP-aware leaf heuristic so
                    # search is steered toward HP-preserving winning lines. Both
                    # the backup value and the stored prior (reused at max-depth
                    # revisits) use the blended value for a consistent search.
                    blended = float(np.clip((1.0 - w) * net_value
                                            + w * self._hp_leaf_value(item["sim_state"]), -1.0, 1.0))
                    node.value_prior = blended
                else:
                    node.value_prior = net_value
                item["value"] = node.value_prior
                self.statistics.leaf_evaluations += 1

        for item in batch_items:
            self._correct_virtual_loss(item["sim_path"], item["action_key_path"], item["value"])

    def _run_simulation(self):
        """Run a single MCTS simulation from root to leaf, backing up its value.

        Implemented as `_select_leaf()` + `_process_leaf_batch([item])` (a
        batch of one) so the chance-node-aware traversal logic lives in
        exactly one place, shared with `search_batched`. Applying virtual
        loss and immediately correcting it back to the real value — with no
        other simulation interleaved in between, since `search()` runs
        simulations strictly one at a time — nets out to an ordinary direct
        backup; this is behaviorally identical to the old hand-inlined
        version, just without duplicating ~70 lines of selection logic.
        """
        item = self._select_leaf()
        self._process_leaf_batch([item])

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
        return obs / (self._obs_max_vals + 1e-8)
    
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

        total_visits = node.visit_count + 1e-8

        # Forced playouts (Wu 2019 §3.3). `node.forced_playout_c` is nonzero
        # only on a search's root (see `search`/`search_batched`), scoping
        # this to the one node whose visit distribution becomes a final move
        # choice or self-play policy target. Guarantee every expanded child
        # at least sqrt(forced_playout_c * P(a) * N) visits before falling
        # back to plain PUCT argmax below, so a child whose prior is
        # slightly underrated doesn't get starved of visits before its Q can
        # be fairly measured against its siblings. `Node._get_pruned_visits`
        # strips back any visits a child received via this floor but didn't
        # earn by Q when the search's result is actually read.
        if node.forced_playout_c > 0:
            for action in legal_actions:
                key = action.value
                if key not in node.children:
                    continue
                action_idx = StsEncodings.encode_battle_action(action)
                prior = node.policy_prior[action_idx] if action_idx < len(node.policy_prior) else 0.0
                forced_min = math.sqrt(node.forced_playout_c * prior * total_visits)
                if node.action_visits[key] < forced_min:
                    return action

        best_score = -float('inf')
        best_action = None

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

    def _hp_leaf_value(self, state: sts.BattleContext) -> float:
        """HP-aware heuristic value for a NON-terminal leaf, in [-1, 1].

        Scoring the raw depth-cutoff state directly (with either a hand-crafted
        HP proxy or cpp's own `evaluate_end_state`) was tried and made things
        worse at every weight — see `MCTSConfig.hp_leaf_weight` docstring for
        why: cpp's non-terminal scoring branch has no player-HP term, so a
        static snapshot can't carry the HP signal cpp's search actually
        produces via terminal victories.

        So instead: when `leaf_rollout_sims > 0`, resolve the leaf toward a
        real (or closer-to-real) terminal state first, via a short cpp
        BattleAgent rollout, THEN score it. If that rollout reaches an actual
        terminal state, use the same terminal convention as everywhere else in
        this file (`_evaluate_terminal_state`) so the value is on the exact
        same scale as the rest of the search. Otherwise fall back to scoring
        the (now further-advanced, still imperfect) state via cpp's heuristic.
        """
        rollout_sims = self.config.leaf_rollout_sims
        if rollout_sims <= 0:
            score = sts.BattleAgent.evaluate_end_state(state)
            return float(np.tanh(score / 10.0))

        rollout_state = state.copy()
        searcher = sts.BattleAgent(rollout_state)
        searcher.search(rollout_sims)
        for action in searcher.best_action_sequence:
            if self._is_terminal(rollout_state):
                break
            action.execute(rollout_state)

        if self._is_terminal(rollout_state):
            return self._evaluate_terminal_state(rollout_state)
        score = sts.BattleAgent.evaluate_end_state(rollout_state)
        return float(np.tanh(score / 10.0))
    
    def _get_policy_vector(self, node: Node) -> np.ndarray:
        """Get policy vector based on visit counts. `node.action_visits` is
        keyed by `action.value` (see `_select_action_puct`'s docstring); decode
        each key back to a real `SearchAction` via the child's `parent_action`
        to get the encoded action index."""
        policy = np.zeros(StsEncodings.encodingInstance.battle_action_space_size)

        if node.visit_count == 0:
            return policy

        visits_map = node._get_pruned_visits()
        total_visits = sum(visits_map.values())
        if total_visits <= 0:
            return policy

        for action_key, visits in visits_map.items():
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
        """Get the action with highest (pruned) visit count (greedy). Returns
        the real `SearchAction` object (via the winning child's
        `parent_action`), not the internal `action.value` key, so callers
        can execute it directly. Delegates to `Node.get_best_action`, which
        applies policy-target pruning (see `MCTSConfig.forced_playout_c`)."""
        if not self.root or not self.root.children:
            return None
        return self.root.get_best_action()

    def get_action_with_temperature(self, temperature: float = 1.0) -> Optional[Any]:
        """Sample action proportional to (pruned) visits with temperature.
        Returns a real `SearchAction` object (see `get_best_action`)."""
        if not self.root or not self.root.children:
            return None

        pruned = self.root._get_pruned_visits()
        key_list = list(self.root.children.keys())
        visits = np.array([pruned[k] for k in key_list], dtype=np.float64)

        if temperature == 0:
            best_key = max(key_list, key=lambda k: pruned[k])
            return self.root.children[best_key].parent_action

        # Apply temperature
        visits = visits ** (1.0 / temperature)
        visits = visits / (visits.sum() + 1e-8)

        idx = self.rand_gen.choices(range(len(key_list)), weights=visits, k=1)[0]
        return self.root.children[key_list[idx]].parent_action
