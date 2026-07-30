"""
AlphaZero-style MCTS for out-of-combat (game-level) decisions: map routing,
shop, rest/campfire, card rewards, events, treasure, boss relics.

Mirrors `stsrl.mcts.alpha_zero_mcts.AlphaZeroMCTS` closely — same decision/
chance node alternation, progressive widening, PUCT selection, and batched
leaf evaluation with virtual loss. See that module's docstring for the full
rationale behind chance nodes (`sts.GameContext`'s RNG state, like
`sts.BattleContext`'s, is a deterministic function of state + actions
executed, so naive open-loop replay would let the tree "see through"
supposedly-random future events instead of averaging over them).

## Why a separate module instead of extending `AlphaZeroMCTS`

`sts.GameContext`/`sts.GameAction` have a different API shape than
`sts.BattleContext`/`sts.SearchAction` in one load-bearing way: `GameAction`
has no `submit()`/`execute_actions()` deferred-execution split (`SearchAction`
does). The battle version uses that split to queue a stochastic action against
`sim_state`, then resolve it later (at the chance node) against a freshly
randomized RNG state. `GameAction.execute(gc)` always resolves fully and
immediately, so there is nothing to queue.

The adaptation: a chance `Node` stores the *action object itself*
(`pending_action`) at creation time, without touching `sim_state`. Resolving
a visit to that chance node (`_select_chance_child`) is then simply
`sim_state.randomize_rng_counters(offset)` followed by
`node.pending_action.execute(sim_state)` — same offset-keyed, deterministically
-replayable-per-offset semantics as the battle version's `execute_actions()`
call, just without a queue in between. `GameAction` objects are plain wrapped
bits (no reference to a particular `GameContext`), so re-executing the same
action object against a different `GameContext` clone is safe.

## Battles inside a game-level simulation

A game-level simulation can transition into a battle (a `MAP_CHOICE`/combat
encounter). Expanding a full nested `AlphaZeroMCTS` battle-search inside every
game-level simulation would be combinatorially intractable (MCTS-over-MCTS).
Instead, whenever a simulated `GameContext` clone's `screen_state` becomes
`BATTLE`, the battle is resolved immediately via the same cheap, proven
per-turn re-plan loop `StsSkipbattleEnvironment` already uses
(`stsrl/environments/sts_env.py`): construct a fresh `BattleContext`, and each
turn build a `sts.BattleAgent(bc)`, search it, execute only the first action
of its plan, and repeat until the battle ends, then fold the result back via
`bc.exit_battle(gc)`. This is a real C++ heuristic search, not a scripted
policy — empirically stronger than the trained battle net per this project's
diagnostics — so it gives the game-level search a strong, fast, consistent
distribution over battle outcomes without needing a second, nested tree.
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


# A well-played (heuristic) fight the player can win ends in far fewer turns than
# this; a battle still UNDECIDED at this many turns is a genuine stalemate, so we
# bail (fold back UNDECIDED) rather than loop forever. 200 is well above any real
# fight length so it never truncates a winnable fight.
MAX_BATTLE_RESOLVE_TURNS = 200


def resolve_battle_via_heuristic(gc: sts.GameContext, sims: int,
                                 battle_json: Optional[str] = None) -> sts.BattleOutcome:
    """If `gc.screen_state == BATTLE`, resolve it immediately via the C++
    `BattleAgent` heuristic's per-turn re-plan loop (same pattern
    `StsSkipbattleEnvironment` uses — `stsrl/environments/sts_env.py`):
    build a `BattleContext`, each turn construct a `BattleAgent(bc)`,
    search it, execute only the first action of its plan, repeat until the
    battle ends, then fold back via `exit_battle`. A no-op (returns
    `UNDECIDED`) if `gc` isn't at a battle screen. Standalone so both
    `GameMCTS`'s internal simulations and real game-level self-play rollouts
    (`stsrl.trainer.game_self_play_trainer`) share one implementation.

    `battle_json`: when the battle is one *already in progress* — i.e. `gc` was
    reconstructed mid-fight from a recorded state (self-play seeding) — pass the
    recorded state JSON so the `BattleContext` is restored to the true mid-battle
    HP/deck/monsters via `init_from_json`. Without it, `bc.init(gc)` starts a
    FRESH fight from the encounter, which for a reconstructed mid-run state
    produces a degenerate, unplayable battle: `BattleAgent` returns empty action
    sequences, the fallback just ends turns, and the fight never resolves — a
    500-turn stall that hangs self-play. Leave it `None` for genuinely new
    battles entered during a game (the common case), where `bc.init(gc)` is
    correct."""
    if gc.screen_state != sts.ScreenState.BATTLE:
        return sts.BattleOutcome.UNDECIDED
    bc = sts.BattleContext()
    if battle_json is not None:
        bc.init_from_json(gc, battle_json)
    else:
        bc.init(gc)
    turns = 0
    while bc.outcome == sts.BattleOutcome.UNDECIDED and turns < MAX_BATTLE_RESOLVE_TURNS:
        searcher = sts.BattleAgent(bc)
        searcher.search(sims)
        if searcher.best_action_sequence:
            bc.execute(searcher.best_action_sequence[0])
        else:
            avail = bc.get_available_actions()
            if not avail:
                break
            bc.execute(avail[0])
        turns += 1
    if bc.outcome == sts.BattleOutcome.UNDECIDED:
        logger.warning("resolve_battle_via_heuristic: battle unresolved after %d turns "
                       "(seeded=%s) — folding back UNDECIDED", turns, battle_json is not None)
    bc.exit_battle(gc)
    return bc.outcome


@dataclass
class GameMCTSConfig:
    """Configuration for game-level MCTS search. Mirrors `alpha_zero_mcts.
    MCTSConfig` field-for-field except `max_depth` (deliberately smaller —
    unlike a battle simulation, a game-level simulation can cross multiple
    resolved battles before hitting a leaf, so depth accumulates faster and
    per-simulation cost is much higher) and the new `battle_resolve_sims`
    (search budget for the C++ `BattleAgent` heuristic used to resolve any
    battle encountered mid-simulation — see module docstring). Neither knob
    has any prior calibration data in this codebase; start cheap and measure,
    per this project's established discipline, rather than assuming the
    battle-level defaults transfer."""
    num_simulations: int = 200
    c_puct: float = 1.0
    k_pw: float = 1.0
    alpha_pw: float = 0.5
    temperature: float = 1.0
    use_progressive_widening: bool = True
    max_depth: int = 30
    seed: int = 0
    batch_inference_size: int = 32
    min_visit_threshold: int = 1
    chance_sampling_breadth: int = 4
    battle_resolve_sims: int = 200


@dataclass
class GameMCTSStatistics:
    simulations_run: int = 0
    nodes_created: int = 0
    leaf_evaluations: int = 0
    search_time: float = 0.0
    max_tree_depth: int = 0
    battles_resolved: int = 0
    win_count: int = 0
    loss_count: int = 0


class GameNode:
    """MCTS node over `GameContext` decisions. Mirrors `alpha_zero_mcts.Node`;
    the only addition is `pending_action`, used by chance nodes (see module
    docstring) since `GameAction` has no submit/queue mechanism to carry a
    deferred action across calls the way `SearchAction` does."""

    _node_counter = 0

    def __init__(self, is_chance: bool = False):
        self.node_id = GameNode._node_counter
        GameNode._node_counter += 1

        self.is_chance = is_chance
        self.children: Dict[Any, 'GameNode'] = {}
        self.parent: Optional['GameNode'] = None
        self.parent_action: Optional[Any] = None
        # Only set on chance nodes: the deferred GameAction to execute once
        # randomize_rng_counters(offset) has been applied. See module docstring.
        self.pending_action: Optional[Any] = None

        self.visit_count = 0
        self.value_sum = 0.0

        self.action_visits: Dict[Any, int] = defaultdict(int)
        self.action_value_sum: Dict[Any, float] = defaultdict(float)
        self.policy_prior: Optional[np.ndarray] = None
        self.value_prior: Optional[float] = None

        self.depth = 0

    def __repr__(self):
        avg_val = (self.value_sum / self.visit_count) if self.visit_count > 0 else 0.0
        return (f"GameNode(id={self.node_id}, visits={self.visit_count}, "
                f"value={avg_val:.3f}, children={len(self.children)})")

    def is_expanded(self) -> bool:
        return self.policy_prior is not None

    def get_q_value(self, action: Any) -> float:
        visits = self.action_visits.get(action, 0)
        if visits == 0:
            return 0.0
        return self.action_value_sum[action] / visits

    def get_best_action(self) -> Optional[Any]:
        if not self.children:
            return None
        best_key = max(self.children.keys(), key=lambda k: self.action_visits[k])
        return self.children[best_key].parent_action

    def get_action_with_temperature(self, temperature: float) -> Optional[Any]:
        if not self.children:
            return None
        visits = np.array([self.action_visits[k] for k in self.children.keys()])
        if temperature == 0:
            best_key = max(self.children.keys(), key=lambda k: self.action_visits[k])
            return self.children[best_key].parent_action
        visits = visits ** (1.0 / temperature)
        visits = visits / (visits.sum() + 1e-8)
        key_list = list(self.children.keys())
        idx = np.random.choice(len(key_list), p=visits)
        return self.children[key_list[idx]].parent_action


class GameMCTS:
    """AlphaZero-style MCTS over out-of-combat `GameContext` decisions. See
    module docstring for how this differs from `alpha_zero_mcts.AlphaZeroMCTS`
    (chance-node resolution without submit/execute_actions, and in-simulation
    battle resolution via the C++ `BattleAgent` heuristic)."""

    # Same leaf-parallelization trick as AlphaZeroMCTS — see that class.
    VIRTUAL_LOSS = -1.0

    def __init__(self, policy_value_net, config: GameMCTSConfig = None):
        self.policy_value_net = policy_value_net
        if hasattr(self.policy_value_net, "eval"):
            self.policy_value_net.eval()
        self.config = config or GameMCTSConfig()
        self.rand_gen = random.Random(self.config.seed)
        np.random.seed(self.config.seed)

        self.root: Optional[GameNode] = None
        self.root_state: Optional[sts.GameContext] = None

        self.statistics = GameMCTSStatistics()
        # Cached once — see AlphaZeroMCTS's identical caching rationale
        # (profiling showed re-fetching this per leaf-eval was ~27% of time).
        max_vals = StsEncodings.nniInstance.getObservationMaximums()
        self._obs_max_vals = np.array(max_vals, dtype=np.float32) if isinstance(max_vals, list) else max_vals
        # Width of the network's action head. The game net in this project's
        # hierarchical training pipeline is built with num_actions =
        # battle_action_space_size (see game_env_trainer.py's build_game_network
        # call and load_game_net's checkpoint-driven num_actions) — it shares
        # the wide combined action space with the battle net so a single head
        # can be warm-started/reused across both, with out-of-combat legal
        # actions occupying the low indices. Game actions are encoded into
        # that same space via StsEncodings.encode_game_action.
        self._action_space_size = StsEncodings.encodingInstance.battle_action_space_size
        self._game_action_space_size = StsEncodings.encodingInstance.game_action_space_size

        logger.debug(f"Initialized GameMCTS with config: {self.config}")

    def _get_legal_mask(self, state: sts.GameContext) -> np.ndarray:
        """`GameContext.get_valid_actions_mask()` is sized to the *narrow*
        `game_action_space_size` — the network's action head (and this
        search's policy vector) is the *wide* `battle_action_space_size`
        shared with the battle net (see `__init__`'s comment). Pad the narrow
        mask with zeros up to the wide width, exactly matching
        `StsEnvironment._get_valid_action_mask`'s out-of-combat branch
        (`stsrl/environments/sts_env.py`) — the narrow mask occupies the low
        indices, matching where `StsEncodings.encode_game_action` maps to."""
        narrow_mask = np.asarray(state.get_valid_actions_mask(), dtype=bool)
        pad = self._action_space_size - self._game_action_space_size
        if pad <= 0:
            return narrow_mask
        return np.concatenate([narrow_mask, np.zeros(pad, dtype=bool)])

    def search(self, game_context: sts.GameContext, num_simulations: int = None) -> Tuple[np.ndarray, GameNode]:
        num_simulations = num_simulations or self.config.num_simulations

        start_time = time.time()
        self.statistics = GameMCTSStatistics()

        self.root_state = sts.GameContext(game_context)
        self.root = GameNode(is_chance=False)
        self.root.depth = 0

        if self._is_terminal(self.root_state):
            return self._get_policy_vector(self.root), self.root

        self._initialize_node(self.root, self.root_state)

        for _ in range(num_simulations):
            self._run_simulation()

        self.statistics.search_time = time.time() - start_time
        self.statistics.simulations_run = num_simulations
        return self._get_policy_vector(self.root), self.root

    def search_batched(self, game_context: sts.GameContext, num_simulations: int = None,
                       batch_size: int = 16) -> Tuple[np.ndarray, GameNode]:
        """Same search as `search()`, batching leaf network evaluation across
        up to `batch_size` concurrent simulations — see `AlphaZeroMCTS.
        search_batched`'s docstring for why (per-simulation dispatch overhead
        dominates unbatched search time)."""
        num_simulations = num_simulations or self.config.num_simulations

        start_time = time.time()
        self.statistics = GameMCTSStatistics()

        self.root_state = sts.GameContext(game_context)
        self.root = GameNode(is_chance=False)
        self.root.depth = 0

        if self._is_terminal(self.root_state):
            return self._get_policy_vector(self.root), self.root

        self._initialize_node(self.root, self.root_state)

        sims_done = 0
        while sims_done < num_simulations:
            n = min(batch_size, num_simulations - sims_done)
            batch_items = [self._select_leaf() for _ in range(n)]
            self._process_leaf_batch(batch_items)
            sims_done += n

        self.statistics.search_time = time.time() - start_time
        self.statistics.simulations_run = num_simulations
        return self._get_policy_vector(self.root), self.root

    def _select_leaf(self) -> Dict[str, Any]:
        sim_state = sts.GameContext(self.root_state)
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
                        continue
                    break

            action = self._select_action_puct(node, sim_state)
            if action is None:
                break

            next_node = node.children[action.value]
            if not next_node.is_chance:
                action.execute(sim_state)
                self._resolve_battle_if_present(sim_state)
            # If next_node IS chance: leave sim_state untouched here — the
            # chance node already holds the pending action (set at expansion)
            # and resolves it itself on the next loop iteration.
            sim_path.append(next_node)
            action_key_path.append(action.value)
            node = next_node

        self._apply_virtual_loss(sim_path, action_key_path)
        self.statistics.max_tree_depth = max(self.statistics.max_tree_depth, depth)

        if self._is_terminal(sim_state):
            value = self._evaluate_terminal_state(sim_state)
            self.statistics.leaf_evaluations += 1
            if sim_state.outcome == sts.GameOutcome.PLAYER_VICTORY:
                self.statistics.win_count += 1
            else:
                self.statistics.loss_count += 1
            return {"needs_eval": False, "sim_path": sim_path, "action_key_path": action_key_path, "value": value}

        if not node.is_expanded():
            obs = self._get_state_vector(sim_state)
            legal_mask = self._get_legal_mask(sim_state)
            return {
                "needs_eval": True, "sim_path": sim_path, "action_key_path": action_key_path,
                "node": node, "obs": obs, "legal_mask": legal_mask,
            }

        value = node.value_prior if node.value_prior is not None else 0.0
        self.statistics.leaf_evaluations += 1
        return {"needs_eval": False, "sim_path": sim_path, "action_key_path": action_key_path, "value": value}

    def _expand_decision_child(self, node: GameNode, sim_state: sts.GameContext, action: Any) -> GameNode:
        """Create and return the child reached by `action` from a decision
        `node`. Detection is identical to `AlphaZeroMCTS._expand_decision_child`
        (probe-clone, execute, compare `is_same_rng_counters`). Unlike the
        battle version, a stochastic action does *not* touch `sim_state` here
        at all — it's stored on the new chance node as `pending_action` and
        resolved lazily by `_select_chance_child` (see module docstring for
        why: `GameAction` has no submit/queue split to defer against)."""
        probe = sts.GameContext(sim_state)
        action.execute(probe)
        triggers_chance = not sim_state.is_same_rng_counters(probe)

        if triggers_chance:
            child_node = GameNode(is_chance=True)
            child_node.pending_action = action
        else:
            sim_state.execute(action)
            self._resolve_battle_if_present(sim_state)
            child_node = GameNode(is_chance=False)

        child_node.depth = node.depth + 1
        child_node.parent = node
        child_node.parent_action = action
        node.children[action.value] = child_node
        return child_node

    def _select_chance_child(self, node: GameNode, sim_state: sts.GameContext) -> Optional[GameNode]:
        """Resolve a visit to a chance node. Same offset-keyed double
        progressive widening as `AlphaZeroMCTS._select_chance_child`; the
        resolution step itself is `randomize_rng_counters(offset)` followed
        by directly executing the node's stored `pending_action` (there is no
        separate `execute_actions()` call for `GameContext` — `GameAction.
        execute` always resolves fully in one call, so calling it here after
        randomizing IS the resolution step)."""
        if len(node.children) < self.config.chance_sampling_breadth:
            offset = self.rand_gen.randint(1, 100)
            sim_state.randomize_rng_counters(offset)
            node.pending_action.execute(sim_state)
            self._resolve_battle_if_present(sim_state)
            child_node = GameNode(is_chance=False)
            child_node.depth = node.depth + 1
            child_node.parent = node
            child_node.parent_action = offset
            node.children[offset] = child_node
            self.statistics.nodes_created += 1
            return child_node

        offset = self.rand_gen.choice(list(node.children.keys()))
        sim_state.randomize_rng_counters(offset)
        node.pending_action.execute(sim_state)
        self._resolve_battle_if_present(sim_state)
        return node.children[offset]

    def _resolve_battle_if_present(self, sim_state: sts.GameContext):
        """If executing a GameAction transitioned into a battle, resolve it
        immediately via the C++ BattleAgent heuristic, using the exact
        per-turn re-plan loop `StsSkipbattleEnvironment` already proves out
        (`stsrl/environments/sts_env.py`) — construct a fresh BattleContext,
        each turn build a BattleAgent(bc), search it, execute only the first
        action of its plan, repeat until the battle ends, then fold back via
        exit_battle. See module docstring for why this (not nested MCTS) is
        the tractable choice."""
        if sim_state.screen_state != sts.ScreenState.BATTLE:
            return
        resolve_battle_via_heuristic(sim_state, self.config.battle_resolve_sims)
        self.statistics.battles_resolved += 1

    def _apply_virtual_loss(self, sim_path: List[GameNode], action_key_path: List[Any]):
        for i, node in enumerate(sim_path):
            node.visit_count += 1
            node.value_sum += self.VIRTUAL_LOSS
            if i < len(action_key_path):
                key = action_key_path[i]
                node.action_visits[key] += 1
                node.action_value_sum[key] += self.VIRTUAL_LOSS

    def _correct_virtual_loss(self, sim_path: List[GameNode], action_key_path: List[Any], real_value: float):
        correction = real_value - self.VIRTUAL_LOSS
        for i, node in enumerate(sim_path):
            node.value_sum += correction
            if i < len(action_key_path):
                key = action_key_path[i]
                node.action_value_sum[key] += correction

    def _process_leaf_batch(self, batch_items: List[Dict[str, Any]]):
        pending = [item for item in batch_items if item["needs_eval"]]
        if pending:
            obs_batch = np.stack([item["obs"] for item in pending])
            mask_batch = np.stack([item["legal_mask"] for item in pending])
            device = self.policy_value_net.device if hasattr(self.policy_value_net, "device") else "cpu"
            with torch.no_grad():
                obs_tensor = torch.FloatTensor(obs_batch).to(device)
                mask_tensor = torch.from_numpy(mask_batch).to(device)
                logits, values = self.policy_value_net(obs_tensor)
                policies = masked_softmax(logits, mask_tensor).cpu().numpy()
                values = values.cpu().numpy()

            for item, policy, value in zip(pending, policies, values):
                if policy.sum() <= 0:
                    policy = item["legal_mask"].astype(np.float32) / (item["legal_mask"].sum() + 1e-8)
                node = item["node"]
                node.policy_prior = policy
                node.value_prior = float(np.clip(value, -1.0, 1.0))
                item["value"] = node.value_prior
                self.statistics.leaf_evaluations += 1

        for item in batch_items:
            self._correct_virtual_loss(item["sim_path"], item["action_key_path"], item["value"])

    def _run_simulation(self):
        item = self._select_leaf()
        self._process_leaf_batch([item])

    def _initialize_node(self, node: GameNode, state: sts.GameContext):
        if node.is_expanded():
            return
        obs = self._get_state_vector(state)
        legal_mask = self._get_legal_mask(state)

        with torch.no_grad():
            device = self.policy_value_net.device if hasattr(self.policy_value_net, 'device') else 'cpu'
            obs_tensor = torch.FloatTensor(obs).unsqueeze(0).to(device)
            mask_tensor = torch.from_numpy(legal_mask).unsqueeze(0).to(device)
            logits, value = self.policy_value_net(obs_tensor)
            policy = masked_softmax(logits, mask_tensor)[0].cpu().numpy()
            value = value[0].item()

        if policy.sum() <= 0:
            policy = legal_mask.astype(np.float32) / (legal_mask.sum() + 1e-8)

        node.policy_prior = policy
        node.value_prior = float(np.clip(value, -1.0, 1.0))

    def _get_state_vector(self, state: sts.GameContext) -> np.ndarray:
        obs = StsEncodings.encode_game(state)
        if isinstance(obs, list):
            obs = np.array(obs, dtype=np.float32)
        return obs / (self._obs_max_vals + 1e-8)

    def _select_action_puct(self, node: GameNode, state: sts.GameContext) -> Optional[Any]:
        """PUCT selection. Same `.value`-keying rationale as `AlphaZeroMCTS.
        _select_action_puct` — `GameAction` has no `__eq__`/`__hash__` either,
        and `get_available_actions()` builds fresh objects every call."""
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
            action_idx = StsEncodings.encode_game_action(action)
            prior = node.policy_prior[action_idx] if action_idx < len(node.policy_prior) else 1e-8
            exploration = self.config.c_puct * prior * math.sqrt(total_visits) / (1.0 + action_visits)
            score = q_value + exploration
            if score > best_score:
                best_score = score
                best_action = action

        return best_action

    def _sample_unexpanded_action(self, node: GameNode, state: sts.GameContext) -> Optional[Any]:
        legal_actions = state.get_available_actions()
        unexpanded = [a for a in legal_actions if a.value not in node.children]
        if not unexpanded:
            return None

        if node.policy_prior is not None:
            priorities = np.zeros(len(unexpanded))
            for i, action in enumerate(unexpanded):
                action_idx = StsEncodings.encode_game_action(action)
                if action_idx < len(node.policy_prior):
                    priorities[i] = node.policy_prior[action_idx]
            if priorities.sum() > 0:
                priorities = priorities / priorities.sum()
                idx = self.rand_gen.choices(range(len(unexpanded)), weights=priorities, k=1)[0]
                return unexpanded[idx]

        return self.rand_gen.choice(unexpanded)

    def _is_terminal(self, state: sts.GameContext) -> bool:
        return state.outcome != sts.GameOutcome.UNDECIDED

    def _evaluate_terminal_state(self, state: sts.GameContext) -> float:
        """Reuses the existing game net's own training convention instead of
        inventing a new one: the game net was trained (PPO in
        hierarchical_trainer.py) against a `final_score/1000`-scaled terminal
        reward into a tanh-bounded [-1,1] value head, so this keeps the
        search's internal value scale consistent with what the network
        already predicts."""
        return float(np.clip(state.get_final_score() / 1000.0, -1.0, 1.0))

    def _get_policy_vector(self, node: GameNode) -> np.ndarray:
        policy = np.zeros(self._action_space_size)
        if node.visit_count == 0:
            return policy
        total_visits = node.visit_count
        for action_key, visits in node.action_visits.items():
            child = node.children.get(action_key)
            if child is None or child.parent_action is None:
                continue
            action_idx = StsEncodings.encode_game_action(child.parent_action)
            if action_idx < len(policy):
                policy[action_idx] = visits / total_visits
        policy_sum = policy.sum()
        if policy_sum > 0 and abs(policy_sum - 1.0) > 1e-5:
            policy = policy / policy_sum
        return policy

    def _get_max_children(self, node: GameNode) -> int:
        if not self.config.use_progressive_widening:
            return float('inf')
        visits = max(node.visit_count, 1)
        return max(1, int(self.config.k_pw * (visits ** self.config.alpha_pw)))

    def get_best_action(self) -> Optional[Any]:
        if not self.root or not self.root.children:
            return None
        best_key = max(self.root.children.keys(), key=lambda k: self.root.action_visits[k])
        return self.root.children[best_key].parent_action

    def get_action_with_temperature(self, temperature: float = 1.0) -> Optional[Any]:
        if not self.root or not self.root.children:
            return None
        visits = np.array([self.root.action_visits[k] for k in self.root.children.keys()])
        if temperature == 0:
            best_key = max(self.root.children.keys(), key=lambda k: self.root.action_visits[k])
            return self.root.children[best_key].parent_action
        visits = visits ** (1.0 / temperature)
        visits = visits / (visits.sum() + 1e-8)
        key_list = list(self.root.children.keys())
        idx = self.rand_gen.choices(range(len(key_list)), weights=visits, k=1)[0]
        return self.root.children[key_list[idx]].parent_action
