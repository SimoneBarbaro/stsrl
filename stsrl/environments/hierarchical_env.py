import logging
from typing import Optional

import gymnasium as gym
import numpy as np
import stsrl.slaythespire as sts
from ray.rllib import MultiAgentEnv
from ray.rllib.utils.typing import MultiAgentDict

from stsrl.environments import StsEnvironment
from stsrl.game_encoding import StsEncodings

logger = logging.getLogger(__name__)


class HierarchicalStsEnvironment(StsEnvironment, MultiAgentEnv):
    def __init__(self, floor_delta_weight: float = 1.0, floor_norm: float = 20.0,
                 hp_delta_weight: float = 0.0, shop_visit_weight: float = 0.0,
                 power_card_low_hp_penalty: float = 0.0, power_card_low_hp_threshold: float = 0.5,
                 potion_use_penalty: float = 0.0, potion_use_hp_threshold: float = 0.6, **kwargs):
        StsEnvironment.__init__(self, **kwargs)
        # Dense per-step shaping for the game (manager) agent's own out-of-combat
        # decisions. Without this, the game agent only sees a sparse terminal
        # reward (0 every step except game-over) — Phase A already showed that's
        # worse than random for vanilla REINFORCE over this ~45-decision horizon.
        # floor_delta was Phase B's low-noise winner (isolates floor progress
        # from the noisier gold/kill/deck-bonus components of full score); no
        # bootstrap term is needed here since battles are played for real (not
        # resolved by a separate proxy net), so real per-battle outcomes are
        # already the lowest-noise signal available.
        self._floor_delta_weight = floor_delta_weight
        self._floor_norm = floor_norm
        # HP-preservation shaping for the game agent's own out-of-combat
        # decisions (rest-site choice, path routing, potion/relic use). Battle
        # outcomes already carry an HP-preserved reward, but that is attributed
        # to the battle_N sub-agent, not the manager — the manager itself gets
        # no signal that resting (or routing around a fight) was the right
        # call, only a sparse terminal reward dozens of decisions later. A
        # diagnostic (`diagnose_deaths.py`, seeds 1000-1019) found 100% of
        # losses are HP-attrition deaths, 16/20 still in Act 1, despite ~90%
        # battle-level win-rate — i.e. the manager is not learning to trade
        # floor progress against survivability. This term rewards the
        # fractional-HP delta directly on the manager's own steps.
        self._hp_delta_weight = hp_delta_weight
        # Map-routing shaping: a diagnostic (`check_map_routing.py`, seeds
        # 3000-3019) found the manager routes onto a SHOP node only ~53% of
        # the time it's a reachable option (vs ~87% for REST), well below the
        # C++ heuristic's own routing weights (SHOP is weighted 1/10th of REST
        # but on par with EVENT there too - shops aren't being avoided
        # *because* they're deprioritized, this is a bigger gap than that
        # ratio implies). This rewards the manager for actually entering a
        # shop room, as a cheap nudge toward using shops more (gold spent on
        # potions/relics/card-removal there may reduce downstream HP
        # attrition) without requiring per-branch alternative-tracking.
        self._shop_visit_weight = shop_visit_weight
        # Battle-agent behavioral shaping. A diagnostic
        # (`diagnose_battle_gap.py`, comparing the trained battle net's
        # greedy play against the C++ heuristic teacher on identical
        # shadowed states) found two specific defects driving the net's
        # hp_preserved gap: it plays Power cards ~6x more often than the
        # teacher would (including clearly-bad cases like buffing at low HP
        # instead of attacking/defending), and it drinks potions ~2.4x more
        # often than the teacher with no HP-threshold rationale (i.e. not
        # panic-drinking, just using them opportunistically/early). Both
        # penalties are default-off (0.0) and only ever fire on the acting
        # battle_N agent's own decisions, evaluated against its HP fraction
        # *before* the action executes.
        self._power_card_low_hp_penalty = power_card_low_hp_penalty
        self._power_card_low_hp_threshold = power_card_low_hp_threshold
        self._potion_use_penalty = potion_use_penalty
        self._potion_use_hp_threshold = potion_use_hp_threshold
        MultiAgentEnv.__init__(self)
        self._game_agent_id = "game"
        self.observation_spaces = {
            self._game_agent_id: gym.spaces.Dict({
                "observations": self.observation_space[self._game_agent_id],
                "action_mask": self.observation_space["legal_actions_mask"]
            }),
            "battle": gym.spaces.Dict({
                "observations": self.observation_space["battle"],
                "action_mask": self.observation_space["legal_actions_mask"]
            }),
        }

        self.observation_spaces.update(
            {
                f"battle_{i}": self.observation_spaces["battle"]
                for i in range(100)
            }
        )
        self.action_spaces = {
            self._game_agent_id: self.action_space,
            #"battle": self.action_space
        }

        self.action_spaces.update(
            {
                f"battle_{i}": self.action_space
                for i in range(100)
            }
        )

        self.observation_space = None  # gym.spaces.Dict(self.observation_spaces)
        self.action_space = None  # gym.spaces.Dict(self.action_spaces)
        self.agents = self.possible_agents = [self._game_agent_id] + [ f"battle_{i}" for i in range(100)]
        self._battle_agent_prefix = "battle_"
        self._battle_count = -1  # Will be incremented when a battle starts
        self._current_battle_agent_id = None  # Track the ID of the *current* battle instance

    # --- Helper to determine active agent ID ---
    def _get_current_agent_id(self) -> str:
        """Returns the ID of the agent currently controlling the environment."""
        if self.is_battle():
            # If we are in a battle but don't have a current battle ID assigned yet,
            # it means a new battle just started.
            if self._current_battle_agent_id is None:
                self._battle_count += 1
                self._current_battle_agent_id = f"{self._battle_agent_prefix}{self._battle_count}"

                self.observation_spaces[self._current_battle_agent_id] = self.observation_spaces[self._current_battle_agent_id]
                self.action_spaces[self._current_battle_agent_id] = self.action_spaces[self._current_battle_agent_id]

            return self._current_battle_agent_id
        else:
            # If we are not in battle, the game agent is active.
            # Reset the current battle ID tracker.
            self._current_battle_agent_id = None
            return self._game_agent_id

    # --- Override _get_info ---
    def _get_info(self) -> MultiAgentDict:
        """Returns info dictionary keyed by the active agent's specific ID."""
        infos = super()._get_info()  # Get base info
        active_agent_id = self._get_current_agent_id()  # Get specific ID (game or battle_N)
        return {active_agent_id: infos}

    # --- Override _get_obs ---
    def _get_obs(self) -> MultiAgentDict:
        """Returns observation dictionary keyed by the active agent's specific ID."""
        obs = super()._get_obs()  # Get base observation structure
        active_agent_id = self._get_current_agent_id()  # Get specific ID (game or battle_N)

        # Check if the active agent is a battle agent or the game agent
        if active_agent_id.startswith(self._battle_agent_prefix):
            # Ensure the underlying obs keys exist
            if "battle" in obs and "legal_actions_mask" in obs:
                return {
                    active_agent_id: {  # Use the specific battle ID (battle_N)
                        "observations": obs["battle"].astype(np.float32),
                        "action_mask": obs["legal_actions_mask"].astype(np.bool_)
                    }
                }
            else:
                logger.error(f"Warning: Missing expected keys in base observation during battle state: {obs.keys()}")
                return {}  # Handle gracefully

        elif active_agent_id == self._game_agent_id:
            if "game" in obs and "legal_actions_mask" in obs:
                return {
                    self._game_agent_id: {  # Use the game ID
                        "observations": obs["game"].astype(np.float32),
                        "action_mask": obs["legal_actions_mask"].astype(np.bool_)
                    }
                }
            else:
                logger.error(f"Warning: Missing expected keys in base observation during game state: {obs.keys()}")
                return {}  # Handle gracefully
        else:
            logger.error(f"THIS SHOULD NOT HAPPEN WHY ARE WE EVEN HERE TODO REMOVE THIS BRANCH")
            return {}  # Handle gracefully

    def reset(self, *, seed: Optional[int] = None, options: Optional[dict] = None):
        self._battle_count = -1
        self._current_battle_agent_id = None

        return super().reset(seed=seed, options=options)

    def _compute_battle_action_penalty(self, action, hp_frac_before: float) -> float:
        """Penalize specific battle-agent action categories, evaluated against
        the pre-action battle context (`self.bc`, not yet mutated by this
        step). Mirrors the action classification `diagnose_battle_gap.py`
        used (decode the battle action, then inspect `action_type` /
        `hand[source_idx].type` via the pybind11 bindings). No-op unless the
        corresponding penalty weight is non-zero."""
        if not self._power_card_low_hp_penalty and not self._potion_use_penalty:
            return 0.0
        penalty = 0.0
        raw_action = action
        if isinstance(raw_action, np.ndarray):
            raw_action = int(np.argmax(raw_action))
        try:
            decoded = StsEncodings.decode_battle_action(raw_action)
        except Exception:  # noqa: BLE001 - defensive, never block a step over this
            return 0.0

        if self._power_card_low_hp_penalty and decoded.action_type == sts.SearchActionType.CARD:
            src = decoded.source_idx
            hand = self.bc.hand
            if 0 <= src < len(hand) and hand[src].type == sts.CardType.POWER:
                if hp_frac_before < self._power_card_low_hp_threshold:
                    penalty -= self._power_card_low_hp_penalty

        if self._potion_use_penalty and decoded.action_type == sts.SearchActionType.POTION:
            if hp_frac_before > self._potion_use_hp_threshold:
                penalty -= self._potion_use_penalty

        return penalty

    def step(self, action_dict):
        # Identify the agent ID that *was* active and provided the action
        # action_dict should contain exactly one key: the ID of the agent who needs to act
        if len(action_dict) != 1:
            raise ValueError(f"Expected action_dict with exactly one agent ID, but got {action_dict.keys()}")
        agent_that_acted = list(action_dict.keys())[0]
        was_battle = self.is_battle()
        if was_battle:
            assert (self._current_battle_agent_id == agent_that_acted)
        floor_before = int(self.gc.floor_num)
        hp_frac_before = self.gc.cur_hp / max(self.gc.max_hp, 1)

        battle_action_penalty = 0.0
        if was_battle:
            # bc's own HP fraction (not gc's, which isn't updated mid-battle)
            # is the right basis for battle-agent action shaping; computed
            # *before* super().step() mutates self.bc via execute().
            bc_hp_frac_before = self.bc.player.hp / max(self.bc.player.max_hp, 1)
            battle_action_penalty = self._compute_battle_action_penalty(
                action_dict[agent_that_acted], bc_hp_frac_before)

        obs, reward, terminated, truncated, info = super(HierarchicalStsEnvironment, self).step(
            action_dict[agent_that_acted])

        if was_battle:
            reward = reward + battle_action_penalty

        # Dense floor-progress shaping, added on top of the base reward, for the
        # game agent's own (non-battle, non-terminal) steps only.
        if not was_battle and not terminated and agent_that_acted == self._game_agent_id:
            floor_after = int(self.gc.floor_num)
            reward = reward + self._floor_delta_weight * (floor_after - floor_before) / self._floor_norm
            hp_frac_after = self.gc.cur_hp / max(self.gc.max_hp, 1)
            reward = reward + self._hp_delta_weight * (hp_frac_after - hp_frac_before)
            if self.gc.screen_state == sts.ScreenState.SHOP_ROOM:
                reward = reward + self._shop_visit_weight

        # The underlying StsEnvironment already computes the correct scalar
        # reward for this transition: an HP-preserved (or -1 on loss) reward when
        # a battle ends, and the final-score reward when the whole game ends.
        # Attribute it to whoever acted. (Previously this branch overwrote the
        # HP reward with a flat -1 on *any* battle end via a mistyped string key
        # `rewards["agent_that_acted"]`, and discarded per-agent terminateds.)
        rewards = {agent_that_acted: reward}
        terminateds = {"__all__": bool(terminated)}
        truncateds = {"__all__": bool(truncated)}

        # A battle sub-episode just ended (was in battle, now not, game not over):
        # close out that battle agent's episode so RLlib stops querying it. Each
        # battle_N is its own finite sub-episode.
        battle_just_ended = was_battle and not self.is_battle()
        if battle_just_ended and not terminated:
            terminateds[agent_that_acted] = True

        # Whole game over: terminate the acting agent's sub-episode, and credit
        # the game (manager) agent with the terminal reward if a battle agent
        # acted last (death in / victory after the final battle), so the manager
        # sees the run outcome. This is a deliberately simple default — the
        # game/battle credit-assignment split is the open design question.
        if terminated:
            terminateds[agent_that_acted] = True
            if agent_that_acted != self._game_agent_id:
                rewards[self._game_agent_id] = reward

        return obs, rewards, terminateds, truncateds, info
