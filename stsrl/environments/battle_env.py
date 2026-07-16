import json
import os
import random
from copy import deepcopy
from typing import Optional, Literal

import gymnasium
import gymnasium as gym
import numpy as np

from stsrl.environments.constants import PLAYER_CLASS, ASCENSION
from stsrl.game_encoding import StsEncodings
import stsrl.slaythespire as sts
import logging

logger = logging.getLogger(__name__)


class StsBattleEnvironment(gymnasium.Env):
    def __init__(self, ascension: int = ASCENSION):
        super().__init__()
        self.gc = None
        self.bc = None
        self.ascension = ascension
        self.observation_space = gym.spaces.Dict(
            {
                "observations": gym.spaces.Box(np.zeros_like(StsEncodings.nniInstance.getBattleObservationMaximums()),
                                               np.ones_like(StsEncodings.nniInstance.getBattleObservationMaximums())),
                "action_mask": gym.spaces.MultiBinary(StsEncodings.encodingInstance.battle_action_space_size),
            }
        )

        self.action_space = gym.spaces.Discrete(StsEncodings.encodingInstance.battle_action_space_size)
        self.turn = 0
        self.starting_hp = 0
        self.prev_hp = 0

    def _get_valid_action_mask(self):
        if self.bc.outcome != sts.GameOutcome.UNDECIDED:
            return np.zeros(StsEncodings.encodingInstance.battle_action_space_size, dtype=bool)

        return np.array(self.bc.get_valid_actions_mask(), dtype=bool)

    def _get_obs(self):
        return {
            "observations": np.array(StsEncodings.encode_battle(
                self.gc,
                self.bc) / StsEncodings.nniInstance.getBattleObservationMaximums(), dtype=np.float32),
            "action_mask": np.array(self.bc.get_valid_actions_mask(),
                                    dtype=bool) if self.bc.outcome == sts.BattleOutcome.UNDECIDED else np.zeros(
                StsEncodings.encodingInstance.battle_action_space_size, dtype=bool)
        }

    def _get_info(self):
        return {
            "legal_actions": [StsEncodings.encode_battle_action(a) for a in
                              self.bc.get_available_actions()] if self.bc.outcome == sts.BattleOutcome.UNDECIDED else []
        }

    def set_gc(self, gc: sts.GameContext):
        self.gc = gc

    def reset(self, seed: Optional[int] = None, options: Optional[dict] = None):
        if options is not None and "bc_json" in options:
            self.bc = sts.BattleContext()
            self.bc.init_from_json(self.gc, json.dumps(options["bc_json"]))
        elif options is None or "from_gc" not in options:
            if seed is None:
                seed = random.randint(0, 10000)
            self.gc = sts.GameContext(PLAYER_CLASS, seed, self.ascension)
            # logger.debug("Game context Reset -> %s", str(self.gc))
            self.gc.skip_battles = True
            # The walk-to-a-battle below previously drew from the *global*
            # `random` module, which `seed` never touched — so `reset(seed=X)`
            # only fixed the deck/relics (via GameContext) while the actual
            # floor/encounter/starting-HP silently depended on whatever the
            # ambient global RNG state happened to be, making "the same seed"
            # reproduce a different battle on every call. A local RNG seeded
            # by `seed` makes the whole battle (deck, floor, starting HP)
            # deterministic given `seed`, as callers reasonably expect.
            walk_rng = random.Random(seed)
            which_battle = walk_rng.randint(0, 60)
            i = 0
            while True:
                action = walk_rng.choice(self.gc.get_available_actions())
                # logger.debug("Game context available actions-> %s",
                #             ";".join([a.print_desc(self.gc) for a in self.gc.get_available_actions()]))
                # logger.debug("Game context execute action-> %s", action.print_desc(self.gc))
                self.gc.execute(action)
                # logger.debug("Game context -> %s", str(self.gc))
                if self.gc.outcome != sts.GameOutcome.UNDECIDED:
                    # This seed's deterministic walk ended the game before
                    # reaching a battle; retrying with the same seed would
                    # deterministically hit the same dead end forever, so fall
                    # back to an unseeded retry (matches the pre-existing
                    # fallback below for the analogous post-init failure).
                    return self.reset()
                if self.gc.cur_room == sts.Room.MONSTER or self.gc.cur_room == sts.Room.ELITE or self.gc.cur_room == sts.Room.BOSS:
                    i += 1
                    if i > which_battle:
                        self.gc.skip_battles = False
                if self.gc.screen_state == sts.ScreenState.BATTLE:
                    self.gc.cur_hp -= min(walk_rng.randint(0, self.gc.cur_hp), walk_rng.randint(0, self.gc.cur_hp))
                    break

        self.bc = sts.BattleContext()
        self.bc.init(self.gc)

        if self.bc.outcome != sts.BattleOutcome.UNDECIDED:
            return self.reset()

        logger.debug("Game context Reset -> %s", str(self.gc))
        logger.debug("Battle context Reset -> %s", str(self.bc))

        if seed is not None:
            self.bc.randomize_rng_counters(seed)

        observation = self._get_obs()
        info = self._get_info()
        self._reset_internal_variables()

        return observation, info

    def _reset_internal_variables(self):
        self.turn = -1
        self.starting_hp = self.bc.player.hp
        self.prev_hp = self.starting_hp

    def step(self, action: int | sts.SearchAction):
        actions = self.bc.get_available_actions()
        if not isinstance(action, sts.SearchAction):
            action = StsEncodings.decode_battle_action(action)
        # Validate action is in available actions
        if action.value not in [a.value for a in actions]:
            # If invalid do nothing
            logger.warning(f"Invalid action selected {action.print_desc(self.bc)} for game {self.bc} with valid actions {[a.print_desc(self.bc) for a in actions]}")
            return self._get_obs(), 0, False, False, self._get_info()
        if self.turn != self.bc.turn:
            self.turn = self.bc.turn
            logger.debug("Battle context -> %s", str(self.bc))

        logger.debug("Battle context available actions-> %s", ";".join([a.print_desc(self.bc) for a in actions]))
        logger.debug("Battle context execute action-> %s", action.print_desc(self.bc))

        self.bc.execute(action)

        reward = self.compute_step_reward()

        truncated = False
        terminated = False
        if self.bc.is_terminal():
            logger.debug("Battle context end state -> %s", str(self.bc))
            terminated = True
        return self._get_obs(), reward, terminated, truncated, self._get_info()

    def compute_step_reward(self):
        reward = 0
        if self.bc.is_terminal():
            if self.bc.outcome == sts.BattleOutcome.PLAYER_LOSS:
                reward = -1
            else:
                reward = (self.bc.player.hp / (self.starting_hp + 1e-9)) + (self.bc.player.max_hp / self.gc.max_hp - 1)
        # Let's try some reward for progressing battle
        elif self.turn != self.bc.turn:
            reward += (self.bc.player.hp - self.prev_hp) / self.bc.player.max_hp
            self.prev_hp = self.bc.player.hp
            for m in self.bc.monsters:
                if m.max_hp > 0:
                    reward += 0.2 * (m.max_hp - m.hp) / m.max_hp / len(self.bc.monsters)
        return reward

    def render(self) -> str:
        return str(self.bc)

    def __deepcopy__(self, memodict={}):
        # Create new instance with deepcopied pybind objects
        bc = sts.BattleContext(self.bc) if self.bc is not None else None
        gc = sts.GameContext(self.gc) if self.gc is not None else None
        new_self = StsBattleEnvironment(ascension=self.ascension)
        new_self.gc = gc
        new_self.bc = bc
        # Deepcopy all Python fields
        new_self.turn = deepcopy(self.turn, memodict)
        new_self.starting_hp = deepcopy(self.starting_hp, memodict)
        new_self.prev_hp = deepcopy(self.prev_hp, memodict)
        return new_self

class StsBattleFromSavesEnvironment(StsBattleEnvironment):
    """Environment that plays through battles given at init."""

    def __init__(self, battles):
        """
        :param battles: List of battles, each battle must be a json string representing the battle in the format of the communication mod
        """
        super().__init__()
        self.battles = battles

    def reset(self, seed: Optional[int] = None, options: Optional[dict] = None):
        if seed is not None:
            random.seed(seed)
        try:
            game_string = random.choice(self.battles)
            self.gc = sts.GameContext()
            self.gc.init_from_json(game_string)
            self.bc = sts.BattleContext()
            self.bc.init_from_json(self.gc, game_string)
        except RuntimeError as e:
            logger.warning(f"Error init from json: {e}", exc_info=e)

        logger.debug("Game context Reset -> %s", str(self.gc))
        logger.debug("Battle context Reset -> %s", str(self.bc))

        # TODO add a bit of randomization of the deck/relics here for data augmentation?

        observation = self._get_obs()
        info = self._get_info()
        self._reset_internal_variables()

        return observation, info

    def __deepcopy__(self, memodict={}):
        # Create base environment copy
        base_copy = StsBattleEnvironment.__deepcopy__(self, memodict)
        # Convert to correct type by re-instantiating
        result = StsBattleFromSavesEnvironment(deepcopy(self.battles, memodict))
        result.gc = base_copy.gc
        result.bc = base_copy.bc
        result.turn = base_copy.turn
        result.starting_hp = base_copy.starting_hp
        result.prev_hp = base_copy.prev_hp
        return result


class TurnRewardBattleEnv(StsBattleFromSavesEnvironment):
    """
    Battle environment that rewards turn progression.

    Reward: +1 when turn increases, 0 otherwise.

    **Optimal Behavior**: Keep playing (don't die) to maximize turns.
    **Expected Difficulty**: Medium - requires staying alive.
    """

    def __init__(self, battles):
        super().__init__(battles)
        self.prev_turn = 0
        self.episode_reward = 0.0

    def reset(self, seed: Optional[int] = None, options: Optional[dict] = None):
        obs, info = super().reset(seed=seed, options=options)
        self.prev_turn = self.bc.turn
        self.episode_reward = 0.0
        return obs, info

    def compute_step_reward(self):
        # Reward: +1 when turn increases
        reward = 0.0
        if self.bc.turn > self.prev_turn:
            reward = 1.0
            self.prev_turn = self.bc.turn

        self.episode_reward += reward
        return reward

    def __deepcopy__(self, memodict={}):
        # Create parent copy
        new_self = StsBattleFromSavesEnvironment.__deepcopy__(self, memodict)
        # Convert to correct type by re-instantiating
        result = TurnRewardBattleEnv(new_self.battles)
        result.gc = new_self.gc
        result.bc = new_self.bc
        result.turn = new_self.turn
        result.starting_hp = new_self.starting_hp
        result.prev_hp = new_self.prev_hp
        result.prev_turn = deepcopy(self.prev_turn, memodict)
        result.episode_reward = deepcopy(self.episode_reward, memodict)
        return result


class BlockRewardBattleEnv(StsBattleFromSavesEnvironment):
    """
    Battle environment that rewards effective blocking.

    Reward: (health_before - health_after) / max_health

    Rewards the agent for blocking damage and taking less damage.
    Penalizes taking unnecessary damage.

    **Optimal Behavior**: Block effectively to minimize damage taken.
    **Expected Difficulty**: Hard - requires learning block timing.
    """

    def __init__(self, battles):
        super().__init__(battles)
        self.prev_hp = 0
        self.episode_reward = 0.0

    def reset(self, seed: Optional[int] = None, options: Optional[dict] = None):
        obs, info = super().reset(seed=seed, options=options)
        self.prev_hp = self.bc.player.hp
        self.episode_reward = 0.0
        return obs, info

    def compute_step_reward(self):
        # Reward: positive for blocking damage, negative for taking it
        max_hp = self.bc.player.max_hp
        damage_taken = max(0, self.prev_hp - self.bc.player.hp)

        # Normalize to [-1, 1]:
        # - 0 damage taken: +1 (perfect block)
        # - max_hp damage: -1 (took everything)
        reward = 1.0 - 2.0 * (damage_taken / (max_hp + 1e-9))
        reward = max(-1.0, min(1.0, reward))

        self.episode_reward += reward
        self.prev_hp = self.bc.player.hp

        return reward

    def __deepcopy__(self, memodict={}):
        # Create parent copy
        new_self = StsBattleFromSavesEnvironment.__deepcopy__(self, memodict)
        # Convert to correct type by re-instantiating
        result = BlockRewardBattleEnv(new_self.battles)
        result.gc = new_self.gc
        result.bc = new_self.bc
        result.turn = new_self.turn
        result.starting_hp = new_self.starting_hp
        result.prev_hp = new_self.prev_hp
        result.prev_hp = deepcopy(self.prev_hp, memodict)
        result.episode_reward = deepcopy(self.episode_reward, memodict)
        return result


class DamageRewardBattleEnv(StsBattleFromSavesEnvironment):
    """
    Battle environment that rewards dealing damage.

    Reward: (enemy_max_hp - enemy_current_hp) / enemy_max_hp / num_enemies

    Rewards agent for dealing damage to enemies.

    **Optimal Behavior**: Deal damage efficiently to defeat enemies.
    **Expected Difficulty**: Medium - straightforward objective.
    """

    def __init__(self, battles):
        super().__init__(battles)
        self.prev_enemy_hp = {}
        self.episode_reward = 0.0

    def reset(self, seed: Optional[int] = None, options: Optional[dict] = None):
        obs, info = super().reset(seed=seed, options=options)
        self.prev_enemy_hp = {i: m.hp for i, m in enumerate(self.bc.monsters)}
        self.episode_reward = 0.0
        return obs, info

    def compute_step_reward(self):
        # Reward: damage dealt to enemies
        total_damage = 0.0

        for i, monster in enumerate(self.bc.monsters):
            prev_hp = self.prev_enemy_hp.get(i, monster.hp)
            damage = max(0, prev_hp - monster.hp)
            total_damage += damage
            self.prev_enemy_hp[i] = monster.hp

        # Normalize reward
        max_hp_total = sum(m.max_hp for m in self.bc.monsters) + 1e-9
        reward = total_damage / max_hp_total if max_hp_total > 0 else 0.0

        self.episode_reward += reward

        return reward

    def __deepcopy__(self, memodict={}):
        # Create parent copy
        new_self = StsBattleFromSavesEnvironment.__deepcopy__(self, memodict)
        # Convert to correct type by re-instantiating
        result = DamageRewardBattleEnv(new_self.battles)
        result.gc = new_self.gc
        result.bc = new_self.bc
        result.turn = new_self.turn
        result.starting_hp = new_self.starting_hp
        result.prev_hp = new_self.prev_hp
        result.prev_enemy_hp = deepcopy(self.prev_enemy_hp, memodict)
        result.episode_reward = deepcopy(self.episode_reward, memodict)
        return result


class WinRateBattleEnv(StsBattleFromSavesEnvironment):
    """
    Battle environment that rewards winning battles.

    Reward: +1.0 for winning, -1.0 for losing, 0.0 otherwise

    Rewards agent for defeating enemies completely.

    **Optimal Behavior**: Win battles.
    **Expected Difficulty**: Hard - requires combining all learned skills.
    """

    def __init__(self, battles):
        super().__init__(battles)
        self.episode_reward = 0.0

    def reset(self, seed: Optional[int] = None, options: Optional[dict] = None):
        obs, info = super().reset(seed=seed, options=options)
        self.episode_reward = 0.0
        return obs, info

    def compute_step_reward(self):
        reward = 0.0

        # Battle outcome
        if self.bc.outcome == sts.GameOutcome.PLAYER_VICTORY:
            reward = 1.0
        elif self.bc.outcome == sts.GameOutcome.PLAYER_LOSS:
            reward = -1.0
        # Otherwise 0.0 (battle still ongoing)

        self.episode_reward = reward

        return reward

    def __deepcopy__(self, memodict={}):
        # Create parent copy
        new_self = StsBattleFromSavesEnvironment.__deepcopy__(self, memodict)
        # Convert to correct type by re-instantiating
        result = WinRateBattleEnv(new_self.battles)
        result.gc = new_self.gc
        result.bc = new_self.bc
        result.turn = new_self.turn
        result.starting_hp = new_self.starting_hp
        result.prev_hp = new_self.prev_hp
        result.episode_reward = deepcopy(self.episode_reward, memodict)
        return result


def load_prerecorded_battle(num_battles: int | None = 1) -> list[str]:
    """Load the test battle scenario from resources."""
    battle_file = os.path.join(os.path.dirname(__file__), 'resources', 'battle_logs_A0.log')
    if not os.path.exists(battle_file):
        raise FileNotFoundError(f"Test battle file not found: {battle_file}")

    with open(battle_file, 'r') as f:
        battle_list = f.readlines()
    if num_battles is None:
        return battle_list

    return battle_list[:num_battles]


class WinBlockHybridEnv(StsBattleFromSavesEnvironment):
    """
    Battle environment combining win and block rewards.

    Reward: 0.7 * win_signal + 0.3 * block_reward

    This reduces sparsity of pure win-only rewards by incorporating block signals.
    """

    def __init__(self, battles):
        super().__init__(battles)
        self.prev_hp = 0
        self.episode_reward = 0.0

    def reset(self, seed: Optional[int] = None, options: Optional[dict] = None):
        obs, info = super().reset(seed=seed, options=options)
        self.prev_hp = self.bc.player.hp
        self.episode_reward = 0.0
        return obs, info

    def compute_step_reward(self):
        # Block component: reward effective blocking
        max_hp = self.bc.player.max_hp
        damage_taken = max(0, self.prev_hp - self.bc.player.hp)
        block_reward = 1.0 - 2.0 * (damage_taken / (max_hp + 1e-9))
        block_reward = max(-1.0, min(1.0, block_reward))

        self.prev_hp = self.bc.player.hp

        # Win component: reward winning, penalize losing
        win_reward = 0.0
        if self.bc.outcome == sts.GameOutcome.PLAYER_VICTORY:
            win_reward = 1.0
        elif self.bc.outcome == sts.GameOutcome.PLAYER_LOSS:
            win_reward = -1.0

        # Combine: prioritize wins but use block as intermediate signal
        reward = 0.7 * win_reward + 0.3 * block_reward
        self.episode_reward += reward

        return reward

    def __deepcopy__(self, memodict={}):
        new_self = StsBattleFromSavesEnvironment.__deepcopy__(self, memodict)
        result = WinBlockHybridEnv(new_self.battles)
        result.gc = new_self.gc
        result.bc = new_self.bc
        result.turn = new_self.turn
        result.starting_hp = new_self.starting_hp
        result.prev_hp = deepcopy(self.prev_hp, memodict)
        result.episode_reward = deepcopy(self.episode_reward, memodict)
        return result


class WinDamageHybridEnv(StsBattleFromSavesEnvironment):
    """
    Battle environment combining win and damage rewards.

    Reward: 0.7 * win_signal + 0.3 * damage_reward

    This reduces sparsity of pure win-only rewards by incorporating damage signals.
    """

    def __init__(self, battles):
        super().__init__(battles)
        self.prev_enemy_hp = {}
        self.episode_reward = 0.0

    def reset(self, seed: Optional[int] = None, options: Optional[dict] = None):
        obs, info = super().reset(seed=seed, options=options)
        self.prev_enemy_hp = {i: m.hp for i, m in enumerate(self.bc.monsters)}
        self.episode_reward = 0.0
        return obs, info

    def compute_step_reward(self):
        # Damage component: reward dealing damage
        total_damage = 0.0
        for i, monster in enumerate(self.bc.monsters):
            prev_hp = self.prev_enemy_hp.get(i, monster.hp)
            damage = max(0, prev_hp - monster.hp)
            total_damage += damage
            self.prev_enemy_hp[i] = monster.hp

        max_hp_total = sum(m.max_hp for m in self.bc.monsters) + 1e-9
        damage_reward = total_damage / max_hp_total if max_hp_total > 0 else 0.0

        # Win component: reward winning, penalize losing
        win_reward = 0.0
        if self.bc.outcome == sts.GameOutcome.PLAYER_VICTORY:
            win_reward = 1.0
        elif self.bc.outcome == sts.GameOutcome.PLAYER_LOSS:
            win_reward = -1.0

        # Combine: prioritize wins but use damage as intermediate signal
        reward = 0.7 * win_reward + 0.3 * damage_reward
        self.episode_reward += reward

        return reward

    def __deepcopy__(self, memodict={}):
        new_self = StsBattleFromSavesEnvironment.__deepcopy__(self, memodict)
        result = WinDamageHybridEnv(new_self.battles)
        result.gc = new_self.gc
        result.bc = new_self.bc
        result.turn = new_self.turn
        result.starting_hp = new_self.starting_hp
        result.prev_enemy_hp = deepcopy(self.prev_enemy_hp, memodict)
        result.episode_reward = deepcopy(self.episode_reward, memodict)
        return result


class WinBlockDamageHybridEnv(StsBattleFromSavesEnvironment):
    """
    Battle environment combining win, block, and damage rewards.

    Reward: 0.7 * win_signal + 0.15 * block_reward + 0.15 * damage_reward

    Balanced hybrid approach incorporating all three signals.
    """

    def __init__(self, battles):
        super().__init__(battles)
        self.prev_hp = 0
        self.prev_enemy_hp = {}
        self.episode_reward = 0.0

    def reset(self, seed: Optional[int] = None, options: Optional[dict] = None):
        obs, info = super().reset(seed=seed, options=options)
        self.prev_hp = self.bc.player.hp
        self.prev_enemy_hp = {i: m.hp for i, m in enumerate(self.bc.monsters)}
        self.episode_reward = 0.0
        return obs, info

    def compute_step_reward(self):
        # Block component
        max_hp = self.bc.player.max_hp
        damage_taken = max(0, self.prev_hp - self.bc.player.hp)
        block_reward = 1.0 - 2.0 * (damage_taken / (max_hp + 1e-9))
        block_reward = max(-1.0, min(1.0, block_reward))
        self.prev_hp = self.bc.player.hp

        # Damage component
        total_damage = 0.0
        for i, monster in enumerate(self.bc.monsters):
            prev_hp = self.prev_enemy_hp.get(i, monster.hp)
            damage = max(0, prev_hp - monster.hp)
            total_damage += damage
            self.prev_enemy_hp[i] = monster.hp

        max_hp_total = sum(m.max_hp for m in self.bc.monsters) + 1e-9
        damage_reward = total_damage / max_hp_total if max_hp_total > 0 else 0.0

        # Win component
        win_reward = 0.0
        if self.bc.outcome == sts.GameOutcome.PLAYER_VICTORY:
            win_reward = 1.0
        elif self.bc.outcome == sts.GameOutcome.PLAYER_LOSS:
            win_reward = -1.0

        # Balanced combination
        reward = 0.7 * win_reward + 0.15 * block_reward + 0.15 * damage_reward
        self.episode_reward += reward

        return reward

    def __deepcopy__(self, memodict={}):
        new_self = StsBattleFromSavesEnvironment.__deepcopy__(self, memodict)
        result = WinBlockDamageHybridEnv(new_self.battles)
        result.gc = new_self.gc
        result.bc = new_self.bc
        result.turn = new_self.turn
        result.starting_hp = new_self.starting_hp
        result.prev_hp = deepcopy(self.prev_hp, memodict)
        result.prev_enemy_hp = deepcopy(self.prev_enemy_hp, memodict)
        result.episode_reward = deepcopy(self.episode_reward, memodict)
        return result


def sts_prerecorded_battle_env_factory(
        env_type: Literal['turn', 'block', 'damage', 'win', 'win_block', 'win_damage', 'win_block_damage', 'original'] = 'turn',
        num_battles: int | None = 1) -> StsBattleFromSavesEnvironment:
    """
    Create a test battle environment.

    Args:
        env_type: Type of environment to create
            - 'turn': Reward for turn progression
            - 'block': Reward for effective blocking
            - 'damage': Reward for dealing damage
            - 'win': Reward for winning battles
            - 'win_block': 0.7*win + 0.3*block (hybrid, less sparse)
            - 'win_damage': 0.7*win + 0.3*damage (hybrid, less sparse)
            - 'win_block_damage': 0.7*win + 0.15*block + 0.15*damage (balanced)
            - 'original': Full battle environment with original rewards
        num_battles: Number of prerecorded battles to load

    Returns:
        Gymnasium environment wrapping real battle simulator
    """

    battles = load_prerecorded_battle(num_battles)

    if env_type == 'turn':
        return TurnRewardBattleEnv(battles)
    elif env_type == 'block':
        return BlockRewardBattleEnv(battles)
    elif env_type == 'damage':
        return DamageRewardBattleEnv(battles)
    elif env_type == 'win':
        return WinRateBattleEnv(battles)
    elif env_type == 'win_block':
        return WinBlockHybridEnv(battles)
    elif env_type == 'win_damage':
        return WinDamageHybridEnv(battles)
    elif env_type == 'win_block_damage':
        return WinBlockDamageHybridEnv(battles)
    elif env_type == 'original':
        # Full battle environment with original rewards
        return StsBattleFromSavesEnvironment(battles)
    else:
        raise ValueError(f"Unknown environment type: {env_type}")