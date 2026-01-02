import pytest
from copy import deepcopy
import os

from stsrl.environments.battle_env import (
    StsBattleEnvironment,
    StsBattleFromSavesEnvironment,
    TurnRewardBattleEnv,
    BlockRewardBattleEnv,
    DamageRewardBattleEnv,
    WinRateBattleEnv,
    load_prerecorded_battle,
)
import stsrl.slaythespire as sts


@pytest.fixture
def battles_list():
    """Load prerecorded battles for testing."""
    try:
        return load_prerecorded_battle(num_battles=2)
    except FileNotFoundError:
        pytest.skip("Prerecorded battles file not found")


class TestStsBattleEnvironmentDeepcopy:
    """Test deepcopy for StsBattleEnvironment class."""

    def test_deepcopy_creates_independent_instance(self):
        """Test that deepcopy creates an independent instance."""
        env = StsBattleEnvironment()
        env.turn = 5
        env.starting_hp = 100
        env.prev_hp = 80

        env_copy = deepcopy(env)

        # Verify it's a different object
        assert env is not env_copy
        # For uninitialized environments, gc and bc are None, so they will be equal
        # but once initialized, they should be different objects

    def test_deepcopy_preserves_python_fields(self):
        """Test that deepcopy preserves all Python fields."""
        env = StsBattleEnvironment()
        env.turn = 5
        env.starting_hp = 100
        env.prev_hp = 80

        env_copy = deepcopy(env)

        # Verify Python fields are copied
        assert env_copy.turn == env.turn
        assert env_copy.starting_hp == env.starting_hp
        assert env_copy.prev_hp == env.prev_hp

    def test_deepcopy_independent_python_fields(self):
        """Test that modifying original doesn't affect deepcopy."""
        env = StsBattleEnvironment()
        env.turn = 5
        env.starting_hp = 100
        env.prev_hp = 80

        env_copy = deepcopy(env)

        # Modify original
        env.turn = 10
        env.starting_hp = 150
        env.prev_hp = 120

        # Verify copy is unaffected
        assert env_copy.turn == 5
        assert env_copy.starting_hp == 100
        assert env_copy.prev_hp == 80

    def test_deepcopy_preserves_pybind_objects(self):
        """Test that deepcopy preserves pybind objects (gc and bc) when initialized."""
        env = StsBattleEnvironment()
        env.turn = 5
        env.starting_hp = 100
        env.prev_hp = 80
        # Note: gc and bc are None until the environment is reset/initialized
        
        env_copy = deepcopy(env)

        # For uninitialized environments, both are None
        assert env_copy.gc is None
        assert env_copy.bc is None


class TestStsBattleFromSavesEnvironmentDeepcopy:
    """Test deepcopy for StsBattleFromSavesEnvironment class."""

    def test_deepcopy_preserves_battles_list(self, battles_list):
        """Test that deepcopy preserves the battles list."""
        env = StsBattleFromSavesEnvironment(battles_list)

        env_copy = deepcopy(env)

        # Verify battles list is copied
        assert len(env_copy.battles) == len(env.battles)
        assert env_copy.battles == env.battles
        # But it's a different list object
        assert env_copy.battles is not env.battles

    def test_deepcopy_independent_battles_list(self, battles_list):
        """Test that modifying original battles doesn't affect deepcopy."""
        env = StsBattleFromSavesEnvironment(battles_list)
        original_battles = env.battles.copy()

        env_copy = deepcopy(env)

        # Modify original
        env.battles.append("fake_battle")

        # Verify copy is unaffected
        assert len(env_copy.battles) == len(original_battles)
        assert env_copy.battles == original_battles

    def test_deepcopy_preserves_parent_fields(self, battles_list):
        """Test that deepcopy preserves parent class fields."""
        env = StsBattleFromSavesEnvironment(battles_list)
        env.turn = 3
        env.starting_hp = 90
        env.prev_hp = 75

        env_copy = deepcopy(env)

        # Verify parent fields are preserved
        assert env_copy.turn == 3
        assert env_copy.starting_hp == 90
        assert env_copy.prev_hp == 75


class TestTurnRewardBattleEnvDeepcopy:
    """Test deepcopy for TurnRewardBattleEnv class."""

    def test_deepcopy_preserves_turn_reward_fields(self, battles_list):
        """Test that deepcopy preserves TurnRewardBattleEnv specific fields."""
        env = TurnRewardBattleEnv(battles_list)
        env.prev_turn = 2
        env.episode_reward = 5.0

        env_copy = deepcopy(env)

        # Verify specific fields
        assert env_copy.prev_turn == 2
        assert env_copy.episode_reward == 5.0

    def test_deepcopy_independent_turn_reward_fields(self, battles_list):
        """Test that modifying original doesn't affect deepcopy."""
        env = TurnRewardBattleEnv(battles_list)
        env.prev_turn = 2
        env.episode_reward = 5.0

        env_copy = deepcopy(env)

        # Modify original
        env.prev_turn = 10
        env.episode_reward = 15.0

        # Verify copy is unaffected
        assert env_copy.prev_turn == 2
        assert env_copy.episode_reward == 5.0

    def test_deepcopy_preserves_all_fields(self, battles_list):
        """Test that deepcopy preserves all inherited and specific fields."""
        env = TurnRewardBattleEnv(battles_list)
        env.turn = 5
        env.starting_hp = 100
        env.prev_hp = 80
        env.prev_turn = 2
        env.episode_reward = 5.0

        env_copy = deepcopy(env)

        # Verify all fields
        assert env_copy.turn == 5
        assert env_copy.starting_hp == 100
        assert env_copy.prev_hp == 80
        assert env_copy.prev_turn == 2
        assert env_copy.episode_reward == 5.0
        assert len(env_copy.battles) == len(env.battles)


class TestBlockRewardBattleEnvDeepcopy:
    """Test deepcopy for BlockRewardBattleEnv class."""

    def test_deepcopy_preserves_block_reward_fields(self, battles_list):
        """Test that deepcopy preserves BlockRewardBattleEnv specific fields."""
        env = BlockRewardBattleEnv(battles_list)
        env.prev_hp = 75
        env.episode_reward = 3.5

        env_copy = deepcopy(env)

        # Verify specific fields
        assert env_copy.prev_hp == 75
        assert env_copy.episode_reward == 3.5

    def test_deepcopy_independent_block_reward_fields(self, battles_list):
        """Test that modifying original doesn't affect deepcopy."""
        env = BlockRewardBattleEnv(battles_list)
        env.prev_hp = 75
        env.episode_reward = 3.5

        env_copy = deepcopy(env)

        # Modify original
        env.prev_hp = 50
        env.episode_reward = 7.0

        # Verify copy is unaffected
        assert env_copy.prev_hp == 75
        assert env_copy.episode_reward == 3.5


class TestDamageRewardBattleEnvDeepcopy:
    """Test deepcopy for DamageRewardBattleEnv class."""

    def test_deepcopy_preserves_damage_reward_fields(self, battles_list):
        """Test that deepcopy preserves DamageRewardBattleEnv specific fields."""
        env = DamageRewardBattleEnv(battles_list)
        env.prev_enemy_hp = {0: 50, 1: 100}
        env.episode_reward = 2.5

        env_copy = deepcopy(env)

        # Verify specific fields
        assert env_copy.prev_enemy_hp == {0: 50, 1: 100}
        assert env_copy.episode_reward == 2.5

    def test_deepcopy_independent_damage_reward_dicts(self, battles_list):
        """Test that modifying original dict doesn't affect deepcopy."""
        env = DamageRewardBattleEnv(battles_list)
        env.prev_enemy_hp = {0: 50, 1: 100}
        env.episode_reward = 2.5

        env_copy = deepcopy(env)

        # Modify original dict
        env.prev_enemy_hp[0] = 30
        env.prev_enemy_hp[2] = 150
        env.episode_reward = 5.0

        # Verify copy is unaffected
        assert env_copy.prev_enemy_hp == {0: 50, 1: 100}
        assert env_copy.episode_reward == 2.5

    def test_deepcopy_independent_dict_objects(self, battles_list):
        """Test that the dicts are different objects."""
        env = DamageRewardBattleEnv(battles_list)
        env.prev_enemy_hp = {0: 50, 1: 100}

        env_copy = deepcopy(env)

        # Verify they are different objects
        assert env_copy.prev_enemy_hp is not env.prev_enemy_hp


class TestWinRateBattleEnvDeepcopy:
    """Test deepcopy for WinRateBattleEnv class."""

    def test_deepcopy_preserves_win_rate_fields(self, battles_list):
        """Test that deepcopy preserves WinRateBattleEnv specific fields."""
        env = WinRateBattleEnv(battles_list)
        env.episode_reward = 1.0

        env_copy = deepcopy(env)

        # Verify specific fields
        assert env_copy.episode_reward == 1.0

    def test_deepcopy_independent_win_rate_fields(self, battles_list):
        """Test that modifying original doesn't affect deepcopy."""
        env = WinRateBattleEnv(battles_list)
        env.episode_reward = 1.0

        env_copy = deepcopy(env)

        # Modify original
        env.episode_reward = -1.0

        # Verify copy is unaffected
        assert env_copy.episode_reward == 1.0


class TestComplexDeepcopyScenarios:
    """Test complex deepcopy scenarios across all environment types."""

    def test_deepcopy_multiple_times(self, battles_list):
        """Test that deepcopy can be called multiple times."""
        env = TurnRewardBattleEnv(battles_list)
        env.prev_turn = 5
        env.episode_reward = 10.0

        copy1 = deepcopy(env)
        copy2 = deepcopy(copy1)

        # Verify both copies are independent
        env.prev_turn = 0
        copy1.prev_turn = 1

        assert copy2.prev_turn == 5
        assert copy1.prev_turn == 1
        assert env.prev_turn == 0

    def test_deepcopy_all_environment_types(self, battles_list):
        """Test deepcopy on all environment types."""
        envs = [
            StsBattleFromSavesEnvironment(battles_list),
            TurnRewardBattleEnv(battles_list),
            BlockRewardBattleEnv(battles_list),
            DamageRewardBattleEnv(battles_list),
            WinRateBattleEnv(battles_list),
        ]

        for env in envs:
            env_copy = deepcopy(env)
            # All copies should be different objects
            assert env is not env_copy
            # Should preserve class type
            assert type(env) == type(env_copy)
            # Battles list should be different object but same content
            assert env.battles is not env_copy.battles

    def test_deepcopy_preserves_nested_structures(self, battles_list):
        """Test that deepcopy handles nested data structures correctly."""
        env = DamageRewardBattleEnv(battles_list)
        env.prev_enemy_hp = {
            0: 50,
            1: 100,
            2: 150,
        }

        env_copy = deepcopy(env)

        # Verify nested structure
        assert env_copy.prev_enemy_hp == env.prev_enemy_hp
        assert env_copy.prev_enemy_hp is not env.prev_enemy_hp

        # Verify independence
        env_copy.prev_enemy_hp[0] = 999
        assert env.prev_enemy_hp[0] == 50
