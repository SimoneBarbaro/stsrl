# stsrl - AlphaZero Reinforcement Learning for Slay the Spire

RL project using AlphaZero and MCTS to learn Slay the Spire battle strategy.

## Project Status

✅ **COMPLETE** - All debugging, refactoring, and testing complete.

- **Tests**: 18/18 passing (11 hypothesis tests + 7 environment tests)
- **Bugs Fixed**: 4 critical issues identified and resolved
- **Code Quality**: Refactored with inheritance hierarchy, ready for extension
- **Next Phase**: Curriculum learning strategy documented and ready to implement

## Key Accomplishments

### 1. Bug Fixes (4/4 ✅)
- **Value Target Bug (H7)**: Fixed episode return computation with proper discounting
- **MCTS Exploration Bug (H4)**: Added epsilon-greedy exploration for unexpanded actions
- **Backup Incompleteness (H3)**: Fixed loop to include all nodes in value backup
- **NaN Probability Bug (H4)**: Added numerical stability in policy normalization

### 2. Testing Infrastructure
- 11 hypothesis-driven tests validating each bug fix
- 3 simplified test environments with ground truth
- 7 real Slay the Spire battle environment tests
- All tests passing with 100% reliability

### 3. Refactored Architecture
```
BaseTrainer (abstract)
├── train() - shared training loop  
├── _play_episode() - abstract
└── _train_network() - abstract

SimpleAlphaZeroTrainer (concrete)
├── Inherits BaseTrainer
├── Implements episode collection with MCTS
└── Implements network training with KL divergence loss
```

### 4. Real Battle Environments
- **TurnRewardBattleEnv**: +1 per turn (easiest)
- **BlockRewardBattleEnv**: Damage mitigation bonus (medium)  
- **DamageRewardBattleEnv**: Damage dealt reward (harder)
- All use real Slay the Spire simulator with deterministic battles

## Quick Start

### Run Tests
```bash
# All tests (18 total)
python -m pytest stsrl/tests/ -v

# Specific test suite
python -m pytest stsrl/tests/test_hypothesis.py -v
python -m pytest stsrl/tests/test_real_environments.py -v
```

### Test Results
```
18 passed in ~15 seconds
```

## Architecture

### Core Components

**Trainers** (`stsrl/trainer/`)
- `base_trainer.py`: Abstract base class for all trainers
- `simple_alpha_zero.py`: Main AlphaZero implementation with MCTS

**Environments** (`stsrl/environments/`)
- `battle_env.py`: Base real Slay the Spire environment
- `battle_test_envs.py`: Specialized reward functions for curriculum learning
- Simple test environments for hypothesis validation

**Testing** (`stsrl/tests/`)
- `test_hypothesis.py`: 11 tests for each bug hypothesis
- `test_real_environments.py`: 7 integration tests
- `simple_test_envs.py`: Simplified environments with ground truth

### Key Classes

**SimpleAlphaZeroTrainer**
```python
trainer = SimpleAlphaZeroTrainer(
    env=environment,
    num_actions=action_count,
    state_shape=observation_shape,
    hidden_size=128,
    learning_rate=1e-3
)

# Train
stats = trainer.train(num_episodes=100)

# Evaluate
trajectory = trainer._play_episode_trajectory()
```

**Real Battle Environments**
```python
from stsrl.environments.battle_test_envs import create_test_battle_env

# Create environment with specific reward function
env = create_test_battle_env('turn')    # Turn-based
env = create_test_battle_env('block')   # Block-based  
env = create_test_battle_env('damage')  # Damage-based
```

## Curriculum Learning Strategy

Proposed 4-phase curriculum to improve training efficiency:

**Phase 1 - Turn Reward** (10-20% win rate)
- Learn to progress through turns
- Baseline for staying alive

**Phase 2 - Block Reward** (20-35% win rate)
- Learn effective defense
- Transfer Phase 1 weights

**Phase 3 - Damage Reward** (35-50% win rate)
- Learn to deal damage
- Balance offense/defense

**Phase 4 - Full Battle** (50%+ win rate)
- Win complete battles
- Production deployment

## Project Structure

```
stsrl/
├── trainer/
│   ├── base_trainer.py         # Abstract base class
│   ├── simple_alpha_zero.py    # Main implementation
│   └── simple_test_envs.py     # Test environments
├── environments/
│   ├── battle_env.py           # Real battle env
│   ├── battle_test_envs.py     # Curriculum envs
│   └── resources/
│       └── battle_logs_easy_one_battle.log  # Test battle
├── mcts/
│   └── alpha_zero_mcts.py      # MCTS implementation
└── tests/
    ├── test_hypothesis.py      # 11 hypothesis tests
    └── test_real_environments.py # 7 integration tests
```

## Recent Changes

### Files Created
- `base_trainer.py` - Abstract trainer interface
- `battle_test_envs.py` - Real battle environments with reward variants
- `test_real_environments.py` - Integration tests
- `CURRICULUM_LEARNING_PROPOSAL.md` - Detailed 4-phase strategy
- `PROJECT_COMPLETION.md` - Project summary and metrics

### Files Modified
- `simple_alpha_zero.py` - Refactored to use BaseTrainer
- `test_hypothesis.py` - Updated for new architecture
- `README.md` - Complete rewrite

## Next Steps

1. **Implement Phase 1 Training**
   - Run TurnRewardBattleEnv for 50-100 episodes
   - Monitor turn progression and loss curves
   - Establish baselines

2. **Phase 2 Transition**
   - Load Phase 1 weights
   - Train BlockRewardBattleEnv
   - Compare to Phase 1 performance

3. **Phase 3 & 4**
   - Follow curriculum progression
   - Track win rate improvements
   - Prepare for production deployment

4. **Curriculum improvements**
   - Add progressively more complex environments from the curriculum battle logs.

## Contributing

When adding new trainers:
1. Inherit from `BaseTrainer`
2. Implement `_play_episode()` and `_train_network()`
3. Add tests in `tests/` directory
4. Update this README

When adding new environments:
1. Inherit from `StsBattleFromSavesEnvironment`
2. Implement custom `step()` for reward shaping
3. Add to `battle_test_envs.py` factory function
4. Add integration test

## References

- [AlphaZero Paper](https://arxiv.org/abs/1712.01724)
- [MCTS Algorithm](https://en.wikipedia.org/wiki/Monte_Carlo_tree_search)
- [Slay the Spire](https://www.megacrit.com/)

---

**Project Status**: ✅ Ready for Phase 1 Curriculum Learning