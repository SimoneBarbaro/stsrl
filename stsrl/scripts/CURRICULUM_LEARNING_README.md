# Curriculum Learning with RLlib for STS Battles

This module implements curriculum learning for STS battles using RLlib (Ray), following the pattern from the [Ray curriculum learning example](https://github.com/ray-project/ray/blob/master/rllib/examples/curriculum/curriculum_learning.py).

## Overview

The curriculum learning approach progressively increases environment difficulty across multiple phases:

1. **Phase 1-3**: Foundational skills (Turn, Block, Damage rewards)
2. **Phase 4-7**: Battle competence (Win rewards with increasing battle counts)

During training, the agent automatically advances to the next phase when it achieves the success threshold on the current phase.

## Key Features

✅ **Automatic Phase Progression**: Agent advances to next phase when success threshold is met  
✅ **Phase-Separated TensorBoard Metrics**: Metrics organized by phase for better visualization  
✅ **Curriculum Config**: Easy JSON-based configuration  
✅ **Custom Callback Pattern**: Follows Ray's curriculum learning example  
✅ **Environment Integration**: Works with existing STS battle environment factory  
✅ **Distributed Training**: Supports multi-worker, multi-GPU training  
✅ **Checkpoint Management**: Saves best model automatically  

## Architecture

### Key Components

1. **`PhaseConfig`**: Configuration for a single curriculum phase
   - `phase_num`: Phase identifier
   - `phase_name`: Human-readable name
   - `env_type`: Environment type (turn, block, damage, win, etc.)
   - `num_battles`: Number of battles in the environment
   - `success_threshold`: Minimum mean return to advance to next phase
   - `min_episodes`: Minimum episodes before checking success threshold
   - `max_episodes`: Maximum episodes in the phase

2. **`CurriculumCallback`**: RLlib callback that manages phase transitions
   - Tracks current phase and training progress
   - Monitors episode returns and determines phase advancement
   - **Logs phase-separated metrics to TensorBoard** using prefixes like `phase_01_Turn_Reward_-_Learn_to_Skip_turns`
   - Updates environment configuration on all workers
   - Logs phase transitions and metrics

3. **`ray_train_curriculum_battle_model.py`**: Main training script
   - Loads configurations from JSON files
   - Sets up PPO training with custom action masking
   - Registers custom environment and catalog
   - Runs training with curriculum learning

## Configuration Files

### `ppo_curriculum_config.json`
PPO algorithm configuration:
- Resources (GPU count)
- Framework (PyTorch)
- RL Module with custom encoding for STS battles
- Training hyperparameters (learning rate, entropy coefficient)
- Environment runners configuration

### `ppo_curriculum_phases.json`
Curriculum phase definitions with 7 phases of increasing difficulty.

## Usage

### Basic Training

```bash
python stsrl/scripts/ray_train_curriculum_battle_model.py \
  --config-file resources/ppo_curriculum_config.json \
  --phases-file resources/ppo_curriculum_phases.json \
  --experiment-name "my_curriculum_experiment"
```

### With Custom Parameters

```bash
python stsrl/scripts/ray_train_curriculum_battle_model.py \
  --config-file resources/ppo_curriculum_config.json \
  --phases-file resources/ppo_curriculum_phases.json \
  --experiment-name "my_experiment" \
  --experiment-dir "experiments/my_experiments" \
  --stop-iters 1000 \
  --stop-timesteps 10000000 \
  --checkpoint-freq 20
```

## TensorBoard Metrics Organization

All metrics are **organized by phase** in TensorBoard, making it easy to see how training progresses across curriculum phases.

### Phase-Specific Metric Keys

For each phase, metrics are logged with the pattern:
```
phase_<num>_<phase_name>/<metric>
```

**Example metric keys in TensorBoard:**
- `phase_01_Turn_Reward_-_Learn_to_Skip_turns/episode_return_mean`
- `phase_01_Turn_Reward_-_Learn_to_Skip_turns/episode_len_mean`
- `phase_01_Turn_Reward_-_Learn_to_Skip_turns/success_threshold`
- `phase_02_Block_Reward_-_Learn_to_Defend/episode_return_mean`
- `phase_02_Block_Reward_-_Learn_to_Defend/episode_len_mean`
- `phase_03_Damage_Reward_-_Learn_to_Attack/episode_return_mean`
- etc.

### Viewing in TensorBoard

```bash
tensorboard --logdir experiments/
```

In TensorBoard:
1. Open the scalar plots section
2. Use the regex search to view metrics from a specific phase:
   - Filter by `phase_01` to see all Phase 1 metrics
   - Filter by `episode_return_mean` to compare returns across all phases
   - Filter by `success_threshold` to see progress relative to phase goals

### Metrics Tracked Per Phase

- **episode_return_mean**: Average return per episode
- **episode_len_mean**: Average episode length
- **success_threshold**: The target return for phase advancement
- **episode_reward_max**: Maximum episode reward
- **episode_reward_min**: Minimum episode reward
- **num_episodes**: Number of episodes in the phase
- **num_env_steps_sampled**: Total environment steps

## Output Structure

Training generates:

```
experiments/
├── curriculum_rllib_<timestamp>/
│   ├── curriculum_config.json          # Saved configuration
│   ├── best_checkpoint/                 # Best model checkpoint
│   ├── <trial_id>/                      # Ray Tune trial directory
│   │   └── events.out.tfevents.*        # TensorBoard event files
│   └── ...
```

## Phase Progression Example

```
Phase 1 (Turn Reward - 5 battles)
  ↓ (once return >= 8.0)
Phase 2 (Block Reward - 5 battles)
  ↓ (once return >= 5.0)
Phase 3 (Damage Reward - 5 battles)
  ↓ (once return >= 5.0)
Phase 4 (Win Reward - 10 battles)
  ↓ (once return >= 7.0)
Phase 5 (Win Reward - 25 battles)
  ↓ (once return >= 6.0)
Phase 6 (Win Reward - 50 battles)
  ↓ (once return >= 5.0)
Phase 7 (Win Reward - All battles)
```

## Customizing Phases

Edit `ppo_curriculum_phases.json` to customize:
1. Number and order of phases
2. Environment types for each phase
3. Number of battles per phase
4. Success thresholds
5. Episode limits

The phase names will automatically appear in TensorBoard with underscores replacing spaces.

## Environment Types

Available reward functions:
- `turn`: +1 for each turn survived (easiest, sparse reward)
- `block`: Reward based on effective blocking
- `damage`: Reward for dealing damage
- `win`: +1 for winning, -1 for losing (sparse, hardest)
- `win_block`: 0.7*win + 0.3*block (hybrid)
- `win_damage`: 0.7*win + 0.3*damage (hybrid)
- `win_block_damage`: 0.7*win + 0.15*block + 0.15*damage (balanced)

## Monitoring Training

1. **Console Output**: Phase transitions and metrics printed in real-time
2. **TensorBoard**: Phase-separated metrics visualization
3. **Log Files**: Detailed logs saved to experiment directory

## Notes

- The curriculum callback automatically updates the environment on all workers when transitioning phases
- Checkpoints are saved at regular intervals and can be used for resuming training
- The best checkpoint is saved at the end of training
- All phase configurations are logged to `curriculum_config.json` in the experiment directory
- Phase names with spaces are converted to underscores for TensorBoard compatibility
