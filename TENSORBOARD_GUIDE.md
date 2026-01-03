# TensorBoard Visualization Guide for Curriculum Learning

## How Metrics are Organized

The curriculum learning script automatically separates metrics by phase. Each phase gets its own metric group in TensorBoard:

```
TensorBoard Scalar View:
├── phase_01_Turn_Reward_-_Learn_to_Skip_turns
│   ├── episode_len_mean
│   ├── episode_reward_max
│   ├── episode_reward_min
│   ├── episode_return_mean
│   ├── num_env_steps_sampled
│   ├── num_episodes
│   └── success_threshold
├── phase_02_Block_Reward_-_Learn_to_Defend
│   ├── episode_len_mean
│   ├── episode_return_mean
│   ├── success_threshold
│   └── ...
├── phase_03_Damage_Reward_-_Learn_to_Attack
│   └── ...
├── phase_04_Win_Reward_-_10_Battles
│   └── ...
└── (additional phases...)
```

## Viewing in TensorBoard

### Step 1: Launch TensorBoard

```bash
cd experiments
tensorboard --logdir .
```

Then open `http://localhost:6006` in your browser.

### Step 2: Navigate to Scalars

Click on the "SCALARS" tab to see all metrics.

### Step 3: Filter by Phase

Use the search/filter box at the top of the metrics list:

**To view all metrics for Phase 1:**
```
phase_01
```

**To compare episode returns across all phases:**
```
episode_return_mean
```

**To see success thresholds:**
```
success_threshold
```

## Understanding the Graphs

### episode_return_mean
- Shows the average reward per episode
- Each phase has a horizontal line (success_threshold) showing the target
- When the curve crosses this line, the agent advances to the next phase

### episode_len_mean
- Shows average episode length
- Increasing length indicates the agent is surviving longer
- In win-based phases, higher length often correlates with better performance

### Phase Progression Visualization

Because metrics are grouped by phase, you can see:
1. How long training takes in each phase
2. The trajectory of learning within each phase
3. How performance starts in new phases (typically lower due to harder task)
4. The cumulative learning progress across all phases

## Example: Reading a Phase Transition

```
Phase 1 Metrics:
- Iterations 0-50: episode_return_mean ramps from 2.0 → 8.5
- Iteration 51: episode_return_mean ≥ success_threshold (8.0) → Phase 1 Complete!

Phase 2 Metrics:
- Iteration 52: episode_return_mean drops to ~2.0 (new, harder task)
- Iterations 52-100: episode_return_mean gradually increases
- Iteration 101: episode_return_mean ≥ success_threshold (5.0) → Phase 2 Complete!
```

This pattern shows the curriculum working: the agent struggles with the new task but gradually learns and advances.

## Custom Filtering Tips

### View All Phases at Once
Filter: Leave empty or use `.`

### Compare Same Metric Across Phases
Filter: `episode_return_mean`
- Shows one line per phase, making it easy to see:
  - Which phases are harder
  - How quickly each phase improves
  - Relative difficulty progression

### Track Specific Phase Progress
Filter: `phase_02` (or any phase number)
- Shows all metrics for that phase
- Useful for debugging a specific phase

### Monitor Phase Advancement
Filter: `success_threshold`
- Shows target thresholds for all phases
- Watch as episode_return_mean crosses these lines

## Metric Definitions

| Metric | Meaning |
|--------|---------|
| `episode_return_mean` | Average total reward per episode |
| `episode_len_mean` | Average number of steps per episode |
| `episode_reward_max` | Maximum reward achieved in any episode |
| `episode_reward_min` | Minimum reward achieved in any episode |
| `num_episodes` | Total episodes completed in this phase |
| `num_env_steps_sampled` | Total environment interactions in this phase |
| `success_threshold` | Target return to advance to next phase |

## Tips for Analysis

1. **Early stopping**: If a phase plateaus below its threshold for many iterations, consider adjusting the threshold or max_episodes
2. **Curriculum effectiveness**: Compare learning curves across phases - harder phases should show steeper learning
3. **Phase difficulty**: Phases that take many iterations indicate high difficulty
4. **Distribution shift**: Watch for performance drops when advancing to new phases - this is normal
5. **Convergence**: In final phases, look for plateauing metrics indicating the agent has learned well

## Saving/Downloading Data

You can download TensorBoard data in CSV format:
1. Right-click on a graph
2. Select "Download as PNG" for images
3. Use TensorBoard plugin tools for CSV export

This allows you to create custom plots or analysis in Excel/Python.
