#!/usr/bin/env python
"""
Run hybrid reward curriculum training starting from Phase 3 checkpoint.

This script:
1. Loads the Phase 3 weights from the original curriculum
2. Runs new phases with hybrid reward signals (70% win + 30% intermediate)
3. Gradually reduces the intermediate reward and increases win focus
4. Tracks and compares results with original sparse curriculum
"""

import json
import torch
import logging
from pathlib import Path
from datetime import datetime
from stsrl.trainer.curriculum_phase_trainer import CurriculumPhaseTrainer, ExperimentConfig, ExperimentPhaseConfig

logger = logging.getLogger(__name__)

def load_checkpoint_weights(checkpoint_path: str) -> dict:
    """Load weights from a checkpoint file."""
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    return checkpoint

def run_hybrid_curriculum():
    """Run curriculum with hybrid rewards starting from Phase 3."""
    
    # Load config
    config_path = Path("resources/curriculum_hybrid_rewards.json")
    with open(config_path) as f:
        config_data = json.load(f)
    
    print(f"\n{'='*80}")
    print(f"HYBRID REWARD CURRICULUM TRAINING")
    print(f"{'='*80}")
    print(f"Experiment: {config_data['experiment_name']}")
    print(f"Description: {config_data['description']}")
    print(f"Starting from Phase: {config_data['start_from_phase']}")
    print(f"Starting checkpoint: {config_data['start_from_checkpoint']}")
    print(f"Total phases in curriculum: {len(config_data['phases'])}")
    print(f"{'='*80}\n")
    
    # Load initial weights from Phase 3
    checkpoint_path = config_data['start_from_checkpoint']
    if not Path(checkpoint_path).exists():
        print(f"ERROR: Checkpoint not found: {checkpoint_path}")
        return False
    
    print(f"Loading weights from checkpoint: {checkpoint_path}")
    initial_weights = load_checkpoint_weights(checkpoint_path)
    print(f"Loaded weights with keys: {list(initial_weights.keys())[:3]}...")
    
    # Create experiment directory
    experiment_dir = Path("experiments")
    experiment_dir.mkdir(exist_ok=True)
    
    # Create experiment config
    phases = [ExperimentPhaseConfig(**phase) for phase in config_data['phases']]
    experiment_config = ExperimentConfig(config_data['experiment_name'], phases)
    
    # Track results across phases
    all_rewards = []
    phase_results = []
    
    # Run each phase
    for phase_idx, phase_config in enumerate(phases):
        print(f"\n{'='*80}")
        print(f"PHASE {phase_idx + 1}/{len(phases)}: {phase_config.phase_name}")
        print(f"  Env Type: {phase_config.env_type}")
        print(f"  Battles: {phase_config.num_battles if phase_config.num_battles else 'all'}")
        print(f"  Success Threshold: {phase_config.success_threshold}")
        print(f"{'='*80}\n")
        
        # Create phase trainer
        trainer = CurriculumPhaseTrainer(
            phase_num=phase_config.phase_num,
            phase_name=phase_config.phase_name,
            env_type=phase_config.env_type,
            num_battles=phase_config.num_battles,
            experiment_dir=experiment_dir,
            success_threshold=phase_config.success_threshold,
            target_episodes=phase_config.target_episodes,
            max_episodes=phase_config.max_episodes
        )
        
        # Run phase (use weights from previous phase)
        episode_rewards, success, final_weights = trainer.run(initial_weights=initial_weights)
        
        # Track results
        all_rewards.extend(episode_rewards)
        avg_reward = sum(episode_rewards) / len(episode_rewards) if episode_rewards else 0
        phase_results.append({
            'phase': phase_config.phase_num,
            'name': phase_config.phase_name,
            'env_type': phase_config.env_type,
            'avg_reward': avg_reward,
            'threshold': phase_config.success_threshold,
            'success': success,
            'episodes': len(episode_rewards)
        })
        
        # Update weights for next phase
        initial_weights = final_weights
        
        if not success:
            print(f"\n[WARNING] Phase {phase_config.phase_num} did not meet threshold, continuing...")
    
    # Print final summary
    print(f"\n{'='*80}")
    print(f"HYBRID CURRICULUM TRAINING COMPLETE")
    print(f"{'='*80}\n")
    
    print("Phase Results:")
    print("-" * 80)
    for result in phase_results:
        status = "[OK] SUCCESS" if result['success'] else "[X] BELOW THRESHOLD"
        ratio = result['avg_reward'] / result['threshold'] if result['threshold'] > 0 else float('inf')
        print(f"Phase {result['phase']}: {result['name']}")
        print(f"  Avg Reward: {result['avg_reward']:.3f} (threshold: {result['threshold']:.3f}) - {ratio:.1f}x")
        print(f"  Episodes: {result['episodes']}")
        print(f"  Status: {status}")
        print()
    
    # Comparison metrics
    successful_phases = [r for r in phase_results if r['success']]
    print(f"\nSummary:")
    print(f"  Total phases: {len(phase_results)}")
    print(f"  Successful: {len(successful_phases)}")
    print(f"  Avg reward across all: {sum(r['avg_reward'] for r in phase_results) / len(phase_results) if phase_results else 0:.3f}")
    print()
    
    return True

if __name__ == "__main__":
    run_hybrid_curriculum()
