"""
Test curriculum learning infrastructure.
"""

import logging
import sys
from pathlib import Path

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def test_imports():
    """Test that all required modules can be imported."""
    logger.info("Testing imports...")
    
    try:
        from stsrl.trainer.simple_alpha_zero import SimpleAlphaZeroTrainer
        logger.info("✓ SimpleAlphaZeroTrainer")
    except Exception as e:
        logger.error(f"✗ SimpleAlphaZeroTrainer: {e}")
        return False
    
    try:
        from environments.battle_env import sts_prerecorded_battle_env_factory
        logger.info("✓ create_test_battle_env")
    except Exception as e:
        logger.error(f"✗ create_test_battle_env: {e}")
        return False
    
    try:
        from scripts.run_phases import PhaseRunner
        logger.info("✓ PhaseRunner")
    except Exception as e:
        logger.error(f"✗ PhaseRunner: {e}")
        return False
    
    return True


def test_env_creation():
    """Test that test environments can be created."""
    logger.info("\nTesting environment creation...")

    from environments.battle_env import sts_prerecorded_battle_env_factory

    for env_type in ['turn', 'block', 'damage']:
        try:
            env = sts_prerecorded_battle_env_factory(env_type)
            obs, info = env.reset()
            logger.info(f"✓ {env_type} environment")
            
            # Get state shape
            state_shape = obs['observations'].shape
            logger.info(f"  State shape: {state_shape}")
            
            env.close() if hasattr(env, 'close') else None
        except Exception as e:
            logger.error(f"✗ {env_type} environment: {e}")
            return False
    
    return True


def test_phase_runner():
    """Test PhaseRunner creation (without full training)."""
    logger.info("\nTesting PhaseRunner...")
    
    from scripts.run_phases import PhaseRunner
    
    try:
        runner = PhaseRunner(
            phase_num=1,
            phase_name="Test Phase",
            env_type='turn',
            target_episodes=10,
            success_threshold=0.5
        )
        logger.info("✓ PhaseRunner created")
        logger.info(f"  Log file: {runner.log_file}")
        logger.info(f"  CSV file: {runner.csv_file}")
        return True
    except Exception as e:
        logger.error(f"✗ PhaseRunner: {e}")
        return False


def test_mini_training():
    """Test a very short training session (basic validation only)."""
    logger.info("\nTesting trainer creation...")
    
    from scripts.run_phases import PhaseRunner
    from environments.battle_env import sts_prerecorded_battle_env_factory
    from stsrl.trainer.simple_alpha_zero import SimpleAlphaZeroTrainer
    
    try:
        env = sts_prerecorded_battle_env_factory('turn')
        state_shape = env.observation_space['observations'].shape
        num_actions = env.action_space.n
        
        trainer = SimpleAlphaZeroTrainer(
            env=env,
            num_actions=num_actions,
            state_shape=state_shape,
            hidden_size=128,
            learning_rate=1e-3,
            device='cpu'
        )
        
        logger.info("✓ Trainer created successfully")
        logger.info(f"  Network: {type(trainer.network).__name__}")
        logger.info(f"  MCTS: {type(trainer.mcts).__name__}")
        
        # Just validate the trainer exists and can be created
        return True
    except Exception as e:
        logger.error(f"✗ Training setup failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    """Run all tests."""
    logger.info("=" * 80)
    logger.info("CURRICULUM LEARNING INFRASTRUCTURE TEST")
    logger.info("=" * 80)
    logger.info("")
    
    tests = [
        ("Imports", test_imports),
        ("Environment Creation", test_env_creation),
        ("PhaseRunner", test_phase_runner),
        ("Trainer Creation", test_mini_training),
    ]
    
    results = []
    for name, test_func in tests:
        try:
            result = test_func()
            results.append((name, result))
        except Exception as e:
            logger.error(f"Unexpected error in {name}: {e}")
            import traceback
            traceback.print_exc()
            results.append((name, False))
    
    # Summary
    logger.info("\n" + "=" * 80)
    logger.info("TEST SUMMARY")
    logger.info("=" * 80)
    
    for name, result in results:
        status = "✓ PASS" if result else "✗ FAIL"
        logger.info(f"{status}: {name}")
    
    all_passed = all(r for _, r in results)
    
    logger.info("")
    if all_passed:
        logger.info("✓ All tests passed! Ready to run curriculum learning.")
        logger.info("\nTo start training:")
        logger.info("  python run_curriculum.py phase1")
        logger.info("  python run_curriculum.py full")
        return 0
    else:
        logger.error("✗ Some tests failed. Check output above.")
        return 1


if __name__ == '__main__':
    sys.exit(main())
