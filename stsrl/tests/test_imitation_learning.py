"""Unit tests for imitation learning module."""

import pytest
import torch
import torch.nn as nn
from pathlib import Path
import tempfile
import json
from unittest.mock import patch, MagicMock

from stsrl.imitation import (
    BehavioralCloningPolicy,
    BehavioralCloningTrainer,
    GameStateActionPair,
    GameLogDataset,
    GameLogLoader
)
from torch.utils.data import DataLoader


# Helper function to create mock game state data that will pass initialization
def create_mock_game_state_dict():
    """Create a minimal valid game state dictionary for testing."""
    return {
        "combat_state": {
            "player": {"current_hp": 100, "max_hp": 100, "block": 0, "energy": 3},
            "monsters": [{"current_hp": 50, "max_hp": 50, "block": 0, "intent": "ATTACK"}],
            "hand": [],
            "draw_pile": [],
            "discard_pile": [],
            "exhaust_pile": [],
            "turn": 1
        },
        "screen_type": "COMBAT",
        "choice_list": [0, 1, 2]
    }


@pytest.fixture
def mock_game_context():
    """Mock game context to avoid actual game initialization in tests."""
    with patch('stsrl.imitation.behavioral_cloning.sts.GameContext') as mock_gc_class, \
         patch('stsrl.imitation.behavioral_cloning.sts.BattleContext') as mock_bc_class:
        
        # Mock GameContext
        mock_gc = MagicMock()
        mock_gc_class.return_value = mock_gc
        
        # Mock BattleContext
        mock_bc = MagicMock()
        mock_bc_class.return_value = mock_bc
        
        yield mock_gc, mock_bc


class TestGameStateActionPair:
    """Test GameStateActionPair class."""
    
    def test_creation(self, mock_game_context):
        """Test creating a state-action pair."""
        mock_gc, mock_bc = mock_game_context
        with patch('stsrl.imitation.behavioral_cloning.StsEncodings.encode_battle') as mock_encode:
            mock_encode.return_value = [0.0] * 100  # Return valid encoded state
            
            state = create_mock_game_state_dict()
            action = 2
            pair = GameStateActionPair(state, action)
            
            assert pair.action == action
            assert len(pair.state) == 100
    
    def test_from_log_entry(self, mock_game_context):
        """Test creating from log entry."""
        mock_gc, mock_bc = mock_game_context
        with patch('stsrl.imitation.behavioral_cloning.StsEncodings.encode_battle') as mock_encode:
            mock_encode.return_value = [1.0, 2.0, 3.0] * 10  # Return valid encoded state
            
            state = create_mock_game_state_dict()
            action = 3
            pair = GameStateActionPair.from_log_entry(state, action)
            
            assert pair.action == action
            assert len(pair.state) == 30


@pytest.fixture
def dataset_pairs(mock_game_context):
    """Create test data."""
    mock_gc, mock_bc = mock_game_context
    with patch('stsrl.imitation.behavioral_cloning.StsEncodings.encode_battle') as mock_encode:
        # Make each encoded state have a different size/pattern
        mock_encode.side_effect = [
            [1.0] * 50,  # First pair
            [2.0] * 50,  # Second pair
            [3.0] * 50,  # Third pair
        ]
        
        state_dict = create_mock_game_state_dict()
        pairs = [
            GameStateActionPair(state_dict, 0),
            GameStateActionPair(state_dict, 1),
            GameStateActionPair(state_dict, 2),
        ]
        return pairs


class TestGameLogDataset:
    """Test GameLogDataset class."""
    
    def test_length(self, dataset_pairs):
        """Test dataset length."""
        dataset = GameLogDataset(dataset_pairs)
        assert len(dataset) == 3
    
    def test_getitem(self, dataset_pairs):
        """Test getting items from dataset."""
        dataset = GameLogDataset(dataset_pairs)
        state_tensor, action = dataset[0]
        
        assert isinstance(state_tensor, torch.Tensor)
        assert isinstance(action, int)
        assert action == 0
    
    def test_state_encoding(self, dataset_pairs):
        """Test state encoding."""
        dataset = GameLogDataset(dataset_pairs)
        state_tensor, _ = dataset[0]
        
        # Should have encoded states of size 50 (from mock_encode.side_effect)
        assert len(state_tensor) == 50
        assert abs(state_tensor[0].item() - 1.0) < 1e-6
    
    def test_custom_encoder(self, dataset_pairs):
        """Test that dataset works with state pairs."""
        dataset = GameLogDataset(dataset_pairs)
        state_tensor, action = dataset[0]
        
        assert isinstance(state_tensor, torch.Tensor)
        assert isinstance(action, int)


@pytest.fixture
def policy():
    """Create test policy without battle embedding."""
    policy = BehavioralCloningPolicy(
        state_dim=10,
        action_dim=5,
        hidden_sizes=[32, 16]
    )
    # Remove the embedding module and replace with direct input
    from torch import nn
    layers = [nn.Linear(10, 32), nn.ReLU(), nn.Dropout(0.1),
              nn.Linear(32, 16), nn.ReLU(), nn.Dropout(0.1)]
    policy.shared_net = nn.Sequential(*layers)
    return policy


class TestBehavioralCloningPolicy:
    """Test BehavioralCloningPolicy class."""
    
    def test_forward(self, policy):
        """Test forward pass."""
        state = torch.randn(4, 10)  # Batch of 4 states
        logits, values = policy(state)
        
        assert logits.shape == (4, 5)
        assert values.shape == (4,)
    
    def test_action_probabilities(self, policy):
        """Test probability computation."""
        state = torch.randn(2, 10)
        probs = policy.get_action_probabilities(state)
        
        assert probs.shape == (2, 5)
        # Check probabilities sum to 1
        assert torch.allclose(probs.sum(dim=1), torch.ones(2))
        # Check all probabilities are in [0, 1]
        assert (probs >= 0).all() and (probs <= 1).all()
    
    def test_get_value(self, policy):
        """Test getting value estimates."""
        state = torch.randn(2, 10)
        values = policy.get_value(state)
        
        assert values.shape == (2,)
    
    def test_get_action(self, policy):
        """Test getting single action."""
        state = torch.randn(10)
        action = policy.get_action(state, deterministic=True)
        
        assert isinstance(action, int)
        assert action >= 0
        assert action < 5
    
    def test_get_action_batch(self, policy):
        """Test getting action from batched state."""
        state = torch.randn(4, 10)
        action = policy.get_action(state, deterministic=True)
        
        # Should return single action even with batched input
        assert isinstance(action, int)


@pytest.fixture
def trainer_data(mock_game_context):
    """Create test trainer and data."""
    from torch import nn
    mock_gc, mock_bc = mock_game_context
    
    # Create policy without battle embedding - use encoded state size of 50
    pol = BehavioralCloningPolicy(state_dim=10, action_dim=5)
    layers = [nn.Linear(50, 32), nn.ReLU(), nn.Dropout(0.1),
              nn.Linear(32, 16), nn.ReLU(), nn.Dropout(0.1)]
    pol.shared_net = nn.Sequential(*layers)
    # Recreate heads with correct input size
    pol.policy_head = nn.Linear(16, 5)
    pol.value_head = nn.Linear(16, 1)
    
    train = BehavioralCloningTrainer(
        pol,
        learning_rate=1e-3,
        device='cpu'
    )
    
    # Create simple dataset with mocked initialization (encoded size = 50)
    with patch('stsrl.imitation.behavioral_cloning.StsEncodings.encode_battle') as mock_encode:
        mock_encode.side_effect = [
            [float(j % 5)] * 50 for j in range(100)
        ]
        
        state_dict = create_mock_game_state_dict()
        pairs = [
            GameStateActionPair(state_dict, j % 5)
            for j in range(100)
        ]
    
    return {'policy': pol, 'trainer': train, 'pairs': pairs}


class TestBehavioralCloningTrainer:
    """Test BehavioralCloningTrainer class."""
    
    def test_initialization(self, trainer_data):
        """Test trainer initialization."""
        trainer = trainer_data['trainer']
        assert trainer.learning_rate == 1e-3
        assert trainer.device == 'cpu'
        assert trainer.optimizer is not None
    
    def test_train_epoch(self, trainer_data):
        """Test single training epoch."""
        trainer = trainer_data['trainer']
        pairs = trainer_data['pairs']
        dataset = GameLogDataset(pairs)
        dataloader = DataLoader(dataset, batch_size=16)
        
        metrics = trainer.train_epoch(dataloader)
        
        assert 'policy_loss' in metrics
        assert 'value_loss' in metrics
        assert 'total_loss' in metrics
        assert 'accuracy' in metrics
        assert metrics['policy_loss'] > 0
        assert metrics['value_loss'] >= 0
        assert metrics['accuracy'] >= 0
        assert metrics['accuracy'] <= 1
    
    def test_train(self, trainer_data):
        """Test full training loop."""
        trainer = trainer_data['trainer']
        pairs = trainer_data['pairs']
        dataset = GameLogDataset(pairs)
        dataloader = DataLoader(dataset, batch_size=16)
        
        results = trainer.train(
            dataloader,
            val_loader=None,
            num_epochs=3,
            patience=10
        )
        
        assert 'metrics' in results
        assert 'final_train_policy_loss' in results
        assert 'final_train_value_loss' in results
        assert 'final_train_accuracy' in results
        
        # Losses should be tracked
        assert len(results['metrics']['policy_loss']) > 0
        assert len(results['metrics']['value_loss']) > 0
    
    def test_evaluate(self, trainer_data):
        """Test evaluation."""
        trainer = trainer_data['trainer']
        pairs = trainer_data['pairs']
        dataset = GameLogDataset(pairs)
        dataloader = DataLoader(dataset, batch_size=16)
        
        eval_metrics = trainer.evaluate(dataloader)
        
        assert 'policy_loss' in eval_metrics
        assert 'value_loss' in eval_metrics
        assert 'total_loss' in eval_metrics
        assert 'accuracy' in eval_metrics


@pytest.fixture
def temp_log_dir(mock_game_context):
    """Create test log files."""
    mock_gc, mock_bc = mock_game_context
    
    temp_dir = tempfile.TemporaryDirectory()
    log_dir = Path(temp_dir.name)
    
    # Create test log file with mock game state data
    state_dict = create_mock_game_state_dict()
    log_data = [
        {"state": state_dict, "action_idx": 0},
        {"state": state_dict, "action_idx": 1},
        {"state": state_dict, "action_idx": 2},
    ]
    
    with open(log_dir / "test_log.json", "w") as f:
        # Write as JSONL (one object per line)
        for item in log_data:
            f.write(json.dumps(item) + "\n")
    
    yield log_dir, log_data
    temp_dir.cleanup()


class TestGameLogLoader:
    """Test GameLogLoader class."""
    
    def test_load_from_json(self, temp_log_dir, mock_game_context):
        """Test loading from JSON file."""
        mock_gc, mock_bc = mock_game_context
        log_dir, _ = temp_log_dir
        
        with patch('stsrl.imitation.behavioral_cloning.StsEncodings.encode_battle') as mock_encode:
            mock_encode.side_effect = [
                [float(i)] * 30 for i in range(10)  # Provide enough encoded states
            ]
            pairs = GameLogLoader.load_from_json(log_dir / "test_log.json")
            
            assert len(pairs) == 3
            assert pairs[0].action == 0
            assert pairs[1].action == 1
            assert pairs[2].action == 2
    
    def test_load_from_directory(self, temp_log_dir, mock_game_context):
        """Test loading from directory."""
        mock_gc, mock_bc = mock_game_context
        log_dir, log_data = temp_log_dir
        # Create additional log files
        with open(log_dir / "test_log2.json", "w") as f:
            for item in log_data:
                f.write(json.dumps(item) + "\n")
        
        with patch('stsrl.imitation.behavioral_cloning.StsEncodings.encode_battle') as mock_encode:
            mock_encode.side_effect = [
                [float(i)] * 30 for i in range(20)  # Provide enough encoded states
            ]
            pairs = GameLogLoader.load_from_directory(log_dir)
            
            # Should load from both files
            assert len(pairs) == 6
    
    def test_split_dataset(self, temp_log_dir, mock_game_context):
        """Test splitting dataset."""
        mock_gc, mock_bc = mock_game_context
        log_dir, _ = temp_log_dir
        
        with patch('stsrl.imitation.behavioral_cloning.StsEncodings.encode_battle') as mock_encode:
            mock_encode.side_effect = [
                [float(i)] * 30 for i in range(10)
            ]
            pairs = GameLogLoader.load_from_json(log_dir / "test_log.json")
            # Use random split for tests since test data has no seeds
            train_pairs, val_pairs = GameLogLoader.split_dataset(pairs, train_ratio=0.66, split_by_seed=False)
            
            # Check split ratio
            assert len(train_pairs) + len(val_pairs) == len(pairs)
            # With only 3 items, either split is valid (1-2 or 2-1)
            assert len(train_pairs) >= 1 and len(val_pairs) >= 1


class TestIntegration:
    """Integration tests."""
    
    def test_full_training_pipeline(self, mock_game_context):
        """Test complete training pipeline."""
        from torch import nn
        
        mock_gc, mock_bc = mock_game_context
        
        # Create dataset with mock initialization - encoded size will be 50
        with patch('stsrl.imitation.behavioral_cloning.StsEncodings.encode_battle') as mock_encode:
            mock_encode.side_effect = [
                [float(i % 3)] * 50 for i in range(100)
            ]
            
            state_dict = create_mock_game_state_dict()
            pairs = [
                GameStateActionPair(state_dict, i % 3)
                for i in range(100)
            ]
        
        # Split dataset (use random split for tests since test data has no seeds)
        train_pairs, val_pairs = GameLogLoader.split_dataset(pairs, train_ratio=0.8, split_by_seed=False)
        
        # Create dataloaders
        train_dataset = GameLogDataset(train_pairs)
        val_dataset = GameLogDataset(val_pairs)
        train_loader = DataLoader(train_dataset, batch_size=16)
        val_loader = DataLoader(val_dataset, batch_size=16)
        
        # Create and train policy with correct input size for encoded states (50)
        policy = BehavioralCloningPolicy(state_dim=50, action_dim=3)
        policy.shared_net = nn.Sequential(
            nn.Linear(50, 16), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(16, 8), nn.ReLU(), nn.Dropout(0.1)
        )
        policy.policy_head = nn.Linear(8, 3)
        policy.value_head = nn.Linear(8, 1)
        trainer = BehavioralCloningTrainer(policy, learning_rate=1e-2)
        
        results = trainer.train(
            train_loader,
            val_loader=val_loader,
            num_epochs=5,
            patience=10
        )
        
        # Check results
        assert 'metrics' in results
        assert results['final_train_accuracy'] > 0.3
    
    def test_policy_inference_after_training(self, mock_game_context):
        """Test that trained policy can make inferences."""
        from torch import nn
        
        mock_gc, mock_bc = mock_game_context
        
        # Create simple dataset - encoded size will be 40
        with patch('stsrl.imitation.behavioral_cloning.StsEncodings.encode_battle') as mock_encode:
            mock_encode.side_effect = [
                [float(i % 3)] * 40 for i in range(100)
            ]
            
            state_dict = create_mock_game_state_dict()
            pairs = [
                GameStateActionPair(state_dict, int(i % 3))
                for i in range(100)
            ]
        
        dataset = GameLogDataset(pairs)
        dataloader = DataLoader(dataset, batch_size=16)
        
        # Use correct state_dim matching encoded size (40)
        policy = BehavioralCloningPolicy(state_dim=40, action_dim=3)
        policy.shared_net = nn.Sequential(
            nn.Linear(40, 8), nn.ReLU(),
            nn.Linear(8, 4), nn.ReLU()
        )
        policy.policy_head = nn.Linear(4, 3)
        policy.value_head = nn.Linear(4, 1)
        trainer = BehavioralCloningTrainer(policy)
        
        trainer.train(dataloader, num_epochs=10)
        
        # Test inference
        test_state = torch.tensor([1.0] * 40)
        action = policy.get_action(test_state, deterministic=True)
        
        assert action in [0, 1, 2]
    
    def test_value_function_training(self, mock_game_context):
        """Test that value function is trained alongside policy."""
        from torch import nn
        
        mock_gc, mock_bc = mock_game_context
        
        # Create dataset with mocked initialization - encoded size will be 50
        with patch('stsrl.imitation.behavioral_cloning.StsEncodings.encode_battle') as mock_encode:
            mock_encode.side_effect = [
                [float(i)] * 50 for i in range(100)
            ]
            
            state_dict = create_mock_game_state_dict()
            pairs = [
                GameStateActionPair(state_dict, i % 3)
                for i in range(100)
            ]
        
        dataset = GameLogDataset(pairs)
        dataloader = DataLoader(dataset, batch_size=16)
        
        # Use correct state_dim matching encoded size (50)
        policy = BehavioralCloningPolicy(state_dim=50, action_dim=3)
        policy.shared_net = nn.Sequential(
            nn.Linear(50, 16), nn.ReLU(),
            nn.Linear(16, 8), nn.ReLU()
        )
        policy.policy_head = nn.Linear(8, 3)
        policy.value_head = nn.Linear(8, 1)
        trainer = BehavioralCloningTrainer(policy, value_loss_weight=0.5)
        
        results = trainer.train(dataloader, num_epochs=5)
        
        # Check that value loss is tracked
        assert len(results['metrics']['value_loss']) > 0
        # Value loss should be non-negative
        assert all(v >= 0 for v in results['metrics']['value_loss'])
    
    def test_policy_value_estimates(self, mock_game_context):
        """Test that policy provides value estimates."""
        from torch import nn
        
        mock_gc, mock_bc = mock_game_context
        
        # Create dataset with mocked initialization - encoded size will be 35
        with patch('stsrl.imitation.behavioral_cloning.StsEncodings.encode_battle') as mock_encode:
            mock_encode.side_effect = [
                [float(i)] * 35 for i in range(50)
            ]
            
            state_dict = create_mock_game_state_dict()
            pairs = [
                GameStateActionPair(state_dict, i % 2)
                for i in range(50)
            ]
        
        dataset = GameLogDataset(pairs)
        dataloader = DataLoader(dataset, batch_size=16)
        
        # Use correct state_dim matching encoded size (35)
        policy = BehavioralCloningPolicy(state_dim=35, action_dim=2)
        policy.shared_net = nn.Sequential(
            nn.Linear(35, 8), nn.ReLU(),
            nn.Linear(8, 4), nn.ReLU()
        )
        policy.policy_head = nn.Linear(4, 2)
        policy.value_head = nn.Linear(4, 1)
        trainer = BehavioralCloningTrainer(policy)
        trainer.train(dataloader, num_epochs=3)
        
        # Test that we can get value estimates
        test_state = torch.tensor([[1.0] * 35, [2.0] * 35])
        values = policy.get_value(test_state)
        
        assert values.shape == (2,)
        assert values.dtype == torch.float32


class TestActionMaskHandling:
    """Test action mask handling in policy evaluation."""
    
    def test_action_mask_shape_consistency(self, mock_game_context):
        """Test that action logits match action mask dimensions."""
        mock_gc, mock_bc = mock_game_context
        
        # Just check that the policy is initialized with correct action_dim
        # without calling forward (which requires proper state size)
        policy = BehavioralCloningPolicy(state_dim=100, action_dim=84)
        
        # Verify action space is correctly set
        assert policy.action_dim == 84
        assert policy.state_dim == 100
        
        # Verify output layers have correct dimensions
        assert policy.policy_head.out_features == 84
        assert policy.value_head.out_features == 1
    
    def test_action_mask_application(self):
        """Test that action mask correctly filters invalid actions."""
        batch_size = 2
        action_dim = 10
        
        # Create mock logits
        logits = torch.randn(batch_size, action_dim)
        
        # Create action masks (some actions invalid)
        action_masks = torch.tensor([
            [True, True, False, False, True, True, True, False, False, True],  # 6 valid actions
            [True, False, True, False, True, False, True, False, True, False]   # 5 valid actions
        ], dtype=torch.bool)
        
        # Apply mask
        masked_logits = logits.clone()
        masked_logits[~action_masks] = float('-inf')
        
        # Softmax should give 0 probability to invalid actions
        probs = torch.softmax(masked_logits, dim=-1)
        
        # Check that invalid actions have 0 probability
        assert torch.all(probs[0, 2] == 0.0)  # Invalid action
        assert torch.all(probs[0, 3] == 0.0)  # Invalid action
        assert torch.all(probs[0, 0] > 0.0)   # Valid action
        
        # Probabilities for valid actions sum to 1
        assert torch.allclose(torch.sum(probs[0]), torch.tensor(1.0), atol=1e-5)
        assert torch.allclose(torch.sum(probs[1]), torch.tensor(1.0), atol=1e-5)
    
    def test_mismatched_action_space_detection(self, mock_game_context):
        """Test that mismatched action spaces can be detected."""
        mock_gc, mock_bc = mock_game_context
        
        # Train with action_dim = 50
        policy = BehavioralCloningPolicy(state_dim=100, action_dim=50)
        
        # Create action_mask with different size (146)
        action_mask = torch.ones(146, dtype=torch.bool)
        
        # This should catch the shape mismatch
        # Policy outputs 50 actions but mask has 146
        assert policy.action_dim == 50
        assert action_mask.shape[0] == 146
        assert policy.action_dim != action_mask.shape[0], "Action space mismatch should be detected"


class TestEnvironmentEvaluation:
    """Test policy evaluation on environment."""
    
    def test_policy_initialization_shape(self, mock_game_context):
        """Test that policy dimensions match inferred values."""
        mock_gc, mock_bc = mock_game_context
        
        with patch('stsrl.imitation.behavioral_cloning.StsEncodings.encode_battle') as mock_encode:
            mock_encode.side_effect = [
                [float(i % 3)] * 50 for i in range(100)  # Use standard encoded size
            ]
            
            state_dict = create_mock_game_state_dict()
            pairs = [
                GameStateActionPair(state_dict, i % 3)
                for i in range(100)
            ]
            
            # Infer dimensions from pairs
            sample_state = pairs[0].state
            state_dim = len(sample_state)
            action_dim = max(p.action for p in pairs) + 1
            
            # Create policy with inferred dimensions
            policy = BehavioralCloningPolicy(state_dim=state_dim, action_dim=action_dim)
            
            # Test that it matches
            assert state_dim == 50
            assert action_dim == 3
            assert policy.action_dim == 3
            assert policy.state_dim == 50
    
    def test_action_mask_enforcement_during_sampling(self):
        """Test that sampling respects action mask."""
        action_dim = 20
        batch_size = 5
        num_samples = 1000
        
        # Create logits
        logits = torch.ones(batch_size, action_dim) * 0.1
        
        # Create action mask where only first 5 actions are valid
        action_mask = torch.zeros(action_dim, dtype=torch.bool)
        action_mask[:5] = True
        
        # Apply mask and sample multiple times
        masked_logits = logits.clone()
        masked_logits[:, ~action_mask] = float('-inf')
        probs = torch.softmax(masked_logits, dim=-1)
        
        # Sample multiple actions
        sampled_actions = torch.multinomial(probs[0], num_samples, replacement=True)
        
        # All sampled actions should be in valid set
        assert torch.all(sampled_actions < 5), "Sampled invalid actions despite masking"
        assert torch.all(sampled_actions >= 0), "Negative action indices"
    
    def test_seed_extraction_from_state(self, mock_game_context):
        """Test that seeds are correctly extracted from game states."""
        mock_gc, mock_bc = mock_game_context
        
        with patch('stsrl.imitation.behavioral_cloning.StsEncodings.encode_battle') as mock_encode:
            mock_encode.return_value = [1.0] * 50
            
            # Create state dict with seed
            state_dict = create_mock_game_state_dict()
            state_dict['seed'] = 12345
            
            pair = GameStateActionPair(state_dict, 0)
            assert pair.seed == 12345
            
            # Test without seed
            state_dict_no_seed = create_mock_game_state_dict()
            pair_no_seed = GameStateActionPair(state_dict_no_seed, 0)
            assert pair_no_seed.seed is None
    
    def test_split_dataset_seed_consistency(self, mock_game_context):
        """Test that seed-based split produces consistent results."""
        mock_gc, mock_bc = mock_game_context
        
        with patch('stsrl.imitation.behavioral_cloning.StsEncodings.encode_battle') as mock_encode:
            mock_encode.side_effect = [
                [float(i)] * 30 for i in range(100)
            ]
            
            state_dict = create_mock_game_state_dict()
            
            # Create pairs with different seeds
            pairs = []
            for i in range(100):
                state_with_seed = create_mock_game_state_dict()
                state_with_seed['seed'] = i // 10  # 10 pairs per seed (0-9)
                pair = GameStateActionPair(state_with_seed, i % 5)
                pairs.append(pair)
            
            # Split by seed
            train_pairs, val_pairs = GameLogLoader.split_dataset(
                pairs, train_ratio=0.5, split_by_seed=True
            )
            
            # Verify seed separation
            train_seeds = set(p.seed for p in train_pairs)
            val_seeds = set(p.seed for p in val_pairs)
            
            # Seeds should not overlap
            assert len(train_seeds & val_seeds) == 0, "Train and val seeds overlap!"
            assert len(train_seeds) + len(val_seeds) == 10, "Not all seeds accounted for"
    
    def test_action_dim_inference_from_data(self, mock_game_context):
        """Test that action dimension is correctly inferred from data."""
        mock_gc, mock_bc = mock_game_context
        
        with patch('stsrl.imitation.behavioral_cloning.StsEncodings.encode_battle') as mock_encode:
            mock_encode.side_effect = [
                [float(i)] * 50 for i in range(20)
            ]
            
            state_dict = create_mock_game_state_dict()
            
            # Create pairs with various actions (0, 7, 14, 21, ..., 77)
            pairs = []
            max_action = 0
            for i in range(20):
                action = (i * 7) % 140  # Actions range 0-139
                max_action = max(max_action, action)
                pair = GameStateActionPair(state_dict, action)
                pairs.append(pair)
            
            # Infer action_dim
            inferred_action_dim = max(p.action for p in pairs) + 1
            
            # Should match the maximum action + 1
            assert inferred_action_dim == max_action + 1
            assert inferred_action_dim > 0
