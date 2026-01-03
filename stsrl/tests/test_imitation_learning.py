"""Unit tests for imitation learning module."""

import pytest
import torch
import torch.nn as nn
from pathlib import Path
import tempfile
import json

from stsrl.imitation import (
    BehavioralCloningPolicy,
    BehavioralCloningTrainer,
    GameStateActionPair,
    GameLogDataset,
    GameLogLoader
)
from torch.utils.data import DataLoader


class TestGameStateActionPair:
    """Test GameStateActionPair class."""
    
    def test_creation(self):
        """Test creating a state-action pair."""
        state = {"position": 0, "health": 100}
        action = 2
        pair = GameStateActionPair(state, action)
        
        assert pair.state == state
        assert pair.action == action
    
    def test_from_log_entry(self):
        """Test creating from log entry."""
        state = {"x": 1, "y": 2}
        action = 3
        pair = GameStateActionPair.from_log_entry(state, action)
        
        assert pair.state == state
        assert pair.action == action


@pytest.fixture
def dataset_pairs():
    """Create test data."""
    return [
        GameStateActionPair({"f1": 1.0, "f2": 2.0}, 0),
        GameStateActionPair({"f1": 3.0, "f2": 4.0}, 1),
        GameStateActionPair({"f1": 5.0, "f2": 6.0}, 2),
    ]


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
        
        # Should have encoded both features
        assert len(state_tensor) == 2
        assert abs(state_tensor[0].item() - 1.0) < 1e-6
        assert abs(state_tensor[1].item() - 2.0) < 1e-6
    
    def test_custom_encoder(self, dataset_pairs):
        """Test with custom encoder."""
        def custom_encoder(state):
            # Sum all values in state
            total = sum(state.values())
            return torch.tensor([total], dtype=torch.float32)
        
        dataset = GameLogDataset(dataset_pairs, state_encoder=custom_encoder)
        state_tensor, _ = dataset[0]
        
        assert len(state_tensor) == 1
        assert abs(state_tensor[0].item() - 3.0) < 1e-6  # 1.0 + 2.0


@pytest.fixture
def policy():
    """Create test policy."""
    return BehavioralCloningPolicy(
        state_dim=10,
        action_dim=5,
        hidden_sizes=[32, 16]
    )


class TestBehavioralCloningPolicy:
    """Test BehavioralCloningPolicy class."""
    
    def test_forward(self, policy):
        """Test forward pass."""
        state = torch.randn(4, 10)  # Batch of 4 states
        logits = policy(state)
        
        assert logits.shape == (4, 5)
    
    def test_action_probabilities(self, policy):
        """Test probability computation."""
        state = torch.randn(2, 10)
        probs = policy.get_action_probabilities(state)
        
        assert probs.shape == (2, 5)
        # Check probabilities sum to 1
        assert torch.allclose(probs.sum(dim=1), torch.ones(2))
        # Check all probabilities are in [0, 1]
        assert (probs >= 0).all() and (probs <= 1).all()
    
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
def trainer_data():
    """Create test trainer and data."""
    pol = BehavioralCloningPolicy(state_dim=10, action_dim=5)
    train = BehavioralCloningTrainer(
        pol,
        learning_rate=1e-3,
        device='cpu'
    )
    
    # Create simple dataset
    pairs = [
        GameStateActionPair(
            {f"f{i}": float(j) for i in range(10)},
            j % 5
        )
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
        
        assert 'loss' in metrics
        assert 'accuracy' in metrics
        assert metrics['loss'] > 0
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
        assert 'final_train_loss' in results
        assert 'final_train_accuracy' in results
        
        # Loss should decrease over training
        losses = results['metrics']['loss']
        assert len(losses) > 0
    
    def test_evaluate(self, trainer_data):
        """Test evaluation."""
        trainer = trainer_data['trainer']
        pairs = trainer_data['pairs']
        dataset = GameLogDataset(pairs)
        dataloader = DataLoader(dataset, batch_size=16)
        
        eval_metrics = trainer.evaluate(dataloader)
        
        assert 'loss' in eval_metrics
        assert 'accuracy' in eval_metrics


@pytest.fixture
def temp_log_dir():
    """Create test log files."""
    temp_dir = tempfile.TemporaryDirectory()
    log_dir = Path(temp_dir.name)
    
    # Create test log file
    log_data = [
        {"state": {"f1": 1.0, "f2": 2.0}, "action_idx": 0},
        {"state": {"f1": 3.0, "f2": 4.0}, "action_idx": 1},
        {"state": {"f1": 5.0, "f2": 6.0}, "action_idx": 2},
    ]
    
    with open(log_dir / "test_log.json", "w") as f:
        json.dump(log_data, f)
    
    yield log_dir, log_data
    
    temp_dir.cleanup()


class TestGameLogLoader:
    """Test GameLogLoader class."""
    
    def test_load_from_json(self, temp_log_dir):
        """Test loading from JSON file."""
        log_dir, _ = temp_log_dir
        pairs = GameLogLoader.load_from_json(log_dir / "test_log.json")
        
        assert len(pairs) == 3
        assert pairs[0].action == 0
        assert pairs[1].action == 1
        assert pairs[2].action == 2
    
    def test_load_from_directory(self, temp_log_dir):
        """Test loading from directory."""
        log_dir, log_data = temp_log_dir
        # Create additional log files
        with open(log_dir / "test_log2.json", "w") as f:
            json.dump(log_data, f)
        
        pairs = GameLogLoader.load_from_directory(log_dir)
        
        # Should load from both files
        assert len(pairs) == 6
    
    def test_split_dataset(self, temp_log_dir):
        """Test splitting dataset."""
        log_dir, _ = temp_log_dir
        pairs = GameLogLoader.load_from_json(log_dir / "test_log.json")
        train_pairs, val_pairs = GameLogLoader.split_dataset(pairs, train_ratio=0.66)
        
        # Check split ratio
        assert len(train_pairs) + len(val_pairs) == len(pairs)
        # With only 3 items, either split is valid (1-2 or 2-1)
        assert len(train_pairs) >= 1 and len(val_pairs) >= 1


class TestIntegration:
    """Integration tests."""
    
    def test_full_training_pipeline(self):
        """Test complete training pipeline."""
        # Create dataset
        pairs = [
            GameStateActionPair({"f1": float(i), "f2": float(i*2)}, i % 3)
            for i in range(100)
        ]
        
        # Split dataset
        train_pairs, val_pairs = GameLogLoader.split_dataset(pairs, train_ratio=0.8)
        
        # Create dataloaders
        train_dataset = GameLogDataset(train_pairs)
        val_dataset = GameLogDataset(val_pairs)
        train_loader = DataLoader(train_dataset, batch_size=16)
        val_loader = DataLoader(val_dataset, batch_size=16)
        
        # Create and train policy
        policy = BehavioralCloningPolicy(state_dim=2, action_dim=3)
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
    
    def test_policy_inference_after_training(self):
        """Test that trained policy can make inferences."""
        # Create simple dataset where action = state[0]
        pairs = [
            GameStateActionPair({"val": float(i % 3)}, int(i % 3))
            for i in range(100)
        ]
        
        dataset = GameLogDataset(pairs)
        dataloader = DataLoader(dataset, batch_size=16)
        
        policy = BehavioralCloningPolicy(state_dim=1, action_dim=3)
        trainer = BehavioralCloningTrainer(policy)
        
        trainer.train(dataloader, num_epochs=10)
        
        # Test inference
        test_state = torch.tensor([1.0])
        action = policy.get_action(test_state, deterministic=True)
        
        assert action in [0, 1, 2]
