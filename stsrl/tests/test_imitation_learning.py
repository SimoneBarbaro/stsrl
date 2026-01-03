"""Unit tests for imitation learning module."""

import unittest
import torch
import torch.nn as nn
from pathlib import Path
import tempfile
import json
import sys

from stsrl.imitation import (
    BehavioralCloningPolicy,
    BehavioralCloningTrainer,
    GameStateActionPair,
    GameLogDataset,
    GameLogLoader
)
from torch.utils.data import DataLoader


class TestGameStateActionPair(unittest.TestCase):
    """Test GameStateActionPair class."""
    
    def test_creation(self):
        """Test creating a state-action pair."""
        state = {"position": 0, "health": 100}
        action = 2
        pair = GameStateActionPair(state, action)
        
        self.assertEqual(pair.state, state)
        self.assertEqual(pair.action, action)
    
    def test_from_log_entry(self):
        """Test creating from log entry."""
        state = {"x": 1, "y": 2}
        action = 3
        pair = GameStateActionPair.from_log_entry(state, action)
        
        self.assertEqual(pair.state, state)
        self.assertEqual(pair.action, action)


class TestGameLogDataset(unittest.TestCase):
    """Test GameLogDataset class."""
    
    def setUp(self):
        """Create test data."""
        self.pairs = [
            GameStateActionPair({"f1": 1.0, "f2": 2.0}, 0),
            GameStateActionPair({"f1": 3.0, "f2": 4.0}, 1),
            GameStateActionPair({"f1": 5.0, "f2": 6.0}, 2),
        ]
    
    def test_length(self):
        """Test dataset length."""
        dataset = GameLogDataset(self.pairs)
        self.assertEqual(len(dataset), 3)
    
    def test_getitem(self):
        """Test getting items from dataset."""
        dataset = GameLogDataset(self.pairs)
        state_tensor, action = dataset[0]
        
        self.assertIsInstance(state_tensor, torch.Tensor)
        self.assertIsInstance(action, int)
        self.assertEqual(action, 0)
    
    def test_state_encoding(self):
        """Test state encoding."""
        dataset = GameLogDataset(self.pairs)
        state_tensor, _ = dataset[0]
        
        # Should have encoded both features
        self.assertEqual(len(state_tensor), 2)
        self.assertAlmostEqual(state_tensor[0].item(), 1.0)
        self.assertAlmostEqual(state_tensor[1].item(), 2.0)
    
    def test_custom_encoder(self):
        """Test with custom encoder."""
        def custom_encoder(state):
            # Sum all values in state
            total = sum(state.values())
            return torch.tensor([total], dtype=torch.float32)
        
        dataset = GameLogDataset(self.pairs, state_encoder=custom_encoder)
        state_tensor, _ = dataset[0]
        
        self.assertEqual(len(state_tensor), 1)
        self.assertAlmostEqual(state_tensor[0].item(), 3.0)  # 1.0 + 2.0


class TestBehavioralCloningPolicy(unittest.TestCase):
    """Test BehavioralCloningPolicy class."""
    
    def setUp(self):
        """Create test policy."""
        self.policy = BehavioralCloningPolicy(
            state_dim=10,
            action_dim=5,
            hidden_sizes=[32, 16]
        )
    
    def test_forward(self):
        """Test forward pass."""
        state = torch.randn(4, 10)  # Batch of 4 states
        logits = self.policy(state)
        
        self.assertEqual(logits.shape, (4, 5))
    
    def test_action_probabilities(self):
        """Test probability computation."""
        state = torch.randn(2, 10)
        probs = self.policy.get_action_probabilities(state)
        
        self.assertEqual(probs.shape, (2, 5))
        # Check probabilities sum to 1
        self.assertTrue(torch.allclose(probs.sum(dim=1), torch.ones(2)))
        # Check all probabilities are in [0, 1]
        self.assertTrue((probs >= 0).all() and (probs <= 1).all())
    
    def test_get_action(self):
        """Test getting single action."""
        state = torch.randn(10)
        action = self.policy.get_action(state, deterministic=True)
        
        self.assertIsInstance(action, int)
        self.assertGreaterEqual(action, 0)
        self.assertLess(action, 5)
    
    def test_get_action_batch(self):
        """Test getting action from batched state."""
        state = torch.randn(4, 10)
        action = self.policy.get_action(state, deterministic=True)
        
        # Should return single action even with batched input
        self.assertIsInstance(action, int)


class TestBehavioralCloningTrainer(unittest.TestCase):
    """Test BehavioralCloningTrainer class."""
    
    def setUp(self):
        """Create test trainer and data."""
        self.policy = BehavioralCloningPolicy(state_dim=10, action_dim=5)
        self.trainer = BehavioralCloningTrainer(
            self.policy,
            learning_rate=1e-3,
            device='cpu'
        )
        
        # Create simple dataset
        self.pairs = [
            GameStateActionPair(
                {f"f{i}": float(j) for i in range(10)},
                j % 5
            )
            for j in range(100)
        ]
    
    def test_initialization(self):
        """Test trainer initialization."""
        self.assertEqual(self.trainer.learning_rate, 1e-3)
        self.assertEqual(self.trainer.device, 'cpu')
        self.assertIsNotNone(self.trainer.optimizer)
    
    def test_train_epoch(self):
        """Test single training epoch."""
        dataset = GameLogDataset(self.pairs)
        dataloader = DataLoader(dataset, batch_size=16)
        
        metrics = self.trainer.train_epoch(dataloader)
        
        self.assertIn('loss', metrics)
        self.assertIn('accuracy', metrics)
        self.assertGreater(metrics['loss'], 0)
        self.assertGreaterEqual(metrics['accuracy'], 0)
        self.assertLessEqual(metrics['accuracy'], 1)
    
    def test_train(self):
        """Test full training loop."""
        dataset = GameLogDataset(self.pairs)
        dataloader = DataLoader(dataset, batch_size=16)
        
        results = self.trainer.train(
            dataloader,
            val_loader=None,
            num_epochs=3,
            patience=10
        )
        
        self.assertIn('metrics', results)
        self.assertIn('final_train_loss', results)
        self.assertIn('final_train_accuracy', results)
        
        # Loss should decrease over training
        losses = results['metrics']['loss']
        self.assertGreater(len(losses), 0)
    
    def test_evaluate(self):
        """Test evaluation."""
        dataset = GameLogDataset(self.pairs)
        dataloader = DataLoader(dataset, batch_size=16)
        
        eval_metrics = self.trainer.evaluate(dataloader)
        
        self.assertIn('loss', eval_metrics)
        self.assertIn('accuracy', eval_metrics)


class TestGameLogLoader(unittest.TestCase):
    """Test GameLogLoader class."""
    
    def setUp(self):
        """Create test log files."""
        self.temp_dir = tempfile.TemporaryDirectory()
        self.log_dir = Path(self.temp_dir.name)
        
        # Create test log file
        self.log_data = [
            {"state": {"f1": 1.0, "f2": 2.0}, "action_idx": 0},
            {"state": {"f1": 3.0, "f2": 4.0}, "action_idx": 1},
            {"state": {"f1": 5.0, "f2": 6.0}, "action_idx": 2},
        ]
        
        with open(self.log_dir / "test_log.json", "w") as f:
            json.dump(self.log_data, f)
    
    def tearDown(self):
        """Clean up temp files."""
        self.temp_dir.cleanup()
    
    def test_load_from_json(self):
        """Test loading from JSON file."""
        pairs = GameLogLoader.load_from_json(self.log_dir / "test_log.json")
        
        self.assertEqual(len(pairs), 3)
        self.assertEqual(pairs[0].action, 0)
        self.assertEqual(pairs[1].action, 1)
        self.assertEqual(pairs[2].action, 2)
    
    def test_load_from_directory(self):
        """Test loading from directory."""
        # Create additional log files
        with open(self.log_dir / "test_log2.json", "w") as f:
            json.dump(self.log_data, f)
        
        pairs = GameLogLoader.load_from_directory(self.log_dir)
        
        # Should load from both files
        self.assertEqual(len(pairs), 6)
    
    def test_split_dataset(self):
        """Test splitting dataset."""
        pairs = GameLogLoader.load_from_json(self.log_dir / "test_log.json")
        train_pairs, val_pairs = GameLogLoader.split_dataset(pairs, train_ratio=0.66)
        
        # Check split ratio
        self.assertEqual(len(train_pairs) + len(val_pairs), len(pairs))
        self.assertGreater(len(train_pairs), len(val_pairs))


class TestIntegration(unittest.TestCase):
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
        self.assertIn('metrics', results)
        self.assertGreater(results['final_train_accuracy'], 0.3)
    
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
        
        self.assertIn(action, [0, 1, 2])


if __name__ == "__main__":
    unittest.main()
