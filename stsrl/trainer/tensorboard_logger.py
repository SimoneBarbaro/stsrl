"""
TensorBoard logging utilities for AlphaZero training.

Tracks:
- Loss curves (policy, value, total)
- Win rates and game statistics
- MCTS statistics (tree depth, node count, search time)
- Network weights and gradients
- Learning rate schedules
- Hyperparameter configurations
"""

import logging
from pathlib import Path
from typing import Dict, List, Optional
import json

import numpy as np

try:
    from torch.utils.tensorboard import SummaryWriter
    HAS_TENSORBOARD = True
except ImportError:
    HAS_TENSORBOARD = False
    SummaryWriter = None

logger = logging.getLogger(__name__)


class TensorBoardLogger:
    """Wrapper around TensorBoard SummaryWriter with convenience methods."""
    
    def __init__(self, log_dir: Path = Path("./runs"), name: str = "alpha_zero"):
        """Initialize TensorBoard logger.
        
        Args:
            log_dir: Directory for tensorboard logs
            name: Experiment name
        """
        if not HAS_TENSORBOARD:
            logger.warning("TensorBoard not available, logging disabled")
            self.enabled = False
            self.writer = None
            return
        
        self.enabled = True
        log_dir = Path(log_dir)
        log_dir.mkdir(parents=True, exist_ok=True)
        
        self.writer = SummaryWriter(str(log_dir / name))
        logger.info(f"TensorBoard logger initialized at {log_dir / name}")
    
    def log_scalar(self, tag: str, value: float, step: int):
        """Log scalar value."""
        if not self.enabled:
            return
        self.writer.add_scalar(tag, value, step)
    
    def log_scalars(self, main_tag: str, tag_scalar_dict: Dict[str, float], step: int):
        """Log multiple scalar values."""
        if not self.enabled:
            return
        self.writer.add_scalars(main_tag, tag_scalar_dict, step)
    
    def log_histogram(self, tag: str, values, step: int):
        """Log histogram of values."""
        if not self.enabled:
            return
        self.writer.add_histogram(tag, values, step)
    
    def log_text(self, tag: str, text: str, step: int):
        """Log text."""
        if not self.enabled:
            return
        self.writer.add_text(tag, text, step)
    
    def log_hparams(self, hparams: Dict, metrics: Dict[str, float]):
        """Log hyperparameters and final metrics."""
        if not self.enabled:
            return
        # Filter out non-scalar hyperparameters
        scalar_hparams = {}
        for k, v in hparams.items():
            if isinstance(v, (int, float, bool)):
                scalar_hparams[k] = v
        try:
            self.writer.add_hparams(scalar_hparams, metrics)
        except Exception as e:
            logger.warning(f"Could not log hparams: {e}")
    
    def flush(self):
        """Flush writer."""
        if self.enabled:
            self.writer.flush()
    
    def close(self):
        """Close writer."""
        if self.enabled:
            self.writer.close()
    
    def __enter__(self):
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()


class TrainingMetricsTracker:
    """Tracks training metrics and logs to tensorboard."""
    
    def __init__(self, tb_logger: TensorBoardLogger):
        """Initialize tracker.
        
        Args:
            tb_logger: TensorBoard logger instance
        """
        self.tb = tb_logger
        self.iteration = 0
        
        # Current iteration metrics
        self.metrics: Dict[str, float] = {}
        self.metric_history: Dict[str, List[float]] = {}
    
    def log_training_step(self, 
                         policy_loss: float,
                         value_loss: float,
                         total_loss: float,
                         learning_rate: float = None,
                         gradient_norm: float = None):
        """Log training step metrics."""
        self.metrics['policy_loss'] = policy_loss
        self.metrics['value_loss'] = value_loss
        self.metrics['total_loss'] = total_loss
        
        self.tb.log_scalar('loss/policy', policy_loss, self.iteration)
        self.tb.log_scalar('loss/value', value_loss, self.iteration)
        self.tb.log_scalar('loss/total', total_loss, self.iteration)
        
        if learning_rate is not None:
            self.tb.log_scalar('optimizer/learning_rate', learning_rate, self.iteration)
        
        if gradient_norm is not None:
            self.tb.log_scalar('optimizer/gradient_norm', gradient_norm, self.iteration)
        
        self._track_metric('policy_loss', policy_loss)
        self._track_metric('value_loss', value_loss)
        self._track_metric('total_loss', total_loss)
    
    def log_self_play_stats(self,
                           num_episodes: int,
                           avg_episode_length: float,
                           win_rate: float,
                           avg_reward: float):
        """Log self-play statistics."""
        self.metrics['self_play/num_episodes'] = num_episodes
        self.metrics['self_play/avg_length'] = avg_episode_length
        self.metrics['self_play/win_rate'] = win_rate
        self.metrics['self_play/avg_reward'] = avg_reward
        
        self.tb.log_scalar('self_play/num_episodes', num_episodes, self.iteration)
        self.tb.log_scalar('self_play/avg_length', avg_episode_length, self.iteration)
        self.tb.log_scalar('self_play/win_rate', win_rate, self.iteration)
        self.tb.log_scalar('self_play/avg_reward', avg_reward, self.iteration)
        
        self._track_metric('win_rate', win_rate)
    
    def log_mcts_stats(self,
                      avg_tree_depth: float,
                      avg_node_count: int,
                      avg_search_time: float,
                      avg_simulations: int):
        """Log MCTS search statistics."""
        self.tb.log_scalar('mcts/avg_tree_depth', avg_tree_depth, self.iteration)
        self.tb.log_scalar('mcts/avg_node_count', avg_node_count, self.iteration)
        self.tb.log_scalar('mcts/avg_search_time_ms', avg_search_time, self.iteration)
        self.tb.log_scalar('mcts/avg_simulations', avg_simulations, self.iteration)
    
    def log_evaluation(self,
                      win_rate: float,
                      avg_turns: float,
                      avg_damage_taken: float,
                      avg_damage_dealt: float):
        """Log evaluation metrics."""
        self.metrics['eval/win_rate'] = win_rate
        self.metrics['eval/avg_turns'] = avg_turns
        self.metrics['eval/avg_damage_taken'] = avg_damage_taken
        self.metrics['eval/avg_damage_dealt'] = avg_damage_dealt
        
        self.tb.log_scalar('eval/win_rate', win_rate, self.iteration)
        self.tb.log_scalar('eval/avg_turns', avg_turns, self.iteration)
        self.tb.log_scalar('eval/avg_damage_taken', avg_damage_taken, self.iteration)
        self.tb.log_scalar('eval/avg_damage_dealt', avg_damage_dealt, self.iteration)
        
        self._track_metric('eval_win_rate', win_rate)
    
    def log_data_stats(self, buffer_size: int, num_batches: int, avg_batch_size: int):
        """Log data handling statistics."""
        self.tb.log_scalar('data/buffer_size', buffer_size, self.iteration)
        self.tb.log_scalar('data/num_batches', num_batches, self.iteration)
        self.tb.log_scalar('data/avg_batch_size', avg_batch_size, self.iteration)
    
    def log_network_stats(self, num_params: int, total_params: int):
        """Log network statistics."""
        self.tb.log_scalar('network/trainable_params', num_params, self.iteration)
        self.tb.log_scalar('network/total_params', total_params, self.iteration)
    
    def log_config(self, config_dict: Dict):
        """Log configuration as text."""
        config_text = json.dumps(config_dict, indent=2, default=str)
        self.tb.log_text('config', f"<pre>{config_text}</pre>", 0)
    
    def increment_iteration(self):
        """Move to next iteration."""
        self.iteration += 1
    
    def _track_metric(self, name: str, value: float):
        """Track metric history."""
        if name not in self.metric_history:
            self.metric_history[name] = []
        self.metric_history[name].append(value)
    
    def get_summary(self) -> Dict[str, float]:
        """Get summary of tracked metrics."""
        summary = {}
        for name, values in self.metric_history.items():
            if values:
                summary[f'{name}_mean'] = np.mean(values)
                summary[f'{name}_min'] = np.min(values)
                summary[f'{name}_max'] = np.max(values)
        return summary
    
    def flush(self):
        """Flush tensorboard writer."""
        self.tb.flush()
    
    def close(self):
        """Close tensorboard writer."""
        self.tb.close()


class HyperparameterLogger:
    """Log and track hyperparameter search."""
    
    def __init__(self, tb_logger: TensorBoardLogger):
        """Initialize hyperparameter logger.
        
        Args:
            tb_logger: TensorBoard logger instance
        """
        self.tb = tb_logger
        self.search_results: List[Dict] = []
    
    def log_trial(self, 
                 trial_id: int,
                 hyperparams: Dict,
                 metrics: Dict[str, float],
                 best: bool = False):
        """Log a hyperparameter trial.
        
        Args:
            trial_id: Trial identifier
            hyperparams: Hyperparameter configuration
            metrics: Resulting metrics
            best: Whether this is the best trial so far
        """
        self.search_results.append({
            'trial_id': trial_id,
            'hyperparams': hyperparams,
            'metrics': metrics,
            'best': best
        })
        
        # Log to tensorboard
        for param_name, param_value in hyperparams.items():
            if isinstance(param_value, (int, float)):
                self.tb.log_scalar(f'hparams/{param_name}', param_value, trial_id)
        
        for metric_name, metric_value in metrics.items():
            if isinstance(metric_value, (int, float)):
                self.tb.log_scalar(f'trial_metrics/{metric_name}', metric_value, trial_id)
        
        if best:
            self.tb.log_text('best_trial', str(hyperparams), trial_id)
    
    def save_results(self, filepath: Path):
        """Save search results to JSON."""
        filepath.parent.mkdir(parents=True, exist_ok=True)
        with open(filepath, 'w') as f:
            # Convert to serializable format
            results = []
            for r in self.search_results:
                r_copy = r.copy()
                r_copy['hyperparams'] = {k: float(v) if isinstance(v, (int, float)) else str(v) 
                                        for k, v in r['hyperparams'].items()}
                r_copy['metrics'] = {k: float(v) if isinstance(v, (int, float)) else str(v) 
                                    for k, v in r['metrics'].items()}
                results.append(r_copy)
            json.dump(results, f, indent=2)
        logger.info(f"Saved hyperparameter search results to {filepath}")
