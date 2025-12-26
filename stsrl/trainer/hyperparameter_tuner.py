"""
Hyperparameter tuning framework for AlphaZero using Optuna.

Supports:
- Systematic hyperparameter search
- TensorBoard integration for visualization
- Trial-based training with early stopping
- Best trial tracking and deployment
"""

import logging
from pathlib import Path
from typing import Dict, Callable, Optional, Any
from dataclasses import dataclass, asdict

import optuna
from optuna.trial import Trial
from optuna.samplers import TPESampler
from optuna.pruners import MedianPruner

import torch

from stsrl.trainer.alpha_zero_trainer import TrainingConfig, AlphaZeroTrainer
from stsrl.trainer.tensorboard_logger import HyperparameterLogger, TensorBoardLogger

logger = logging.getLogger(__name__)


@dataclass
class HyperparameterSpace:
    """Definition of hyperparameter search space."""
    # Training parameters
    learning_rate: tuple = (1e-4, 1e-2)  # log scale
    weight_decay: tuple = (1e-6, 1e-3)
    batch_size: tuple = (16, 256)
    dropout: tuple = (0.0, 0.5)
    
    # Network parameters
    hidden_size: tuple = (128, 1024)
    num_layers: tuple = (2, 6)
    
    # MCTS parameters
    c_puct: tuple = (0.5, 2.0)
    num_simulations: tuple = (100, 2000)
    temperature: tuple = (0.1, 2.0)
    
    # Should also search over architecture choice?
    use_encoder_network: bool = True


class HyperparameterTuner:
    """Hyperparameter tuning using Optuna."""
    
    def __init__(self,
                 space: HyperparameterSpace,
                 base_config: TrainingConfig,
                 tb_log_dir: Path = Path("./hparam_search"),
                 n_trials: int = 50,
                 n_startup_trials: int = 10):
        """Initialize hyperparameter tuner.
        
        Args:
            space: Hyperparameter search space
            base_config: Base training configuration
            tb_log_dir: TensorBoard log directory
            n_trials: Total number of trials to run
            n_startup_trials: Number of random trials before TPE
        """
        self.space = space
        self.base_config = base_config
        self.tb_log_dir = tb_log_dir
        self.n_trials = n_trials
        
        # Setup Optuna study
        sampler = TPESampler(n_startup_trials=n_startup_trials, seed=42)
        pruner = MedianPruner(n_startup_trials=n_startup_trials)
        
        self.study = optuna.create_study(
            direction='maximize',
            sampler=sampler,
            pruner=pruner
        )
        
        # TensorBoard logger for hyperparameter search
        self.tb_logger = TensorBoardLogger(tb_log_dir, "hparam_search")
        self.hparam_logger = HyperparameterLogger(self.tb_logger)
        
        self.best_trial = None
        self.trial_count = 0
    
    def suggest_config(self, trial: Trial) -> TrainingConfig:
        """Suggest hyperparameters from trial.
        
        Args:
            trial: Optuna trial object
        
        Returns:
            Modified TrainingConfig with suggested hyperparameters
        """
        config = asdict(self.base_config)
        
        # Suggest values
        config['learning_rate'] = trial.suggest_float(
            'learning_rate',
            *self.space.learning_rate,
            log=True
        )
        config['weight_decay'] = trial.suggest_float(
            'weight_decay',
            *self.space.weight_decay,
            log=True
        )
        config['batch_size'] = trial.suggest_int(
            'batch_size',
            self.space.batch_size[0],
            self.space.batch_size[1]
        )
        config['dropout'] = trial.suggest_float(
            'dropout',
            *self.space.dropout
        )
        
        config['hidden_size'] = trial.suggest_int(
            'hidden_size',
            self.space.hidden_size[0],
            self.space.hidden_size[1]
        )
        config['num_layers'] = trial.suggest_int(
            'num_layers',
            self.space.num_layers[0],
            self.space.num_layers[1]
        )
        
        config['c_puct'] = trial.suggest_float(
            'c_puct',
            *self.space.c_puct
        )
        config['num_simulations_per_state'] = trial.suggest_int(
            'num_simulations_per_state',
            self.space.num_simulations[0],
            self.space.num_simulations[1],
            step=50
        )
        config['temperature'] = trial.suggest_float(
            'temperature',
            *self.space.temperature
        )
        
        # Convert back to TrainingConfig
        return TrainingConfig(**config)
    
    def objective(self, trial: Trial) -> float:
        """Objective function for optimization.
        
        Args:
            trial: Optuna trial
        
        Returns:
            Evaluation metric (win rate)
        """
        try:
            # Suggest configuration
            config = self.suggest_config(trial)
            
            logger.info(f"\n=== Trial {self.trial_count + 1}/{self.n_trials} ===")
            logger.info(f"Configuration: {config}")
            
            # Create trainer with suggested config
            trainer = AlphaZeroTrainer(config)
            
            # Shorter training for quick evaluation
            config_copy = config
            config_copy.num_iterations = min(5, config.num_iterations)  # Quick eval
            trainer.config.num_iterations = config_copy.num_iterations
            
            # Run training
            trainer.train()
            
            # Get best metric
            if trainer.training_stats['win_rate']:
                win_rate = trainer.training_stats['win_rate'][-1]
            else:
                win_rate = 0.0
            
            # Log trial
            hyperparams = {
                'learning_rate': config.learning_rate,
                'weight_decay': config.weight_decay,
                'batch_size': config.batch_size,
                'dropout': config.dropout,
                'hidden_size': config.hidden_size,
                'num_layers': config.num_layers,
                'c_puct': config.c_puct,
                'num_simulations': config.num_simulations_per_state,
                'temperature': config.temperature
            }
            
            is_best = self.best_trial is None or win_rate > self.best_trial['value']
            self.hparam_logger.log_trial(
                self.trial_count,
                hyperparams,
                {'win_rate': win_rate},
                is_best
            )
            
            if is_best:
                self.best_trial = {'number': self.trial_count, 'value': win_rate}
                logger.info(f"New best trial! win_rate={win_rate:.4f}")
            
            self.trial_count += 1
            
            return win_rate
        
        except Exception as e:
            logger.error(f"Trial {self.trial_count} failed: {e}", exc_info=True)
            self.trial_count += 1
            return 0.0  # Return 0 for failed trials
    
    def optimize(self):
        """Run hyperparameter optimization."""
        logger.info(f"Starting hyperparameter optimization with {self.n_trials} trials")
        
        self.study.optimize(self.objective, n_trials=self.n_trials, show_progress_bar=True)
        
        # Log best trial
        logger.info(f"\n=== Best Trial ===")
        best_trial = self.study.best_trial
        logger.info(f"Trial {best_trial.number}: {best_trial.value:.4f}")
        logger.info("Hyperparameters:")
        for key, value in best_trial.params.items():
            logger.info(f"  {key}: {value}")
        
        return best_trial
    
    def get_best_config(self) -> TrainingConfig:
        """Get best configuration found."""
        best_trial = self.study.best_trial
        best_config = asdict(self.base_config)
        best_config.update(best_trial.params)
        return TrainingConfig(**best_config)
    
    def save_study(self, filepath: Path):
        """Save study results."""
        filepath.parent.mkdir(parents=True, exist_ok=True)
        optuna.study.save_study(self.study, str(filepath))
        logger.info(f"Saved study to {filepath}")
        
        # Also save hyperparameter results
        self.hparam_logger.save_results(filepath.parent / "hparam_results.json")


class TrialTrainingCallback:
    """Callback for monitoring training during hyperparameter trials."""
    
    def __init__(self, trial: Trial, metric_name: str = 'win_rate'):
        """Initialize callback.
        
        Args:
            trial: Optuna trial for reporting
            metric_name: Name of metric to monitor
        """
        self.trial = trial
        self.metric_name = metric_name
    
    def on_iteration_end(self, metrics: Dict[str, float]):
        """Called at end of each iteration.
        
        Args:
            metrics: Current metrics
        """
        if self.metric_name in metrics:
            self.trial.report(metrics[self.metric_name], step=metrics.get('iteration', 0))
            
            # Allow early stopping
            if self.trial.should_prune():
                raise optuna.TrialPruned()
