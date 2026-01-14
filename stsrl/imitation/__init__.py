"""Behavioral Cloning - Imitation Learning Module.

Provides tools for training policies via behavioral cloning with value functions,
and loading game logs for supervised learning.
"""

from .behavioral_cloning import (
    BehavioralCloningPolicy,
    BehavioralCloningTrainer,
    GameStateActionPair,
    GameLogDataset,
    GameLogLoader
)

__all__ = [
    'BehavioralCloningPolicy',
    'BehavioralCloningTrainer',
    'GameStateActionPair',
    'GameLogDataset',
    'GameLogLoader'
]
