"""
AlphaZero Agent - Wrapper for using AlphaZero MCTS in gameplay.
"""

import logging
from typing import Optional

import torch
import stsrl.slaythespire as sts
from stsrl.agents.base_sts_agent import BaseAgent
from stsrl.controller.game_manager import GameManager
from stsrl.game_encoding import StsEncodings
from stsrl.mcts.alpha_zero_mcts import AlphaZeroMCTS, MCTSConfig
from stsrl.models.alpha_zero_value_network import BattleValueNetwork

logger = logging.getLogger(__name__)


class AlphaZeroMCTSAgent(BaseAgent):
    """
    Agent that uses AlphaZero-style MCTS to play Slay the Spire.
    
    Can be used for:
    - Self-play training
    - Evaluation against other agents
    - Playing actual games in the StS mod
    """
    
    def __init__(self, 
                 network: BattleValueNetwork,
                 num_simulations: int = 1000,
                 c_puct: float = 1.25,
                 temperature: float = 1.0,
                 device: str = 'cpu'):
        """
        Initialize AlphaZero agent.
        
        Args:
            network: Trained value network
            num_simulations: MCTS simulations per decision
            c_puct: Exploration constant
            temperature: Action sampling temperature
            device: Device for inference
        """
        super().__init__()
        
        self.network = network
        self.device = device
        self.num_simulations = num_simulations
        
        self.mcts_config = MCTSConfig(
            num_simulations=num_simulations,
            c_puct=c_puct,
            temperature=temperature
        )
        
        self.mcts = AlphaZeroMCTS(network, self.mcts_config)
        self.searcher = None
        
        logger.info(
            f"Initialized AlphaZeroMCTSAgent: "
            f"sims={num_simulations}, c_puct={c_puct}, temp={temperature}"
        )
    
    def _process_combat_state(self):
        """Process combat state by running MCTS."""
        logger.info("AlphaZero agent begin processing combat state")
        current_bc = self.game.bc

        # Run MCTS from current state
        self.policy, self.root = self.mcts.search(current_bc, self.num_simulations, game_context=self.game.gc)
        
        logger.debug(
            f"MCTS complete: root_visits={self.root.visit_count}, "
            f"nodes={self.mcts.statistics.nodes_created}"
        )
    
    def _pick_next_action(self):
        """Pick action based on MCTS results."""
        if self.game.in_combat and hasattr(self, 'policy'):
            # Get best action from policy
            action_idx = self._sample_action()
            action = StsEncodings.decode_battle_action(action_idx)
            
            # Update MCTS root for next state
            if self.root and action in self.root.children:
                self.mcts.root = self.root.children[action]
            
            return GameManager.get_comm_action_from_sts_action(self.game, action)
        
        return None
    
    def _sample_action(self) -> int:
        """Sample action from policy."""
        # Get legal actions
        legal_actions = self.game.bc.get_available_actions()
        legal_mask = [0] * StsEncodings.encodingInstance.battle_action_space_size
        
        for action in legal_actions:
            action_idx = StsEncodings.encode_battle_action(action)
            if action_idx < len(legal_mask):
                legal_mask[action_idx] = 1
        
        # Apply mask to policy
        masked_policy = self.policy * legal_mask
        masked_policy = masked_policy / (masked_policy.sum() + 1e-8)
        
        # Sample action
        import numpy as np
        return np.random.choice(len(masked_policy), p=masked_policy)


class AlphaZeroGreedyAgent(AlphaZeroMCTSAgent):
    """AlphaZero agent with greedy action selection (no sampling)."""
    
    def _sample_action(self) -> int:
        """Always pick action with highest probability."""
        import numpy as np
        
        legal_actions = self.game.bc.get_available_actions()
        legal_mask = [0] * StsEncodings.encodingInstance.battle_action_space_size
        
        for action in legal_actions:
            action_idx = StsEncodings.encode_battle_action(action)
            if action_idx < len(legal_mask):
                legal_mask[action_idx] = 1
        
        masked_policy = self.policy * legal_mask
        return np.argmax(masked_policy)


class AlphaZeroBattleAgent:
    """Simpler interface for battle-only scenarios."""
    
    def __init__(self, network: BattleValueNetwork, num_simulations: int = 1000):
        """Initialize."""
        self.network = network
        self.num_simulations = num_simulations
        self.mcts_config = MCTSConfig(num_simulations=num_simulations)
        self.mcts = AlphaZeroMCTS(network, self.mcts_config)
    
    def get_action(self, battle_context: sts.BattleContext, greedy: bool = False,
                  game_context: Optional[sts.GameContext] = None) -> sts.SearchAction:
        """
        Get best action for the battle context.

        Args:
            battle_context: Current battle state
            greedy: If True, pick action with highest visit count. If False, sample.
            game_context: The battle's GameContext (holds relics); see
                `AlphaZeroMCTS.search`'s docstring for why this matters.

        Returns:
            Action to take
        """
        policy, root = self.mcts.search(battle_context, self.num_simulations, game_context=game_context)
        
        if greedy:
            action = root.get_best_action()
            if action is None:
                # Fallback
                legal_actions = battle_context.get_available_actions()
                action = legal_actions[0] if legal_actions else None
        else:
            action = root.get_action_with_temperature(self.mcts_config.temperature)
            if action is None:
                legal_actions = battle_context.get_available_actions()
                action = legal_actions[0] if legal_actions else None
        
        # Update root for next call
        self.mcts.root = root
        if root and action in root.children:
            self.mcts.root = root.children[action]
        
        return action
