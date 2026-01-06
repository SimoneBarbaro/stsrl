"""Agent to convert a battle scrum searcher into actions processable by the Communicator mod"""
from game_encoding import StsEncodings
from stsrl.agents.base_sts_agent import BaseAgent
from stsrl.controller.game_manager import GameManager
import stsrl.slaythespire as sts
import logging

logger = logging.getLogger(__name__)


class BattleAgent(BaseAgent):
    def __init__(self, num_simulations=10000):
        super().__init__()
        self.num_simulations = num_simulations
        self.searcher: sts.BattleAgent = None

    def _process_combat_state(self):
        logger.debug("Battle agent begin processing combat state")
        current_bc: sts.BattleContext = self.game.bc
        logger.debug("Battle agent resetting search tree")
        self.searcher = sts.BattleAgent(current_bc)
        self.searcher.search(self.num_simulations)

    def _pick_next_action(self):
        if self.game.in_combat and self.game.bc.outcome == sts.BattleOutcome.UNDECIDED:
            action = self.searcher.best_action_sequence[0]
            return GameManager.get_comm_action_from_sts_action(self.game, action)
        return super()._pick_next_action()
    def log_next_action(self) -> str:
        if self.searcher.best_action_sequence and len(self.searcher.best_action_sequence) > 0:
            action = self.searcher.best_action_sequence[0]
            return f'"action_idx":{StsEncodings.encode_battle_action(action)}, "action":"{action.print_desc(self.game.bc)}"'
        return ""
