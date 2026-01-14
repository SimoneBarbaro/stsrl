"""Agent to record battles on the comunicator mod into a file"""
import logging

from stsrl.controller.game_manager import print_action
from stsrl.agents.base_sts_agent import BaseAgent


logger = logging.getLogger(__name__)


class ImitationLoggerAgent(BaseAgent):
    """Simple agent to log a series of action taken by the human player as it receive the states from the coordinator"""
    def __init__(self, log_file, real_agent: BaseAgent):
        super().__init__()
        self.log_file = log_file
        self.real_agent = real_agent


    def _pick_next_action(self):
        action = self.real_agent.get_next_action_in_game(self.game)
        try:
            if self.real_agent.game.bc:
                with open(self.log_file, "a") as f:
                    f.write("{"  + f'"state": {self.game.json_state}, "comm_action": "{print_action(action)}", {self.real_agent.log_next_action()}' + '}\n')
        except Exception as e:
            logger.error(f"Error logging action: {e}")
        return action
