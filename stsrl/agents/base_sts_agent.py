"""This file is only for testing that we can use the sts_lightspeed library to run simulations on a game running with spirecomm"""
from spirecomm.ai.agent import SimpleAgent
from spirecomm.spire.character import PlayerClass
from spirecomm.communication.action import *
from stsrl.controller.game_manager import GameManager
import stsrl.slaythespire as sts
import logging

logger = logging.getLogger(__name__)


class BaseAgent(SimpleAgent):
    def __init__(self):
        super().__init__(PlayerClass.IRONCLAD)
        self.old_state: GameManager = None
        self.game: GameManager = None

    def handle_error(self, error):
        error_str = error.get("error", error)
        logger.error(f"Error from communication mod: {error_str}")
        if "game_state" in error:
            return self.get_simple_next_action_in_game(error["game_state"])
        return super().handle_error(error_str)

    def _process_combat_state(self):
        pass

    def _process_game_state(self):
        pass

    def _pick_next_action(self):
        return self.get_simple_next_action_in_game(self.game)

    def log_next_action(self) -> str:
        raise NotImplementedError("Abstract method")

    def get_simple_next_action_in_game(self, game_state: GameManager):
        """A way for subclasses to invoke the original implmementation of get next action in game from the SimpleAgent"""
        return super().get_next_action_in_game(game_state)

    def get_next_action_in_game(self, game_state: GameManager):
        try:
            self.old_state = self.game
            self.game = game_state
            logger.debug(f"Agent processing state: {self.game.json_state}")
            if game_state.in_combat:
                assert (game_state.bc is not None)
                self._process_combat_state()
            else:
                self._process_game_state()
            return self._pick_next_action()
        except Exception as e:
            logger.exception(e, exc_info=True)
            return self.get_simple_next_action_in_game(game_state)

    def get_next_action_out_of_game(self):
        raise NotImplementedError("Base Agent does not take actions out of game")
