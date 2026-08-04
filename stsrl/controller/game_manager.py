"""Classes for managing spirecomm game coordination wit sts_lightspeed object initialization"""
import json

from matplotlib.style.core import available
from spirecomm.ai.agent import SimpleAgent
from spirecomm.spire.game import Game
from spirecomm.communication.coordinator import Coordinator
from spirecomm.communication.action import *
import stsrl.slaythespire as sts
import logging


logger = logging.getLogger(__name__)


def print_action(action: Action):
    """Format an Action object into a human-readable string representation.

    Args:
        action: An Action instance from spirecomm

    Returns:
        A descriptive string for logging and debugging
    """
    if isinstance(action, PlayCardAction):
        card_str = f"card_index={action.card_index}" if action.card_index != -1 else f"card_id={action.card.card_id}"
        target_str = ""
        if action.target_monster:
            target_str = f"target_index={action.target_monster.monster_index}"
        if action.target_index:
            target_str = f"target_index={action.target_index}"
        return f"PlayCardAction(card_index={card_str}|{target_str})"

    elif isinstance(action, PotionAction):
        potion_str = f"potion_id={action.potion.potion_id if action.potion is not None else action.potion_index}"
        action_type = "use" if action.use else "discard"
        target_str = ""
        if action.target_monster:
            target_str = f"target_index={action.target_monster.monster_index}"
        if action.target_index:
            target_str = f"target_index={action.target_index}"
        return f"PotionAction({action_type}-{potion_str}|{target_str})"

    elif isinstance(action, EndTurnAction):
        return "EndTurnAction()"

    elif isinstance(action, ProceedAction):
        return "ProceedAction()"

    elif isinstance(action, CancelAction):
        return "CancelAction()"

    elif isinstance(action, ChooseShopkeeperAction):
        return "ChooseShopkeeperAction(open shop)"

    elif isinstance(action, OpenChestAction):
        return "OpenChestAction(open chest)"

    elif isinstance(action, BuyCardAction):
        return f"BuyCardAction(card={action.name})"

    elif isinstance(action, BuyPotionAction):
        return f"BuyPotionAction(potion={action.name})"

    elif isinstance(action, BuyRelicAction):
        return f"BuyRelicAction(relic={action.name})"

    elif isinstance(action, BuyPurgeAction):
        card_str = f" card={action.card_to_purge.name}" if action.card_to_purge is not None else ""
        return f"BuyPurgeAction(purge{card_str})"

    elif isinstance(action, EventOptionAction):
        return f"EventOptionAction(choice_index={action.choice_index})"

    elif isinstance(action, RestAction):
        return f"RestAction(option={action.name})"

    elif isinstance(action, CardRewardAction):
        if hasattr(action, 'name') and action.name == "bowl":
            return "CardRewardAction(Singing Bowl)"
        else:
            return f"CardRewardAction(card={action.name})"

    elif isinstance(action, CombatRewardAction):
        return f"CombatRewardAction(reward_type={action.combat_reward.reward_type})"

    elif isinstance(action, BossRewardAction):
        return f"BossRewardAction(relic={action.name})"

    elif isinstance(action, CardSelectAction):
        card_names = [card.name for card in action.cards]
        return f"CardSelectAction(cards={card_names})"

    elif isinstance(action, OptionalCardSelectConfirmAction):
        return "OptionalCardSelectConfirmAction()"

    elif isinstance(action, ChooseMapBossAction):
        return "ChooseMapBossAction(boss)"

    elif isinstance(action, ChooseMapNodeAction):
        return f"ChooseMapNodeAction(node={action.node})"

    elif isinstance(action, StartGameAction):
        seed_str = f" seed={action.seed}" if action.seed is not None else ""
        return f"StartGameAction(class={action.player_class.name} ascension={action.ascension_level}{seed_str})"

    elif isinstance(action, ChooseAction):
        name_str = action.name if action.name is not None else action.choice_index
        return f"ChooseAction(choice={name_str})"

    elif isinstance(action, StateAction):
        return "StateAction()"

    else:
        return f"Action(command={action.command})"


class GameManager(Game):
    """A class to manage the spirecomm game as well as the simulation"""
    def __init__(self):
        super().__init__()
        self.gc: sts.GameContext = None
        self.bc: sts.BattleContext = None
        self.json_state: str = None

    @classmethod
    def from_json(cls, json_state, available_commands):
        logger.debug(f"Received game state to initialize {json_state} | available_commands: {available_commands}")
        game = super().from_json(json_state, available_commands)
        game.gc = sts.GameContext()
        game_str = json.dumps(json_state)
        game.json_state = game_str
        logger.debug(f"Creating game context from: {game_str}")
        game.gc.init_from_json(game_str)
        logger.debug(f"Initialized game state from json: {game.gc}")

        if "combat_state" in json_state:
            game.bc = sts.BattleContext()
            game.bc.init_from_json(game.gc, game_str)
            logger.debug(f"Initialized combat state from json: {game.bc}")
        return game

    def find_real_target_idx(self, sts_action: sts.SearchAction):
        """sts_lightspeed removes dead monsters so target index is not aligned, here we recover true target index"""

        target_idx = 0
        alive_target_idx = sts_action.target_idx
        for i in range(len(self.monsters)):
            if self.monsters[i].is_gone:
                target_idx += 1
            else:
                alive_target_idx -= 1
                if alive_target_idx < 0:
                    break
        return target_idx

    def get_comm_action_from_sts_action(self, sts_action: sts.SearchAction) -> Action:
        """Convert an action from sts_ligthspeed SearchAction to spirecomm Action"""
        if sts_action.action_type == sts.SearchActionType.END_TURN:
            return EndTurnAction()
        if sts_action.action_type == sts.SearchActionType.CARD:
            target_idx = GameManager.find_real_target_idx(self, sts_action)
            return PlayCardAction(card_index=sts_action.source_idx, target_index=target_idx)
        if sts_action.action_type == sts.SearchActionType.POTION:
            # sts_lightspeed encodes a "discard" potion action with target_idx > 5 (see
            # search::Action::isValidPotionAction / execute in Action.cpp) — most commonly
            # produced for Fairy Potion, which cannot be manually drunk. Sending use=True for
            # one of these gets rejected by CommunicationMod every time ("Selected potion cannot
            # be used"), and since the potion is never actually removed, the same illegal action
            # gets re-proposed on every subsequent decision.
            if sts_action.target_idx > 5:
                return PotionAction(use=False, potion_index=sts_action.source_idx)
            target_idx = GameManager.find_real_target_idx(self, sts_action)
            return PotionAction(use=True, potion_index=sts_action.source_idx, target_index=target_idx)
        if sts_action.action_type == sts.SearchActionType.SINGLE_CARD_SELECT:
            return ChooseAction(choice_index=sts_action.source_idx)
        if sts_action.action_type == sts.SearchActionType.MULTI_CARD_SELECT:
            OptionalCardSelectConfirmAction()
        raise NotImplementedError(f"We got unexpected action: {sts_action.print_desc()} for combat state {self.bc}")


class GameCoordinator(Coordinator):
    """I need this coordinator to create a GameManager inside the game object
    The code otherwise is the same but we need to copy it because it's not possible to just substitute the class we create.
    Also, this coordinator deals with the case the agent does not propose actions"""

    def receive_game_state_update(self, block=False, perform_callbacks=True):
        """Using the next message from Communication Mod, update the stored game state

        :param block: set to True to wait for the next message
        :type block: bool
        :param perform_callbacks: set to True to perform callbacks based on the new game state
        :type perform_callbacks: bool
        :return: whether a message was received
        """
        message = self.get_next_raw_message(block)
        if message is not None:
            communication_state = json.loads(message)
            self.last_error = communication_state.get("error", None)
            self.game_is_ready = communication_state.get("ready_for_command")
            if not getattr(self, "_logged_first_state", False):
                self._logged_first_state = True
                logger.info(
                    f"First state message from mod on connect: in_game={communication_state.get('in_game')} "
                    f"ready_for_command={self.game_is_ready} error={self.last_error} "
                    f"screen_type={(communication_state.get('game_state') or {}).get('screen_type')}"
                )
            if self.last_error is None:
                was_in_game = self.in_game
                reported_in_game = communication_state.get("in_game")
                if not reported_in_game and was_in_game:
                    # CommunicationMod can transiently report in_game=false for a single message
                    # right at a screen transition (e.g. boss defeat -> reward screen), even though
                    # the run is still ongoing. Don't trust a lone false reading; block for one more
                    # message and only treat the run as over if that confirms it.
                    logger.warning(f"Mod reported in_game=false while a run was active; "
                                    f"re-polling to confirm before ending the session. raw message: {message}")
                    confirm_message = self.get_next_raw_message(block=True)
                    confirm_state = json.loads(confirm_message)
                    if confirm_state.get("error") is None and confirm_state.get("in_game"):
                        logger.warning("Confirmed false alarm: mod reports in_game=true again, continuing session.")
                        communication_state = confirm_state
                        self.last_error = confirm_state.get("error", None)
                        self.game_is_ready = confirm_state.get("ready_for_command")
                        reported_in_game = True
                    else:
                        logger.warning(f"Confirmed in_game=false; ending session. raw message: {confirm_message}")
                        reported_in_game = False
                self.in_game = reported_in_game
                if self.in_game:
                    self.last_game_state = GameManager.from_json(communication_state.get("game_state"), communication_state.get("available_commands"))
            if perform_callbacks:
                if self.last_error is not None:
                    self.action_queue.clear()
                    if self.error_callback is not None:
                        new_action = self.error_callback({"error": self.last_error, "game_state": self.last_game_state})
                        if isinstance(new_action, Action):
                            self.add_action_to_queue(new_action)
                elif self.in_game:
                    if len(self.action_queue) == 0 and perform_callbacks:
                        if self.state_change_callback is not None:
                            new_action = self.state_change_callback(self.last_game_state)
                            if new_action is None:
                                logger.warning("Agent failed to propose action")
                            else:
                                logger.debug(
                                    f"Agent finished thinking, proposing action: "
                                    f"{print_action(new_action)}")
                            if isinstance(new_action, Action):
                                self.add_action_to_queue(new_action)
                elif self.stop_after_run:
                    self.clear_actions()
                elif self.out_of_game_callback is not None:
                    new_action = self.out_of_game_callback()
                    if new_action is None:
                        logger.warning("Agent failed to propose action")
                    else:
                        logger.debug(
                            f"Agent finished thinking, proposing action: "
                            f"{print_action(new_action)}")
                    if isinstance(new_action, Action):
                        self.add_action_to_queue(new_action)
            return True
        return False

if __name__ == "__main__":
    game_state = json.loads('{"screen_type": "NONE", "screen_state": {}, "seed": -2262150364420218530, "combat_state": {"draw_pile": [{"exhausts": false, "is_playable": true, "cost": 2, "name": "Battle Trance+", "id": "Battle Trance", "type": "SKILL", "ethereal": false, "uuid": "64afbd60-0600-4daf-bec0-dc70504c4d8e", "upgrades": 1, "rarity": "UNCOMMON", "has_target": false}, {"exhausts": false, "is_playable": true, "cost": 3, "name": "Battle Trance+", "id": "Battle Trance", "type": "SKILL", "ethereal": false, "uuid": "17f50100-d052-4cd8-8567-a7cd735e7978", "upgrades": 1, "rarity": "UNCOMMON", "has_target": false}, {"exhausts": false, "is_playable": true, "cost": 2, "name": "Strike", "id": "Strike_R", "type": "ATTACK", "ethereal": false, "uuid": "e1c938c3-cc05-4998-9728-82966b8554ff", "upgrades": 0, "rarity": "BASIC", "has_target": true}, {"exhausts": false, "is_playable": false, "cost": -2, "name": "Parasite", "id": "Parasite", "type": "CURSE", "ethereal": false, "uuid": "1a957d5b-0583-4d08-977a-9fa64779ecd9", "upgrades": 0, "rarity": "CURSE", "has_target": false}, {"exhausts": false, "is_playable": true, "cost": 3, "name": "Thunderclap+", "id": "Thunderclap", "type": "ATTACK", "ethereal": false, "uuid": "a08c3827-8db3-4f8a-b3c6-c96206067262", "upgrades": 1, "rarity": "COMMON", "has_target": false}], "discard_pile": [{"exhausts": false, "is_playable": true, "cost": 3, "name": "Uppercut", "id": "Uppercut", "type": "ATTACK", "ethereal": false, "uuid": "a3d2225c-9d88-4f71-813b-2c82f9e04aee", "upgrades": 0, "rarity": "UNCOMMON", "has_target": true}, {"exhausts": false, "is_playable": true, "cost": 1, "name": "Battle Trance", "id": "Battle Trance", "type": "SKILL", "ethereal": false, "uuid": "0109bedd-ecc9-4bc5-8aae-19cf04ebfaf8", "upgrades": 0, "rarity": "UNCOMMON", "has_target": false}, {"exhausts": false, "is_playable": true, "cost": -1, "name": "Whirlwind", "id": "Whirlwind", "type": "ATTACK", "ethereal": false, "uuid": "6925862b-b6ba-4f97-a3ab-7d62787aaecf", "upgrades": 0, "rarity": "UNCOMMON", "has_target": false}, {"exhausts": false, "is_playable": true, "cost": 0, "name": "Pommel Strike", "id": "Pommel Strike", "type": "ATTACK", "ethereal": false, "uuid": "72403df9-ea4d-4dae-b5e6-7696c251234c", "upgrades": 0, "rarity": "COMMON", "has_target": true}, {"exhausts": false, "is_playable": true, "cost": 0, "name": "Strike", "id": "Strike_R", "type": "ATTACK", "ethereal": false, "uuid": "652d0f24-7267-4188-911c-8a07b87a045f", "upgrades": 0, "rarity": "BASIC", "has_target": true}, {"exhausts": false, "is_playable": true, "cost": 0, "name": "Strike", "id": "Strike_R", "type": "ATTACK", "ethereal": false, "uuid": "b6907bd0-0cf3-4610-a9a6-ef343535984f", "upgrades": 0, "rarity": "BASIC", "has_target": true}, {"exhausts": false, "is_playable": true, "cost": 3, "name": "Perfected Strike+", "id": "Perfected Strike", "type": "ATTACK", "ethereal": false, "uuid": "688f8f38-868f-48a0-a50f-4eab9250394f", "upgrades": 1, "rarity": "COMMON", "has_target": true}, {"exhausts": false, "is_playable": true, "cost": 2, "name": "Shrug It Off+", "id": "Shrug It Off", "type": "SKILL", "ethereal": false, "uuid": "f1fdf35c-46f8-42ff-a619-e55794a07518", "upgrades": 1, "rarity": "COMMON", "has_target": false}, {"exhausts": false, "is_playable": true, "cost": 1, "name": "Combust", "id": "Combust", "type": "POWER", "ethereal": false, "uuid": "ae9908fb-6a91-41e8-85a0-3f6a2a0e35c4", "upgrades": 0, "rarity": "UNCOMMON", "has_target": false}, {"exhausts": false, "is_playable": true, "cost": 1, "name": "Iron Wave", "id": "Iron Wave", "type": "ATTACK", "ethereal": false, "uuid": "3776564f-d304-4dab-b1d3-2b9457c998ad", "upgrades": 0, "rarity": "COMMON", "has_target": true}, {"exhausts": false, "is_playable": true, "cost": 0, "name": "Shrug It Off+", "id": "Shrug It Off", "type": "SKILL", "ethereal": false, "uuid": "25eee675-ea48-4ad8-8b4e-c4b6ebbc0e2f", "upgrades": 1, "rarity": "COMMON", "has_target": false}], "exhaust_pile": [{"exhausts": true, "is_playable": true, "cost": 0, "name": "Disarm+", "id": "Disarm", "type": "SKILL", "ethereal": false, "uuid": "61f21309-9f5e-41e8-a3e9-2bce71a6631a", "upgrades": 1, "rarity": "UNCOMMON", "has_target": true}, {"exhausts": true, "is_playable": true, "cost": 0, "name": "Warcry", "id": "Warcry", "type": "SKILL", "ethereal": false, "uuid": "a0cda77f-f3cf-4d32-b110-3c60e4066ecc", "upgrades": 0, "rarity": "COMMON", "has_target": false}, {"exhausts": true, "is_playable": true, "cost": 0, "name": "Impervious+", "id": "Impervious", "type": "SKILL", "ethereal": false, "uuid": "aedb4c7c-349b-4760-8dea-ba47ca6c06b2", "upgrades": 1, "rarity": "RARE", "has_target": false}, {"exhausts": true, "is_playable": true, "cost": 2, "name": "Shockwave", "id": "Shockwave", "type": "SKILL", "ethereal": false, "uuid": "d4144c53-6458-4813-8567-399a41f36c74", "upgrades": 0, "rarity": "UNCOMMON", "has_target": false}, {"exhausts": true, "is_playable": true, "cost": 2, "name": "Shockwave", "id": "Shockwave", "type": "SKILL", "ethereal": false, "uuid": "8670f814-e0ef-4b66-b11f-f4a40d729b7a", "upgrades": 0, "rarity": "UNCOMMON", "has_target": false}, {"exhausts": false, "is_playable": false, "cost": -2, "name": "Dazed", "id": "Dazed", "type": "STATUS", "ethereal": true, "uuid": "9f2f2cfe-a657-4595-9fdc-08675a1bf5b6", "upgrades": 0, "rarity": "COMMON", "has_target": false}, {"exhausts": false, "is_playable": false, "cost": -2, "name": "Dazed", "id": "Dazed", "type": "STATUS", "ethereal": true, "uuid": "a9bcb6e6-639a-46ad-ada7-59ee0adad6b3", "upgrades": 0, "rarity": "COMMON", "has_target": false}, {"exhausts": false, "is_playable": true, "cost": 2, "name": "Carnage", "id": "Carnage", "type": "ATTACK", "ethereal": true, "uuid": "3074e57b-61b3-44a3-90a4-6a7db4c9fe5f", "upgrades": 0, "rarity": "UNCOMMON", "has_target": true}, {"exhausts": false, "is_playable": false, "cost": -2, "name": "Dazed", "id": "Dazed", "type": "STATUS", "ethereal": true, "uuid": "ca7f82b2-7e7e-4a31-a453-34c4805aeb20", "upgrades": 0, "rarity": "COMMON", "has_target": false}, {"exhausts": false, "is_playable": false, "cost": -2, "name": "Dazed", "id": "Dazed", "type": "STATUS", "ethereal": true, "uuid": "be919980-6ecf-4155-aadb-91b198991e57", "upgrades": 0, "rarity": "COMMON", "has_target": false}], "cards_discarded_this_turn": 0, "times_damaged": 7, "monsters": [{"is_gone": true, "move_hits": 2, "move_base_damage": 10, "last_move_id": 2, "half_dead": false, "move_adjusted_damage": 10, "max_hp": 250, "intent": "ATTACK_DEBUFF", "second_last_move_id": 0, "move_id": 0, "name": "Deca", "current_hp": 0, "block": 0, "id": "Deca", "powers": []}, {"is_gone": false, "move_hits": 1, "move_base_damage": -1, "last_move_id": 0, "half_dead": false, "move_adjusted_damage": -1, "max_hp": 250, "intent": "BUFF", "second_last_move_id": 2, "move_id": 2, "name": "Donu", "current_hp": 95, "block": 0, "id": "Donu", "powers": [{"amount": 9, "name": "Strength", "id": "Strength"}, {"amount": 3, "just_applied": false, "name": "Vulnerable", "id": "Vulnerable"}, {"amount": 2, "just_applied": false, "name": "Weakened", "id": "Weakened"}]}], "turn": 7, "limbo": [], "hand": [{"exhausts": true, "is_playable": true, "cost": 2, "name": "Fiend Fire", "id": "Fiend Fire", "type": "ATTACK", "ethereal": false, "uuid": "ef1e3e98-ab27-4153-87aa-3ebc4cabf819", "upgrades": 0, "rarity": "RARE", "has_target": true}, {"exhausts": false, "is_playable": true, "cost": 0, "name": "Anger", "id": "Anger", "type": "ATTACK", "ethereal": false, "uuid": "ca0f056c-954c-47fa-b004-822808a1a312", "upgrades": 0, "rarity": "COMMON", "has_target": true}, {"exhausts": false, "is_playable": true, "cost": 3, "name": "Strike", "id": "Strike_R", "type": "ATTACK", "ethereal": false, "uuid": "8d6c6528-bd2a-47be-a66a-95bdbe1bd864", "upgrades": 0, "rarity": "BASIC", "has_target": true}, {"exhausts": false, "is_playable": true, "cost": 2, "name": "Fire Breathing", "id": "Fire Breathing", "type": "POWER", "ethereal": false, "uuid": "125b6434-b345-486e-a1c9-6a0e2f37fbc4", "upgrades": 0, "rarity": "UNCOMMON", "has_target": false}, {"exhausts": false, "is_playable": true, "cost": 2, "name": "Strike", "id": "Strike_R", "type": "ATTACK", "ethereal": false, "uuid": "c9d7c214-c670-4216-99bc-50dd4a71a20a", "upgrades": 0, "rarity": "BASIC", "has_target": true}, {"exhausts": false, "is_playable": true, "cost": -1, "name": "Whirlwind+", "id": "Whirlwind", "type": "ATTACK", "ethereal": false, "uuid": "c4a9b060-0378-40f6-8f98-52c355b1b5e2", "upgrades": 1, "rarity": "UNCOMMON", "has_target": false}, {"exhausts": false, "is_playable": true, "cost": 3, "name": "Perfected Strike+", "id": "Perfected Strike", "type": "ATTACK", "ethereal": false, "uuid": "38f94e64-d898-412e-8ea2-696f09786118", "upgrades": 1, "rarity": "COMMON", "has_target": true}, {"exhausts": false, "is_playable": true, "cost": 2, "name": "Bash", "id": "Bash", "type": "ATTACK", "ethereal": false, "uuid": "edc4b634-e409-4365-8005-c87495bae381", "upgrades": 0, "rarity": "BASIC", "has_target": true}, {"exhausts": false, "is_playable": true, "cost": 2, "name": "Fire Breathing", "id": "Fire Breathing", "type": "POWER", "ethereal": false, "uuid": "f92f7fb2-026d-46c4-bbc3-6e0d0216819a", "upgrades": 0, "rarity": "UNCOMMON", "has_target": false}], "player": {"orbs": [], "current_hp": 24, "block": 17, "max_hp": 90, "powers": [{"amount": -1, "name": "Confusion", "id": "Confusion"}, {"amount": 3, "name": "Thorns", "id": "Thorns"}, {"amount": 2, "name": "Demon Form", "id": "Demon Form"}, {"amount": 13, "name": "Strength", "id": "Strength"}, {"amount": 1, "name": "Rupture", "id": "Rupture"}], "energy": 4}}, "deck": [{"exhausts": false, "is_playable": true, "cost": 1, "name": "Strike", "id": "Strike_R", "type": "ATTACK", "ethereal": false, "uuid": "c9d7c214-c670-4216-99bc-50dd4a71a20a", "upgrades": 0, "rarity": "BASIC", "has_target": true}, {"exhausts": false, "is_playable": true, "cost": 1, "name": "Strike", "id": "Strike_R", "type": "ATTACK", "ethereal": false, "uuid": "e1c938c3-cc05-4998-9728-82966b8554ff", "upgrades": 0, "rarity": "BASIC", "has_target": true}, {"exhausts": false, "is_playable": true, "cost": 1, "name": "Strike", "id": "Strike_R", "type": "ATTACK", "ethereal": false, "uuid": "8d6c6528-bd2a-47be-a66a-95bdbe1bd864", "upgrades": 0, "rarity": "BASIC", "has_target": true}, {"exhausts": false, "is_playable": true, "cost": 1, "name": "Strike", "id": "Strike_R", "type": "ATTACK", "ethereal": false, "uuid": "b6907bd0-0cf3-4610-a9a6-ef343535984f", "upgrades": 0, "rarity": "BASIC", "has_target": true}, {"exhausts": false, "is_playable": true, "cost": 1, "name": "Strike", "id": "Strike_R", "type": "ATTACK", "ethereal": false, "uuid": "652d0f24-7267-4188-911c-8a07b87a045f", "upgrades": 0, "rarity": "BASIC", "has_target": true}, {"exhausts": false, "is_playable": true, "cost": 2, "name": "Bash", "id": "Bash", "type": "ATTACK", "ethereal": false, "uuid": "edc4b634-e409-4365-8005-c87495bae381", "upgrades": 0, "rarity": "BASIC", "has_target": true}, {"exhausts": false, "is_playable": true, "cost": 2, "name": "Perfected Strike+", "id": "Perfected Strike", "type": "ATTACK", "ethereal": false, "uuid": "688f8f38-868f-48a0-a50f-4eab9250394f", "upgrades": 1, "rarity": "COMMON", "has_target": true}, {"exhausts": false, "is_playable": true, "cost": 2, "name": "Perfected Strike+", "id": "Perfected Strike", "type": "ATTACK", "ethereal": false, "uuid": "38f94e64-d898-412e-8ea2-696f09786118", "upgrades": 1, "rarity": "COMMON", "has_target": true}, {"exhausts": false, "is_playable": true, "cost": 1, "name": "Thunderclap+", "id": "Thunderclap", "type": "ATTACK", "ethereal": false, "uuid": "a08c3827-8db3-4f8a-b3c6-c96206067262", "upgrades": 1, "rarity": "COMMON", "has_target": false}, {"exhausts": false, "is_playable": true, "cost": 0, "name": "Battle Trance+", "id": "Battle Trance", "type": "SKILL", "ethereal": false, "uuid": "64afbd60-0600-4daf-bec0-dc70504c4d8e", "upgrades": 1, "rarity": "UNCOMMON", "has_target": false}, {"exhausts": true, "is_playable": true, "cost": 2, "name": "Impervious+", "id": "Impervious", "type": "SKILL", "ethereal": false, "uuid": "aedb4c7c-349b-4760-8dea-ba47ca6c06b2", "upgrades": 1, "rarity": "RARE", "has_target": false}, {"exhausts": false, "is_playable": true, "cost": 2, "name": "Uppercut", "id": "Uppercut", "type": "ATTACK", "ethereal": false, "uuid": "a3d2225c-9d88-4f71-813b-2c82f9e04aee", "upgrades": 0, "rarity": "UNCOMMON", "has_target": true}, {"exhausts": true, "is_playable": true, "cost": 1, "name": "Disarm+", "id": "Disarm", "type": "SKILL", "ethereal": false, "uuid": "61f21309-9f5e-41e8-a3e9-2bce71a6631a", "upgrades": 1, "rarity": "UNCOMMON", "has_target": true}, {"exhausts": false, "is_playable": true, "cost": 0, "name": "Battle Trance+", "id": "Battle Trance", "type": "SKILL", "ethereal": false, "uuid": "17f50100-d052-4cd8-8567-a7cd735e7978", "upgrades": 1, "rarity": "UNCOMMON", "has_target": false}, {"exhausts": false, "is_playable": true, "cost": 1, "name": "Shrug It Off+", "id": "Shrug It Off", "type": "SKILL", "ethereal": false, "uuid": "f1fdf35c-46f8-42ff-a619-e55794a07518", "upgrades": 1, "rarity": "COMMON", "has_target": false}, {"exhausts": true, "is_playable": true, "cost": 2, "name": "Shockwave", "id": "Shockwave", "type": "SKILL", "ethereal": false, "uuid": "8670f814-e0ef-4b66-b11f-f4a40d729b7a", "upgrades": 0, "rarity": "UNCOMMON", "has_target": false}, {"exhausts": true, "is_playable": true, "cost": 2, "name": "Shockwave", "id": "Shockwave", "type": "SKILL", "ethereal": false, "uuid": "d4144c53-6458-4813-8567-399a41f36c74", "upgrades": 0, "rarity": "UNCOMMON", "has_target": false}, {"exhausts": false, "is_playable": true, "cost": 1, "name": "Pommel Strike", "id": "Pommel Strike", "type": "ATTACK", "ethereal": false, "uuid": "72403df9-ea4d-4dae-b5e6-7696c251234c", "upgrades": 0, "rarity": "COMMON", "has_target": true}, {"exhausts": false, "is_playable": true, "cost": 1, "name": "Shrug It Off+", "id": "Shrug It Off", "type": "SKILL", "ethereal": false, "uuid": "25eee675-ea48-4ad8-8b4e-c4b6ebbc0e2f", "upgrades": 1, "rarity": "COMMON", "has_target": false}, {"exhausts": false, "is_playable": true, "cost": -1, "name": "Whirlwind+", "id": "Whirlwind", "type": "ATTACK", "ethereal": false, "uuid": "c4a9b060-0378-40f6-8f98-52c355b1b5e2", "upgrades": 1, "rarity": "UNCOMMON", "has_target": false}, {"exhausts": false, "is_playable": true, "cost": 1, "name": "Inflame", "id": "Inflame", "type": "POWER", "ethereal": false, "uuid": "689442cc-03bf-4cf9-b917-0ef01cb8283f", "upgrades": 0, "rarity": "UNCOMMON", "has_target": false}, {"exhausts": false, "is_playable": false, "cost": -2, "name": "Parasite", "id": "Parasite", "type": "CURSE", "ethereal": false, "uuid": "1a957d5b-0583-4d08-977a-9fa64779ecd9", "upgrades": 0, "rarity": "CURSE", "has_target": false}, {"exhausts": false, "is_playable": true, "cost": 3, "name": "Demon Form", "id": "Demon Form", "type": "POWER", "ethereal": false, "uuid": "69494d11-06ed-4a76-bd37-ce6305b4fc87", "upgrades": 0, "rarity": "RARE", "has_target": false}], "relics": [{"name": "Burning Blood", "id": "Burning Blood", "counter": -1}, {"name": "Horn Cleat", "id": "HornCleat", "counter": -1}, {"name": "Matryoshka", "id": "Matryoshka", "counter": -2}, {"name": "Snecko Eye", "id": "Snecko Eye", "counter": -1}, {"name": "Self-Forming Clay", "id": "Self Forming Clay", "counter": -1}, {"name": "Juzu Bracelet", "id": "Juzu Bracelet", "counter": -1}, {"name": "Red Skull", "id": "Red Skull", "counter": -1}, {"name": "Fusion Hammer", "id": "Fusion Hammer", "counter": -1}, {"name": "Red Mask", "id": "Red Mask", "counter": -1}, {"name": "Meat on the Bone", "id": "Meat on the Bone", "counter": -1}, {"name": "Dream Catcher", "id": "Dream Catcher", "counter": -1}, {"name": "Pear", "id": "Pear", "counter": -1}, {"name": "Dead Branch", "id": "Dead Branch", "counter": -1}], "max_hp": 90, "act_boss": "Donu and Deca", "gold": 131, "action_phase": "WAITING_ON_USER", "act": 3, "screen_name": "NONE", "room_phase": "COMBAT", "is_screen_up": false, "potions": [{"requires_target": false, "can_use": false, "can_discard": false, "name": "Potion Slot", "id": "Potion Slot"}, {"requires_target": false, "can_use": false, "can_discard": false, "name": "Potion Slot", "id": "Potion Slot"}, {"requires_target": false, "can_use": false, "can_discard": false, "name": "Potion Slot", "id": "Potion Slot"}], "current_hp": 24, "floor": 50, "ascension_level": 0, "class": "IRONCLAD", "map": [{"symbol": "M", "children": [{"x": 1, "y": 1}, {"x": 2, "y": 1}], "x": 1, "y": 0, "parents": []}, {"symbol": "M", "children": [{"x": 3, "y": 1}], "x": 3, "y": 0, "parents": []}, {"symbol": "M", "children": [{"x": 5, "y": 1}, {"x": 6, "y": 1}], "x": 6, "y": 0, "parents": []}, {"symbol": "M", "children": [{"x": 0, "y": 2}], "x": 1, "y": 1, "parents": []}, {"symbol": "?", "children": [{"x": 1, "y": 2}, {"x": 2, "y": 2}], "x": 2, "y": 1, "parents": []}, {"symbol": "M", "children": [{"x": 3, "y": 2}], "x": 3, "y": 1, "parents": []}, {"symbol": "M", "children": [{"x": 6, "y": 2}], "x": 5, "y": 1, "parents": []}, {"symbol": "$", "children": [{"x": 6, "y": 2}], "x": 6, "y": 1, "parents": []}, {"symbol": "M", "children": [{"x": 1, "y": 3}], "x": 0, "y": 2, "parents": []}, {"symbol": "?", "children": [{"x": 1, "y": 3}], "x": 1, "y": 2, "parents": []}, {"symbol": "M", "children": [{"x": 2, "y": 3}], "x": 2, "y": 2, "parents": []}, {"symbol": "M", "children": [{"x": 3, "y": 3}], "x": 3, "y": 2, "parents": []}, {"symbol": "M", "children": [{"x": 5, "y": 3}], "x": 6, "y": 2, "parents": []}, {"symbol": "M", "children": [{"x": 1, "y": 4}], "x": 1, "y": 3, "parents": []}, {"symbol": "?", "children": [{"x": 1, "y": 4}], "x": 2, "y": 3, "parents": []}, {"symbol": "M", "children": [{"x": 2, "y": 4}], "x": 3, "y": 3, "parents": []}, {"symbol": "?", "children": [{"x": 4, "y": 4}, {"x": 6, "y": 4}], "x": 5, "y": 3, "parents": []}, {"symbol": "M", "children": [{"x": 0, "y": 5}, {"x": 2, "y": 5}], "x": 1, "y": 4, "parents": []}, {"symbol": "M", "children": [{"x": 3, "y": 5}], "x": 2, "y": 4, "parents": []}, {"symbol": "M", "children": [{"x": 5, "y": 5}], "x": 4, "y": 4, "parents": []}, {"symbol": "$", "children": [{"x": 6, "y": 5}], "x": 6, "y": 4, "parents": []}, {"symbol": "R", "children": [{"x": 1, "y": 6}], "x": 0, "y": 5, "parents": []}, {"symbol": "E", "children": [{"x": 2, "y": 6}], "x": 2, "y": 5, "parents": []}, {"symbol": "R", "children": [{"x": 2, "y": 6}], "x": 3, "y": 5, "parents": []}, {"symbol": "R", "children": [{"x": 4, "y": 6}], "x": 5, "y": 5, "parents": []}, {"symbol": "R", "children": [{"x": 6, "y": 6}], "x": 6, "y": 5, "parents": []}, {"symbol": "M", "children": [{"x": 0, "y": 7}], "x": 1, "y": 6, "parents": []}, {"symbol": "M", "children": [{"x": 2, "y": 7}, {"x": 3, "y": 7}], "x": 2, "y": 6, "parents": []}, {"symbol": "E", "children": [{"x": 3, "y": 7}], "x": 4, "y": 6, "parents": []}, {"symbol": "?", "children": [{"x": 5, "y": 7}], "x": 6, "y": 6, "parents": []}, {"symbol": "R", "children": [{"x": 0, "y": 8}], "x": 0, "y": 7, "parents": []}, {"symbol": "$", "children": [{"x": 3, "y": 8}], "x": 2, "y": 7, "parents": []}, {"symbol": "M", "children": [{"x": 3, "y": 8}], "x": 3, "y": 7, "parents": []}, {"symbol": "M", "children": [{"x": 5, "y": 8}], "x": 5, "y": 7, "parents": []}, {"symbol": "T", "children": [{"x": 0, "y": 9}], "x": 0, "y": 8, "parents": []}, {"symbol": "T", "children": [{"x": 2, "y": 9}, {"x": 3, "y": 9}], "x": 3, "y": 8, "parents": []}, {"symbol": "T", "children": [{"x": 6, "y": 9}], "x": 5, "y": 8, "parents": []}, {"symbol": "M", "children": [{"x": 0, "y": 10}], "x": 0, "y": 9, "parents": []}, {"symbol": "R", "children": [{"x": 2, "y": 10}], "x": 2, "y": 9, "parents": []}, {"symbol": "E", "children": [{"x": 3, "y": 10}], "x": 3, "y": 9, "parents": []}, {"symbol": "?", "children": [{"x": 6, "y": 10}], "x": 6, "y": 9, "parents": []}, {"symbol": "?", "children": [{"x": 1, "y": 11}], "x": 0, "y": 10, "parents": []}, {"symbol": "?", "children": [{"x": 3, "y": 11}], "x": 2, "y": 10, "parents": []}, {"symbol": "?", "children": [{"x": 4, "y": 11}], "x": 3, "y": 10, "parents": []}, {"symbol": "M", "children": [{"x": 6, "y": 11}], "x": 6, "y": 10, "parents": []}, {"symbol": "?", "children": [{"x": 1, "y": 12}], "x": 1, "y": 11, "parents": []}, {"symbol": "?", "children": [{"x": 3, "y": 12}], "x": 3, "y": 11, "parents": []}, {"symbol": "M", "children": [{"x": 3, "y": 12}, {"x": 5, "y": 12}], "x": 4, "y": 11, "parents": []}, {"symbol": "E", "children": [{"x": 6, "y": 12}], "x": 6, "y": 11, "parents": []}, {"symbol": "M", "children": [{"x": 0, "y": 13}], "x": 1, "y": 12, "parents": []}, {"symbol": "?", "children": [{"x": 4, "y": 13}], "x": 3, "y": 12, "parents": []}, {"symbol": "E", "children": [{"x": 6, "y": 13}], "x": 5, "y": 12, "parents": []}, {"symbol": "?", "children": [{"x": 6, "y": 13}], "x": 6, "y": 12, "parents": []}, {"symbol": "M", "children": [{"x": 0, "y": 14}], "x": 0, "y": 13, "parents": []}, {"symbol": "M", "children": [{"x": 3, "y": 14}, {"x": 4, "y": 14}], "x": 4, "y": 13, "parents": []}, {"symbol": "M", "children": [{"x": 6, "y": 14}], "x": 6, "y": 13, "parents": []}, {"symbol": "R", "children": [{"x": 3, "y": 16}], "x": 0, "y": 14, "parents": []}, {"symbol": "R", "children": [{"x": 3, "y": 16}], "x": 3, "y": 14, "parents": []}, {"symbol": "R", "children": [{"x": 3, "y": 16}], "x": 4, "y": 14, "parents": []}, {"symbol": "R", "children": [{"x": 3, "y": 16}], "x": 6, "y": 14, "parents": []}], "room_type": "MonsterRoomBoss"}')
    available_commands = ['play', 'end', 'key', 'click', 'wait', 'state']
    game = GameManager.from_json(game_state, available_commands)
    agent = SimpleAgent()
    a = agent.get_next_action_in_game(game)
    print(print_action(a))
