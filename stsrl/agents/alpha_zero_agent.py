"""AlphaZero agent - drives AlphaZeroMCTS against a live game via GameManager.

Mirrors sts_battle_scrum_agent.BattleAgent's pattern: on every combat-state
callback, run a fresh search from the live BattleContext (no tree carried
across the mod's request/response round-trip — the round-trip latency makes
tree reuse not worth the complexity) and convert the chosen SearchAction to a
spirecomm Action. Out-of-combat decisions (map/shop/events) fall back to
spirecomm's built-in simple heuristic via BaseAgent, since AlphaZeroMCTS only
plays battles.
"""
import logging

from spirecomm.communication.action import Action

import stsrl.slaythespire as sts
from stsrl.agents.base_sts_agent import BaseAgent
from stsrl.controller.game_manager import GameManager
from stsrl.game_encoding import StsEncodings
from stsrl.mcts.alpha_zero_mcts import AlphaZeroMCTS, MCTSConfig
from stsrl.models.battle_policy_value_network import BattlePolicyValueNetwork

logger = logging.getLogger(__name__)


class AlphaZeroMCTSAgent(BaseAgent):
    """Agent that uses AlphaZero-style MCTS (network + chance-node search)
    to play Slay the Spire battles live, via CommunicationMod."""

    def __init__(self,
                 network: BattlePolicyValueNetwork,
                 num_simulations: int = 500,
                 c_puct: float = 1.25,
                 temperature: float = 0.0,
                 use_batched_search: bool = True,
                 mcts_batch_size: int = 32,
                 manual_out_of_combat: bool = False):
        """
        Args:
            network: Trained BattlePolicyValueNetwork (BC or self-play checkpoint).
            num_simulations: MCTS simulations per decision.
            c_puct: Exploration constant.
            temperature: Action-selection temperature; 0.0 = always the most-visited
                action (greedy), matching how you'd normally want to watch a trained
                policy play rather than see it explore.
            use_batched_search: Use search_batched (virtual loss, faster) instead of
                search(); no quality difference, just speed (see alpha_zero_mcts.py).
            mcts_batch_size: Batch size for search_batched.
            manual_out_of_combat: If True, out-of-combat decisions (map/shop/
                rewards/events) are left to you: instead of falling back to
                spirecomm's built-in heuristic, the agent sends CommunicationMod's
                plain "state" command, which only requests a state refresh and
                performs no game input — the mod keeps waiting rather than acting,
                so you can play those screens manually. Only battles are automated.
        """
        super().__init__()

        self.network = network
        self.num_simulations = num_simulations
        self.temperature = temperature
        self.use_batched_search = use_batched_search
        self.mcts_batch_size = mcts_batch_size
        self.manual_out_of_combat = manual_out_of_combat

        self.mcts_config = MCTSConfig(num_simulations=num_simulations, c_puct=c_puct)
        self.mcts = AlphaZeroMCTS(network, self.mcts_config)
        self.root = None

        logger.info(
            f"Initialized AlphaZeroMCTSAgent: sims={num_simulations}, "
            f"c_puct={c_puct}, temperature={temperature}, "
            f"manual_out_of_combat={manual_out_of_combat}"
        )

    def _is_battle_decision_point(self) -> bool:
        """True only when CommunicationMod is actually waiting for a
        play/end-turn command. `in_combat` alone is not enough:
        CommunicationMod reports other in-combat sub-states — a discard/
        exhaust selection, a relic/potion confirmation, "wait" while the
        enemy's turn animates — where `available_commands` doesn't include
        `play`/`end`, and sending them anyway gets rejected ("Invalid
        command: end. Possible commands: [choose, confirm, key, click,
        wait, state]"). This was the actual cause of a "why did it end turn
        with full energy" incident: `_process_combat_state` ran a full
        (wasted) MCTS search against a transient, non-actionable state
        (energy=0, empty hand) and picked "end turn" as the only sane
        no-op over a hand with nothing in it — not a policy quality issue,
        a missing precondition check."""
        return bool(getattr(self.game, "play_available", False) or getattr(self.game, "end_available", False))

    def _process_combat_state(self):
        if not self._is_battle_decision_point():
            logger.debug(
                "In combat but not a play/end decision point "
                "(available_commands lacks play/end) — skipping search."
            )
            self.root = None
            return

        current_bc: sts.BattleContext = self.game.bc
        hand_desc = [c.id for c in current_bc.hand] if hasattr(current_bc, "hand") else "?"
        logger.info(
            f"Begin combat decision: turn={current_bc.turn} energy={current_bc.player.energy} "
            f"hand={hand_desc} hp={current_bc.player.hp}/{current_bc.player.max_hp}"
        )
        if self.game.gc is None or not getattr(self.game.gc, "relics", None):
            logger.warning(
                "game.gc has no relics — network will see a relic-blind encoding, mismatching "
                "what it saw during training (see AlphaZeroMCTS.search's game_context docstring)."
            )
        if self.use_batched_search:
            _, self.root = self.mcts.search_batched(
                current_bc, self.num_simulations, game_context=self.game.gc,
                batch_size=self.mcts_batch_size,
            )
        else:
            _, self.root = self.mcts.search(current_bc, self.num_simulations, game_context=self.game.gc)

        # Full per-action breakdown at the root — the key diagnostic for
        # "why did it pick this action": visit count is what get_best_action
        # actually uses, Q-value is the backed-up average value, both can
        # disagree with a naive read of "which action looks best".
        breakdown = []
        for key, child in self.root.children.items():
            action = child.parent_action
            if action is None:
                continue
            visits = self.root.action_visits.get(key, 0)
            q = self.root.get_q_value(key)
            breakdown.append((visits, q, action))
        breakdown.sort(key=lambda t: -t[0])
        logger.info(
            f"MCTS complete: root_visits={self.root.visit_count}, "
            f"nodes={self.mcts.statistics.nodes_created}, root_value={self.root.value_sum / max(1, self.root.visit_count):.3f}"
        )
        for visits, q, action in breakdown[:8]:
            logger.info(f"  visits={visits:5d}  q={q:+.3f}  action={action.print_desc(current_bc)}")

    def _pick_next_action(self):
        in_battle = self.game.in_combat and self.game.bc.outcome == sts.BattleOutcome.UNDECIDED

        if in_battle and self.root is not None:
            if self.temperature <= 0.0:
                action = self.root.get_best_action()
            else:
                action = self.root.get_action_with_temperature(self.temperature)

            if action is None:
                legal_actions = self.game.bc.get_available_actions()
                action = legal_actions[0] if legal_actions else None

            if action is not None:
                logger.info(f"Chosen action: {action.print_desc(self.game.bc)}")
                return GameManager.get_comm_action_from_sts_action(self.game, action)

        # Not a play/end decision point (a discard/exhaust selection, a
        # relic/potion confirmation, "wait" during enemy animation, or a
        # genuinely out-of-combat screen) — let spirecomm's own screen
        # handling pick the right command (choose/confirm/proceed/cancel/wait).
        if self.manual_out_of_combat and not in_battle:
            return Action()  # "state" command: poll only, no input — leaves this screen to you
        return super()._pick_next_action()

    def log_next_action(self) -> str:
        if self.root is None:
            return ""
        action = self.root.get_best_action()
        if action is None:
            return ""
        return (f'"action_idx":{StsEncodings.encode_battle_action(action)}, '
                f'"action":"{action.print_desc(self.game.bc)}", '
                f'"root_visits":{self.root.visit_count}')


class AlphaZeroSamplingAgent(AlphaZeroMCTSAgent):
    """Same as AlphaZeroMCTSAgent but samples proportional to visit counts
    (temperature=1.0 by default) instead of always taking the greedy action —
    useful to see the policy's actual exploration/variety rather than its
    single best line."""

    def __init__(self, network: BattlePolicyValueNetwork, num_simulations: int = 500,
                 c_puct: float = 1.25, temperature: float = 1.0, **kwargs):
        super().__init__(network, num_simulations=num_simulations, c_puct=c_puct,
                         temperature=temperature, **kwargs)
