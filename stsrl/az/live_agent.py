"""Plays the real game (via CommunicationMod / spirecomm) with the AlphaZero model.

Per decision: the live `game_state` JSON is mirrored into a `sts.az.RunState`, the Gumbel search picks an
entry of the canonical action list, and that entry is translated into a spirecomm command. Anything the
mirror cannot represent yet (events, hand selects, ...) falls back to spirecomm's `SimpleAgent`, and every
fallback is logged with its reason and the raw state, so the missing pieces can be built from real data.

Decisions that are not searched (they have no real choice, or the sim cannot represent them):
  - claiming combat rewards (gold, relics, potions; keys are ignored), opening the card reward last
  - entering the shop room, proceeding / confirming screens

Every decision is appended to a JSONL log; sim-vs-real divergences (the sim's predicted next combat state
against the observed one, on deterministic transitions) are logged as well.
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path

import numpy as np
from spirecomm.ai.agent import SimpleAgent
from spirecomm.communication.action import (Action, BossRewardAction, BuyCardAction, BuyPotionAction, BuyPurgeAction,
                                            BuyRelicAction, CancelAction, CardRewardAction, ChooseAction,
                                            ChooseMapBossAction, ChooseMapNodeAction, ChooseShopkeeperAction,
                                            CombatRewardAction, OpenChestAction, PlayCardAction, PotionAction,
                                            ProceedAction, RestAction)
from spirecomm.spire.character import PlayerClass
from spirecomm.spire.screen import RestOption, RewardType, ScreenType

from stsrl import slaythespire as sts
from stsrl.az.live_search import LiveSearcher
from stsrl.controller.game_manager import GameManager

logger = logging.getLogger(__name__)

# search::GameAction::GameActionType
GA_DISCARD_POTION, GA_DRINK_POTION, GA_EVENT, GA_REWARD, GA_BOSS_RELIC, GA_CARD_SELECT, GA_MAP, GA_TREASURE_OPEN, \
    GA_TREASURE_SKIP, GA_CAMPFIRE, GA_SHOP, GA_SKIP = range(1, 13)
# search::GameAction::RewardsActionType
RW_CARD, RW_GOLD, RW_KEY, RW_POTION, RW_RELIC, RW_CARD_REMOVE, RW_SKIP = range(7)
CAMPFIRE = {0: RestOption.REST, 1: RestOption.SMITH, 2: RestOption.RECALL, 3: RestOption.LIFT, 4: RestOption.TOKE,
            5: RestOption.DIG}


class AzLiveAgent(SimpleAgent):
    def __init__(self, searcher: LiveSearcher, log_dir: str | Path = "logs/live_az", search_ooc: bool = True,
                 dry_run: bool = False):
        super().__init__(PlayerClass.IRONCLAD)
        self.searcher = searcher
        self.search_ooc = search_ooc
        self.dry_run = dry_run
        self.fallbacks: dict[str, int] = {}
        self.skipped_card_reward = False
        self.shop_entered = False
        self.pending = None   # prediction awaiting the next observation
        self.map_checked: set = set()
        log_dir = Path(log_dir)
        log_dir.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%Y%m%d_%H%M%S")
        self.log_path = log_dir / f"decisions_{stamp}.jsonl"
        self.fallback_path = log_dir / f"fallback_states_{stamp}.jsonl"
        self.divergence_path = log_dir / f"divergence_states_{stamp}.jsonl"
        self.divergence_saved = 0
        self.endturn_path = log_dir / f"endturn_states_{stamp}.jsonl"
        self.endturn_saved = 0
        logger.info(f"AzLiveAgent: weights v{searcher.version} budget {searcher.budget}, log {self.log_path}")

    # ------------------------------------------------------------------ entry points

    def handle_error(self, error):
        err = error.get("error", error)
        logger.error(f"Error from communication mod: {err}")
        self._log({"event": "error", "error": str(err), "last_choice": getattr(self, "last_desc", None)})
        self.pending = None
        game = error.get("game_state") if isinstance(error, dict) else None
        if game is not None:
            return self._fallback(game, f"error: {err}")
        return Action()

    def get_next_action_in_game(self, game_state: GameManager):
        self.game = game_state
        try:
            self._check_divergence(game_state)
            action = self._decide(game_state)
        except Exception as e:  # never leave the game hanging
            logger.exception(e)
            self.pending = None
            action = None
            self._note_fallback(game_state, f"exception: {e!r}")
        if action is None:
            action = self._fallback(game_state, None)
        return action

    # ------------------------------------------------------------------ decisions

    def _decide(self, game: GameManager):
        st = game.screen_type
        if game.in_combat:
            engine_busy = bool(getattr(game, "current_action", None)) and not game.choice_available
            if engine_busy or not (game.play_available or game.end_available):
                if st == ScreenType.NONE and not game.choice_available:
                    return Action()   # animation / not our turn: poll
                return None           # an in-combat selection screen: not modelled yet
            if st != ScreenType.NONE:
                return None
        else:
            rule = self._rule_action(game)
            if rule is not None:
                return rule
            if not self.search_ooc:
                return None

        rs, reason = sts.az.run_state_from_json(game.json_state)
        if rs is None:
            self._note_fallback(game, f"mirror: {reason}")
            return None
        self._check_map(game, rs)

        enc = sts.az.encode(rs)
        n = int(enc["act_kind"].shape[0])
        if n == 0:
            self._note_fallback(game, "no legal actions in the mirror")
            return None
        t0 = time.time()
        if n == 1:
            order, res = [0], None
        else:
            res = self.searcher.search(rs)
            pi = np.asarray(res["improved_policy"])
            order = [int(res["action"])] + [int(i) for i in np.argsort(-pi) if int(i) != int(res["action"])]
        for idx in order:
            action = self._command(game, rs, idx)
            if action is not None:
                self._save_endturn_state(game, rs, idx, res, n)
                self._record(game, rs, enc, idx, order, res, action, time.time() - t0)
                return action
        self._note_fallback(game, "no searched action maps to a legal command")
        return None

    def _rule_action(self, game: GameManager):
        st = game.screen_type
        if st == ScreenType.COMBAT_REWARD:
            for r in game.screen.rewards:
                if r.reward_type in (RewardType.SAPPHIRE_KEY, RewardType.EMERALD_KEY):
                    continue                                     # keys are ignored
                if r.reward_type == RewardType.POTION and game.are_potions_full():
                    continue
                if r.reward_type == RewardType.CARD:
                    continue                                     # last
                return CombatRewardAction(r)
            for r in game.screen.rewards:
                if r.reward_type == RewardType.CARD and not self.skipped_card_reward:
                    return CombatRewardAction(r)
            self.skipped_card_reward = False
            return ProceedAction()
        if st == ScreenType.REST and not game.screen.rest_options:
            return ProceedAction()    # the fire has been used: nothing to choose
        if st == ScreenType.EVENT:
            # Talk / Leave / Continue screens: one enabled option, nothing to decide
            enabled = [o for o in game.screen.options if not getattr(o, "disabled", False)]
            if len(enabled) == 1:
                return ChooseAction(choice_index=enabled[0].choice_index)
        if st == ScreenType.SHOP_ROOM:
            if not self.shop_entered:
                self.shop_entered = True
                return ChooseShopkeeperAction()
            self.shop_entered = False
            return ProceedAction()
        if st == ScreenType.GRID:
            if not game.choice_available:
                return ProceedAction()
            sc = game.screen
            if getattr(sc, "confirm_up", False) or (sc.selected_cards and len(sc.selected_cards) >= sc.num_cards):
                return ProceedAction()
        if st == ScreenType.SHOP_SCREEN:
            pass
        return None

    # ------------------------------------------------------------------ sim action -> spirecomm command

    def _command(self, game: GameManager, rs, idx: int):
        d = sts.az.decode_action(rs, idx)
        if d["battle"]:
            t = sts.SearchActionType(d["type"])
            sa = sts.SearchAction(t) if t == sts.SearchActionType.END_TURN else sts.SearchAction(t, d["src"], d["tgt"])
            if t == sts.SearchActionType.CARD and d["src"] >= len(game.hand):
                return None
            if t in (sts.SearchActionType.MULTI_CARD_SELECT, sts.SearchActionType.SINGLE_CARD_SELECT):
                return None
            # sim target = sim monster slot; the mirror remembers which real monster-list index each slot came from
            slots = list(rs.live_monster_idx)
            tgt = d["tgt"]
            real = slots[tgt] if 0 <= tgt < len(slots) and slots[tgt] >= 0 else None
            if real is not None and t == sts.SearchActionType.CARD:
                return PlayCardAction(card_index=d["src"], target_index=real)
            if real is not None and t == sts.SearchActionType.POTION and tgt <= 5:
                return PotionAction(use=True, potion_index=d["src"], target_index=real)
            return GameManager.get_comm_action_from_sts_action(game, sa)

        t, scr = d["type"], game.screen
        i1, i2 = d["idx1"], d["idx2"]
        if t == GA_DISCARD_POTION:
            return PotionAction(use=False, potion_index=i1)
        if t == GA_DRINK_POTION:
            return PotionAction(use=True, potion_index=i1)
        if t == GA_MAP:
            if getattr(scr, "boss_available", False):
                return ChooseMapBossAction()
            for node in scr.next_nodes:
                if node.x == i1:
                    return ChooseMapNodeAction(node)
            return None
        if t == GA_REWARD:          # only reachable from a CARD_REWARD screen
            if d["reward_type"] == RW_SKIP:
                self.skipped_card_reward = True
                return CancelAction()
            if d["reward_type"] == RW_CARD:
                if i2 == 5:
                    return CardRewardAction(bowl=True) if scr.can_bowl else None
                return CardRewardAction(card=scr.cards[i2]) if i2 < len(scr.cards) else None
            return None
        if t == GA_BOSS_RELIC:
            if i1 < len(scr.relics):
                return BossRewardAction(scr.relics[i1])
            return CancelAction()
        if t in (GA_CARD_SELECT, GA_EVENT):   # event option i == the mod's choice_index (the mirror checks this)
            return ChooseAction(choice_index=i1)
        if t == GA_TREASURE_OPEN:
            return OpenChestAction()
        if t == GA_TREASURE_SKIP:
            return ProceedAction()
        if t == GA_CAMPFIRE:
            if i1 == 6:
                return ProceedAction()
            opt = CAMPFIRE.get(i1)
            return RestAction(opt) if opt in scr.rest_options else None
        if t == GA_SHOP:
            rt = d["reward_type"]
            if rt == RW_CARD:
                return BuyCardAction(scr.cards[i1]) if i1 < len(scr.cards) else None
            if rt == RW_RELIC:
                return BuyRelicAction(scr.relics[i1]) if i1 < len(scr.relics) else None
            if rt == RW_POTION:
                # spirecomm's BuyPotionAction reads coordinator.game, which GameCoordinator lacks
                return (None if i1 >= len(scr.potions) or game.are_potions_full()
                        else ChooseAction(name=scr.potions[i1].name))
            if rt == RW_CARD_REMOVE:
                return ChooseAction(name="purge") if scr.purge_available else None
            if rt == RW_SKIP:
                return CancelAction()
        return None

    # ------------------------------------------------------------------ fallback + logging

    def _save_endturn_state(self, game, rs, idx: int, res, n: int):
        """Keep the raw state whenever the agent ends its turn while other actions existed, so the
        decision can be replayed offline (per-action Q at several budgets)."""
        if res is None or n < 2 or self.endturn_saved >= 60:
            return
        d = sts.az.decode_action(rs, idx)
        if not d["battle"] or sts.SearchActionType(d["type"]) != sts.SearchActionType.END_TURN:
            return
        try:
            self.endturn_saved += 1
            with open(self.endturn_path, "a", encoding="utf-8") as f:
                f.write(json.dumps({"state": game.json_state, "n": n, "budget": self.searcher.budget,
                                    "improved_policy": [float(x) for x in res["improved_policy"]],
                                    "prior_policy": [float(x) for x in res.get("prior_policy", [])]}) + "\n")
        except Exception as e:
            logger.warning(f"could not save end-turn state: {e}")

    def _note_fallback(self, game, reason: str):
        key = reason.split(":")[0] + ":" + (game.screen_type.name if hasattr(game, "screen_type") else "?")
        self.fallbacks[key] = self.fallbacks.get(key, 0) + 1
        if self.fallbacks[key] <= 3:   # keep the first few raw states per kind as future test fixtures
            try:
                with open(self.fallback_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps({"reason": reason, "state": json.loads(game.json_state)}) + "\n")
            except Exception:
                pass
        self._log({"event": "fallback", "reason": reason, "screen": game.screen_type.name, "floor": game.floor})

    def _fallback(self, game, reason):
        if reason and hasattr(game, "json_state"):
            self._note_fallback(game, reason)
        return SimpleAgent.get_next_action_in_game(self, game)

    def _log(self, rec: dict):
        rec["t"] = time.time()
        try:
            with open(self.log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, default=str) + "\n")
        except Exception:
            pass

    def _record(self, game, rs, enc, idx, order, res, action, seconds):
        from stsrl.controller.game_manager import print_action
        desc = print_action(action)
        self.last_desc = desc
        rec = {"event": "decision", "floor": game.floor, "screen": game.screen_type.name, "n": int(enc["act_kind"].shape[0]),
               "head": int(enc["head_id"]), "chosen": idx, "rank": order.index(idx), "action": desc,
               "seconds": round(seconds, 3)}
        if res is not None:
            pi = np.asarray(res["improved_policy"])
            rec.update(value=round(float(res["root_value"]), 4), net_value=round(float(res["root_net_value"]), 4),
                       top=[[int(i), round(float(pi[i]), 3)] for i in np.argsort(-pi)[:3]], evals=res["evals"])
        else:
            rec["forced"] = True
        self._log(rec)
        logger.info(f"[floor {game.floor} {game.screen_type.name}] {desc}  (n={rec['n']}"
                    + (f", v={rec['value']:.3f}" if "value" in rec else ", forced") + f", {seconds:.2f}s)")
        self._predict(game, rs, idx)

    # ------------------------------------------------------------------ sim-vs-real divergence

    def _predict(self, game, rs, idx):
        """Store the sim's predicted next combat state for deterministic card plays."""
        self.pending = None
        if not game.in_combat:
            return
        try:
            d = sts.az.decode_action(rs, idx)
            if not (d["battle"] and d["type"] == int(sts.SearchActionType.CARD)):
                return
            nxt = rs.copy()
            sts.az.apply_action(nxt, idx)
            if sts.az.is_chance_transition(rs, nxt) or not nxt.in_battle:
                return
            bc = nxt.battle_context
            self.pending = {"floor": game.floor, "turn": int(bc.turn), "energy": int(bc.player.energy),
                            "hp": int(bc.player.hp), "block": int(bc.player.block),
                            "monster_hp": sorted(int(m.hp) for m in bc.monsters if m.is_alive),
                            "action": self.last_desc, "raw": game.json_state, "pred_idx": idx,
                            "hand": [c.name for c in game.hand],
                            "sim_hand": [str(c.id) for c in rs.battle_context.hand if c.id != sts.CardId.INVALID]}
        except Exception as e:
            logger.debug(f"prediction failed: {e!r}")

    def _check_map(self, game, rs):
        """The sim regenerates the map from the seed: verify once per act that it is the real one."""
        key = (game.json_state and json.loads(game.json_state).get("seed"), game.act)
        if key in self.map_checked:
            return
        self.map_checked.add(key)
        real = json.loads(game.json_state).get("map")
        if not real:
            return
        sim_nodes = rs.game_context.map.nodes
        real_edges = {(n["x"], n["y"]): sorted(c["x"] for c in n["children"]) for n in real}
        sim_edges = {(n.x, n.y): sorted(n.edges[:n.edge_count]) for row in sim_nodes for n in row if n.edge_count > 0}
        sim_edges.update({(n.x, n.y): [] for row in sim_nodes for n in row if n.edge_count == 0 and (n.x, n.y) in real_edges})
        missing = set(real_edges) ^ set(sim_edges)
        wrong = [k for k in real_edges if k in sim_edges and real_edges[k] != sim_edges[k] and k[1] < 14]
        ok = not missing and not wrong
        self._log({"event": "map_check", "ok": ok, "act": game.act, "missing": sorted(missing)[:10], "wrong": wrong[:10]})
        if not ok:
            logger.warning(f"sim map differs from the real map (act {game.act}): {len(missing)} nodes, {len(wrong)} edges")

    def _check_divergence(self, game):
        p, self.pending = self.pending, None
        if p is None or not game.in_combat or game.floor != p["floor"]:
            return
        if getattr(game, "current_action", None) and not game.choice_available:
            self.pending = p   # still resolving: compare on the settled state
            return
        js = json.loads(game.json_state)["combat_state"]
        obs = {"turn": js.get("turn"), "energy": js["player"]["energy"], "hp": js["player"]["current_hp"],
               "block": js["player"]["block"],
               "monster_hp": sorted(int(m["current_hp"]) for m in js["monsters"] if not m.get("is_gone", False)
                                    and int(m["current_hp"]) > 0)}
        diff = {k: [p[k], obs[k]] for k in ("turn", "energy", "hp", "block", "monster_hp") if p[k] != obs[k]}
        if diff:
            self._log({"event": "divergence", "floor": p["floor"], "after": p["action"], "diff": diff, "hand": p.get("hand"), "sim_hand": p.get("sim_hand")})
            if self.divergence_saved < 150:   # pre/post raw states: replayable offline
                self.divergence_saved += 1
                with open(self.divergence_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps({"after": p["action"], "diff": diff, "pred_idx": p.get("pred_idx"),
                                        "pre": p.get("raw"), "post": game.json_state}) + "\n")
            logger.warning(f"sim/real divergence after {p['action']}: {diff}")
        else:
            self._log({"event": "match", "floor": p["floor"]})
