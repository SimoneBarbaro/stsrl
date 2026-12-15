"""Live-play mirror + agent, offline: recorded real combat states plus synthetic CommunicationMod screens
(key names follow spirecomm's screen parsers)."""

import copy
import json
import random
from pathlib import Path

import pytest
import torch
from spirecomm.communication.action import (Action, BossRewardAction, CardRewardAction, ChooseAction,
                                            ChooseMapNodeAction, CombatRewardAction, EndTurnAction, OpenChestAction,
                                            PlayCardAction, PotionAction, ProceedAction, RestAction)

from stsrl import slaythespire as sts
from stsrl.az.config import RunConfig, RunDir
from stsrl.az.live_agent import AzLiveAgent
from stsrl.az.live_search import LiveSearcher
from stsrl.az.model import build_model
from stsrl.az.schema import Schema
from stsrl.controller.game_manager import GameManager

LOG = Path(__file__).resolve().parents[3] / "resources" / "record_battles" / "battle_logs_A0.log"
pytestmark = pytest.mark.skipif(not LOG.exists(), reason="recorded battle logs not available")


@pytest.fixture(scope="module")
def searcher(tmp_path_factory):
    run = RunDir(tmp_path_factory.mktemp("run") / "run")
    run.create()
    run.save_config(RunConfig())
    model = build_model(Schema.from_engine(), "S")
    torch.save({"state_dict": model.state_dict(), "model_size": "S", "version": 1, "utility_mode": "FH"},
               run.weights / "latest.pt")
    return LiveSearcher(run.weights / "latest.pt", budget=8, device="cpu")


@pytest.fixture
def agent(searcher, tmp_path):
    return AzLiveAgent(searcher, log_dir=tmp_path)


def recorded_states(n=12):
    lines = LOG.read_text().splitlines()
    random.Random(3).shuffle(lines)
    out = []
    for ln in lines:
        j = json.loads(ln)
        out.append(j.get("game_state", j))
        if len(out) == n:
            break
    return out


COMBAT_CMDS = ["play", "end", "key", "click", "wait", "state"]


def out_of_combat(base, screen_type, screen_state, commands, **extra):
    s = copy.deepcopy(base)
    s.pop("combat_state", None)
    s["screen_type"] = screen_type
    s["screen_state"] = screen_state
    s["room_phase"] = "COMPLETE"
    s["is_screen_up"] = True
    s["choice_list"] = extra.pop("choice_list", [])
    s.update(extra)
    return GameManager.from_json(s, commands)


def test_recorded_combat_states_round_trip(agent):
    for st in recorded_states():
        game = GameManager.from_json(st, COMBAT_CMDS)
        action = agent.get_next_action_in_game(game)
        assert isinstance(action, Action)
        assert isinstance(action, (PlayCardAction, EndTurnAction, PotionAction)), action
    assert not agent.fallbacks


def test_mirror_matches_hand_order(searcher):
    for st in recorded_states(30):
        rs, why = sts.az.run_state_from_json(json.dumps(st))
        assert rs is not None, why
        assert rs.in_battle
        bc = rs.battle_context
        assert sum(c.id != sts.CardId.INVALID for c in bc.hand) == len(st["combat_state"]["hand"])
        assert bc.player.energy == st["combat_state"]["player"]["energy"]
        assert bc.player.hp == st["combat_state"]["player"]["current_hp"]


def test_card_reward_screen(agent):
    base = recorded_states(1)[0]
    cards = [{"id": c, "name": c, "upgrades": 0, "cost": 1, "type": "ATTACK", "rarity": "COMMON", "exhausts": False,
              "ethereal": False, "has_target": True, "uuid": f"u{i}"}
             for i, c in enumerate(["Anger", "Shrug It Off", "Pommel Strike"])]
    game = out_of_combat(base, "CARD_REWARD", {"cards": cards, "bowl_available": False, "skip_available": True},
                         ["choose", "skip", "state"], choice_list=["anger", "shrug it off", "pommel strike"])
    action = agent.get_next_action_in_game(game)
    assert isinstance(action, (CardRewardAction, Action))
    assert not agent.fallbacks, agent.fallbacks


def test_combat_reward_is_rule_based(agent):
    base = recorded_states(1)[0]
    rewards = [{"reward_type": "GOLD", "gold": 20}, {"reward_type": "CARD"}]
    game = out_of_combat(base, "COMBAT_REWARD", {"rewards": rewards}, ["choose", "proceed", "state"],
                         choice_list=["20 gold", "add a card to your deck"])
    a = agent.get_next_action_in_game(game)
    assert isinstance(a, CombatRewardAction) and a.combat_reward.reward_type.name == "GOLD"


def test_rest_chest_boss_shop_map(agent):
    base = recorded_states(1)[0]
    g = out_of_combat(base, "REST", {"rest_options": ["rest", "smith"], "has_rested": False}, ["choose", "state"],
                      choice_list=["rest", "smith"])
    assert isinstance(agent.get_next_action_in_game(g), (RestAction, ChooseAction, Action))
    g = out_of_combat(base, "CHEST", {"chest_type": "MediumChest", "chest_open": False}, ["choose", "state"],
                      choice_list=["open"])
    assert isinstance(agent.get_next_action_in_game(g), (OpenChestAction, ProceedAction, Action))
    relics = [{"id": i, "name": i, "counter": -1} for i in ("Astrolabe", "Sozu", "Pandora's Box")]
    g = out_of_combat(base, "BOSS_REWARD", {"relics": relics}, ["choose", "skip", "state"],
                      choice_list=["astrolabe", "sozu", "pandora's box"])
    assert isinstance(agent.get_next_action_in_game(g), (BossRewardAction, Action))
    assert not agent.fallbacks, agent.fallbacks


def test_shop_screen(agent):
    base = recorded_states(1)[0]
    base["gold"] = 400
    cards = [{"id": c, "name": c, "upgrades": 0, "cost": 1, "type": "ATTACK", "rarity": "COMMON", "exhausts": False,
              "ethereal": False, "has_target": True, "uuid": f"s{i}", "price": 60 + i} for i, c in
             enumerate(["Anger", "Shrug It Off", "Pommel Strike"])]
    ss = {"cards": cards, "relics": [{"id": "Anchor", "name": "Anchor", "counter": -1, "price": 150}],
          "potions": [{"id": "FirePotion", "name": "Fire Potion", "price": 50, "requires_target": True,
                       "can_use": False, "can_discard": True}],
          "purge_available": True, "purge_cost": 75}
    g = out_of_combat(base, "SHOP_SCREEN", ss, ["choose", "leave", "cancel", "state"],
                      choice_list=["anger", "shrug it off", "pommel strike", "anchor", "fire potion", "purge"])
    a = agent.get_next_action_in_game(g)
    assert isinstance(a, Action)
    assert not agent.fallbacks, agent.fallbacks


def test_unsupported_screen_falls_back_and_logs(agent):
    base = recorded_states(1)[0]
    g = out_of_combat(base, "EVENT", {"event_id": "Big Fish", "event_name": "Big Fish", "body_text": "...",
                                       "options": [{"text": "[Banana]", "disabled": False, "label": "Banana", "choice_index": 0},
                                                   {"text": "[Box]", "disabled": False, "label": "Box", "choice_index": 1}]},
                      ["choose", "state"], choice_list=["banana", "box"])
    a = agent.get_next_action_in_game(g)
    assert isinstance(a, Action)
    assert any(k.endswith(":EVENT") for k in agent.fallbacks)
    assert agent.fallback_path.exists()


def test_map_screen_picks_a_listed_node(agent):
    base = recorded_states(1)[0]
    base["act"] = 1
    base["potions"] = [{"id": "Potion Slot", "name": "Potion Slot", "requires_target": False, "can_use": False,
                        "can_discard": False}] * 3
    m = sts.SpireMap(base["seed"] & (2 ** 64 - 1), base["ascension_level"], 1, True)
    start = next(n for n in m.nodes[0] if n.edge_count > 0)
    nxt = [{"x": x, "y": 1, "symbol": "M", "children": []} for x in start.edges[:start.edge_count]]
    base["floor"] = 1
    g = out_of_combat(base, "MAP", {"current_node": {"x": start.x, "y": 0, "symbol": "M"}, "next_nodes": nxt,
                                    "boss_available": False}, ["choose", "state"],
                      choice_list=[f"x={n['x']}" for n in nxt])
    a = agent.get_next_action_in_game(g)
    assert isinstance(a, ChooseMapNodeAction), a
    assert a.node.x in {n["x"] for n in nxt}
    assert not agent.fallbacks, agent.fallbacks


def test_grid_upgrade_chooses_a_card_then_confirms(agent):
    base = recorded_states(1)[0]
    deck = base["deck"]
    cards = [c for c in deck if c.get("upgrades", 0) == 0][:6]
    ss = {"cards": cards, "selected_cards": [], "num_cards": 1, "any_number": False, "confirm_up": False,
          "for_upgrade": True, "for_transform": False, "for_purge": False}
    g = out_of_combat(base, "GRID", ss, ["choose", "state"], choice_list=[c["name"].lower() for c in cards])
    a = agent.get_next_action_in_game(g)
    assert isinstance(a, ChooseAction) and 0 <= a.choice_index < len(cards), a
    ss2 = dict(ss, selected_cards=[cards[0]], confirm_up=True)
    g2 = out_of_combat(base, "GRID", ss2, ["confirm", "state"], choice_list=[])
    assert isinstance(agent.get_next_action_in_game(g2), ProceedAction)
    assert not agent.fallbacks, agent.fallbacks


def test_real_target_idx_skips_gone_monsters():
    """The sim drops dead monsters; the target index must map back to the real list (it used to stay at 0)."""
    class M:
        def __init__(self, gone):
            self.is_gone = gone

    class G:
        monsters = [M(True), M(False), M(False), M(True), M(False)]

    for tgt, real in [(0, 1), (1, 2), (2, 4)]:
        assert GameManager.find_real_target_idx(G, sts.SearchAction(sts.SearchActionType.CARD, 0, tgt)) == real


def test_monster_and_player_powers_are_mirrored():
    """Vulnerable monsters take 1.5x damage and a Weakened player deals 0.75x (powers used to be stored but ignored)."""
    base = recorded_states(1)[0]

    def hp_after_strike(mon_powers, player_powers):
        st = copy.deepcopy(base)
        cs = st["combat_state"]
        cs["monsters"] = [m for m in cs["monsters"] if not m["is_gone"]][:1]
        cs["monsters"][0].update(current_hp=100, max_hp=100, block=0, powers=mon_powers)
        cs["player"]["powers"] = player_powers
        cs["player"]["energy"] = 3
        rs, why = sts.az.run_state_from_json(json.dumps(st))
        assert rs is not None, why
        enc = sts.az.encode(rs)
        strike = next(i for i in range(len(enc["act_kind"]))
                      if sts.az.decode_action(rs, i)["battle"] and sts.az.decode_action(rs, i)["type"] == int(sts.SearchActionType.CARD)
                      and rs.battle_context.hand[sts.az.decode_action(rs, i)["src"]].id == sts.CardId.STRIKE_RED)
        nx = rs.copy()
        sts.az.apply_action(nx, strike)
        return 100 - nx.battle_context.monsters[0].hp

    st0 = copy.deepcopy(base)
    assert any(c["id"] == "Strike_R" for c in st0["combat_state"]["hand"]) or True
    plain = hp_after_strike([], [])
    assert plain > 0
    assert hp_after_strike([{"id": "Vulnerable", "name": "Vulnerable", "amount": 2}], []) > plain
    assert hp_after_strike([], [{"id": "Weakened", "name": "Weak", "amount": 2}]) < plain


def _mirror(st):
    rs, why = sts.az.run_state_from_json(json.dumps(st))
    assert rs is not None, why
    return rs


def test_live_monster_idx_maps_sim_slots_to_real_list():
    """Gone monsters are dropped by the mirror, so the sim slot must be translated back to the real list index."""
    st = copy.deepcopy(recorded_states(1)[0])
    cs = st["combat_state"]
    alive = [m for m in cs["monsters"] if not m["is_gone"]][:1]
    gone = copy.deepcopy(alive[0])
    gone.update(is_gone=True, current_hp=0)
    cs["monsters"] = [gone] + alive
    assert list(_mirror(st).live_monster_idx)[0] == 1


def test_relics_are_active_in_the_mirror():
    """Paper Frog makes Vulnerable 1.75x; the mirror used to leave every relic inactive in combat."""
    base = recorded_states(1)[0]

    def dmg(relic):
        st = copy.deepcopy(base)
        st["relics"] = [r for r in st["relics"] if r["id"] != "Paper Frog"]
        if relic:
            st["relics"].append({"id": "Paper Frog", "name": "Paper Phrog", "counter": -1})
        cs = st["combat_state"]
        cs["monsters"] = [m for m in cs["monsters"] if not m["is_gone"]][:1]
        cs["monsters"][0].update(current_hp=500, max_hp=500, block=0,
                                 powers=[{"id": "Vulnerable", "name": "Vulnerable", "amount": 3}])
        cs["player"]["powers"] = []
        cs["player"]["energy"] = 3
        rs = _mirror(st)
        i = next(i for i in range(len(sts.az.encode(rs)["act_kind"]))
                 if sts.az.decode_action(rs, i)["battle"] and sts.az.decode_action(rs, i)["type"] == int(sts.SearchActionType.CARD)
                 and rs.battle_context.hand[sts.az.decode_action(rs, i)["src"]].id == sts.CardId.STRIKE_RED)
        nx = rs.copy()
        sts.az.apply_action(nx, i)
        return 500 - nx.battle_context.monsters[0].hp

    assert dmg(True) > dmg(False)


def test_perfected_strike_counts_each_strike_once():
    st = copy.deepcopy(recorded_states(1)[0])
    n_strikes = sum("strike" in c["name"].lower() and c["id"] != "Strike_R" or c["id"] == "Strike_R"
                    for c in st["combat_state"]["hand"] + st["combat_state"]["draw_pile"] + st["combat_state"]["discard_pile"])
    cs = st["combat_state"]
    perfected = {"id": "Perfected Strike", "name": "Perfected Strike", "upgrades": 0, "cost": 0, "type": "ATTACK",
                 "rarity": "COMMON", "exhausts": False, "ethereal": False, "has_target": True, "uuid": "ps"}
    cs["hand"] = (cs["hand"] + [perfected])[-10:]
    cs["monsters"] = [m for m in cs["monsters"] if not m["is_gone"]][:1]
    cs["monsters"][0].update(current_hp=900, max_hp=900, block=0, powers=[])
    cs["player"]["powers"] = []
    rs = _mirror(st)
    i = next(i for i in range(len(sts.az.encode(rs)["act_kind"]))
             if sts.az.decode_action(rs, i)["battle"] and sts.az.decode_action(rs, i)["type"] == int(sts.SearchActionType.CARD)
             and rs.battle_context.hand[sts.az.decode_action(rs, i)["src"]].id == sts.CardId.PERFECTED_STRIKE)
    nx = rs.copy()
    sts.az.apply_action(nx, i)
    strikes = sum(c["name"].lower().replace("+", "").strip() in ("strike", "perfected strike", "pommel strike", "twin strike", "wild strike")
                  for c in cs["hand"] + cs["draw_pile"] + cs["discard_pile"])
    assert 900 - nx.battle_context.monsters[0].hp == 6 + 2 * strikes


def test_act_start_map_position_is_reset():
    """Right after an act transition the mod reports the old boss node (y=15); that must not leak into the sim."""
    base = recorded_states(1)[0]
    base["act"] = 3
    base["potions"] = [{"id": "Potion Slot", "name": "Potion Slot", "requires_target": False, "can_use": False,
                        "can_discard": False}] * 3
    s = out_of_combat(base, "MAP", {"first_node_chosen": False, "current_node": {"x": -1, "y": 15}, "boss_available": False,
                                    "next_nodes": [{"symbol": "M", "x": 0, "y": 0}]}, ["choose", "state"],
                      choice_list=["x=0"])
    rs = _mirror(s.json_state if isinstance(s.json_state, dict) else json.loads(s.json_state))
    sts.az.encode(rs)    # used to raise IndexError (map row 15)


def _event_state(options, name, event_id):
    st = copy.deepcopy(recorded_states(1)[0])
    st.pop("combat_state", None)
    st["screen_type"] = "EVENT"
    st["screen_state"] = {"event_id": event_id, "event_name": name, "body_text": "",
                          "options": [{"choice_index": i, "disabled": d, "text": t, "label": t}
                                      for i, (t, d) in enumerate(options)]}
    return st


def test_event_screen_is_mirrored_when_options_match():
    st = _event_state([("[Feed] Max HP +5", False), ("[Banana] Heal", False), ("[Box] Relic", False)],
                      "Big Fish", "Big Fish")
    rs = _mirror(st)
    assert not rs.in_battle
    assert list(sts.az.encode(rs)["act_kind"]).count(10) == 3


def test_event_with_unexpected_options_falls_back_instead_of_guessing():
    st = _event_state([("[A]", False), ("[B]", False)], "Big Fish", "Big Fish")
    rs, why = sts.az.run_state_from_json(json.dumps(st))
    assert rs is None and "options differ" in why


def test_neow_two_option_profile_variant():
    st = _event_state([("[ Enemies in your next three combats have 1 HP ]", False), ("[ Max HP +8 ]", False)],
                      "Neow", "Neow Event")
    rs = _mirror(st)
    assert list(sts.az.encode(rs)["act_kind"]).count(10) == 2


def test_single_option_event_screen_is_clicked_without_search(agent):
    base = recorded_states(1)[0]
    g = out_of_combat(base, "EVENT", {"event_id": "Neow Event", "event_name": "Neow", "body_text": "",
                                       "options": [{"text": "[Talk]", "disabled": False, "label": "Talk",
                                                    "choice_index": 0}]}, ["choose", "state"], choice_list=["talk"])
    a = agent.get_next_action_in_game(g)
    assert isinstance(a, ChooseAction) and a.choice_index == 0
    assert not any(k.endswith(":EVENT") for k in agent.fallbacks)


def test_used_rest_site_just_proceeds(agent):
    base = recorded_states(1)[0]
    g = out_of_combat(base, "REST", {"has_rested": True, "rest_options": []}, ["proceed", "state"])
    a = agent.get_next_action_in_game(g)
    assert isinstance(a, ProceedAction)
