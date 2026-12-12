"""Encoder contract tests: legality of the canonical action list, no hidden-information leaks, and
compatibility with the model.

The leak test relies on `determinize` changing only hidden information (RNG streams, seed,
draw order below the known top, relic pools, future encounters). So a state and any determinization
of it must encode to the same token multiset and the same action set.
"""

import numpy as np
import pytest
import torch

sts = pytest.importorskip("stsrl.slaythespire")
az = sts.az

from stsrl.az.batching import collate  # noqa: E402
from stsrl.az.model import build_model  # noqa: E402
from stsrl.az.schema import Schema  # noqa: E402

SCHEMA = Schema.from_engine()


def random_playout(seed, policy_seed, max_steps=3000, skip_battles=False, visit=None):
    s = az.RunState.new_run(seed, seed % 21)
    s.set_skip_battles(skip_battles)
    rng = np.random.default_rng(policy_seed)
    for _ in range(max_steps):
        if s.is_terminal():
            break
        if visit is not None:
            visit(s)
        n = az.num_actions(s)
        assert n > 0, "non-terminal state with an empty action list"
        az.apply_action(s, int(rng.integers(n)))
    return s


def canonical(enc):
    """Order-independent form: tokens sorted by content, action src/tgt remapped, actions sorted."""
    t = enc["tok_type"].shape[0]
    keys = [tuple(enc["tok_type"][i:i + 1].tolist() + enc["tok_cat"][i].tolist()
                  + np.round(enc["tok_num"][i], 5).tolist()) for i in range(t)]
    order = sorted(range(t), key=lambda i: keys[i])
    rank = {old: new for new, old in enumerate(order)}
    tokens = [keys[i] for i in order]
    acts = []
    for j in range(enc["act_kind"].shape[0]):
        s, g = int(enc["act_src"][j]), int(enc["act_tgt"][j])
        acts.append((int(enc["act_kind"][j]), keys[s] if s >= 0 else None, keys[g] if g >= 0 else None,
                     tuple(np.round(enc["act_feat"][j], 5).tolist())))
    return tokens, sorted(acts, key=repr), enc["head_id"], enc["floor"]


def test_schema_from_engine_builds_model():
    assert SCHEMA.n_token_types == 12 and SCHEMA.num_floors == 55
    m = build_model(SCHEMA, "S")
    assert m is not None


def test_random_play_every_listed_action_is_legal_and_runs_end_to_end():
    """Uniform random play over the canonical list, with and without battles: never crashes,
    never empty while non-terminal, never truncated."""
    stats = {"truncated": 0, "max_tokens": 0, "max_actions": 0, "states": 0}

    def visit(s):
        e = az.encode(s)
        stats["states"] += 1
        stats["truncated"] += int(e["truncated"])
        stats["max_tokens"] = max(stats["max_tokens"], e["tok_type"].shape[0])
        stats["max_actions"] = max(stats["max_actions"], e["act_kind"].shape[0])
        assert np.all(e["act_src"] < e["tok_type"].shape[0]) and np.all(e["act_tgt"] < e["tok_type"].shape[0])
        assert np.all(e["tok_cat"] < SCHEMA.cat_vocab) and np.all(e["tok_cat"] >= 0)
        assert np.all(e["act_kind"] > 0) and np.all(e["act_kind"] < SCHEMA.n_action_kinds)
        assert np.all(np.isfinite(e["tok_num"]))

    floors = []
    for g in range(30):
        s = random_playout(1000 + g, g, visit=visit)
        floors.append(s.floor)
    for g in range(10):
        s = random_playout(5000 + g, g, max_steps=6000, skip_battles=True, visit=visit)
        floors.append(s.floor)
    assert stats["truncated"] == 0, stats
    assert max(floors) >= 40, floors  # the skip-battle runs reach late acts: shops, events, rest sites, boss relics
    print(stats)


def test_determinize_does_not_change_the_encoding():
    """No leaks: resampling hidden information never changes what the model sees."""
    checked = {"battle": 0, "out_of_combat": 0}

    def visit(s):
        if np.random.default_rng(abs(hash((s.floor, s.cur_hp, az.num_actions(s))))).random() > 0.3:
            return
        base = canonical(az.encode(s))
        for k in range(3):
            d = s.copy()
            az.determinize(d, 1000 + k)
            assert canonical(az.encode(d)) == base, "determinize changed the encoding: hidden information leak"
        checked["battle" if s.in_battle else "out_of_combat"] += 1

    for g in range(30):
        random_playout(2000 + g, g, max_steps=1500, visit=visit)
    for g in range(4):
        random_playout(7000 + g, g, max_steps=3000, skip_battles=True, visit=visit)
    assert checked["battle"] > 100 and checked["out_of_combat"] > 50, checked


def test_encoded_batch_runs_through_model():
    states = []
    s = az.RunState.new_run(42, 0)
    rng = np.random.default_rng(0)
    for _ in range(200):
        if s.is_terminal():
            break
        states.append(az.encode(s))
        az.apply_action(s, int(rng.integers(az.num_actions(s))))
    batch = collate(states[:64], SCHEMA)
    m = build_model(SCHEMA, "S").eval()
    out = m.evaluate(batch, "FH")
    assert out["policy_logits"].shape[0] == len(states[:64])
    probs = torch.softmax(out["policy_logits"], -1)
    n_act = (batch["act_kind"] != 0).sum(-1)
    for i in range(probs.shape[0]):
        assert torch.allclose(probs[i, : n_act[i]].sum(), torch.tensor(1.0), atol=1e-4)
    assert torch.all((out["utility"] >= 0) & (out["utility"] <= 1))


def test_multi_select_is_sequential_toggles_plus_confirm():
    """Find a Gambling Chip / EXHAUST_MANY state under random play and check the toggle protocol."""
    found = False
    for g in range(400):
        s = az.RunState.new_run(30000 + g, 0)
        rng = np.random.default_rng(g)
        for _ in range(3000):
            if s.is_terminal():
                break
            e = az.encode(s)
            kinds = e["act_kind"].tolist()
            toggle, confirm = 7, 8  # ACT_MULTI_TOGGLE, ACT_MULTI_CONFIRM
            if confirm in kinds:
                found = True
                assert kinds.count(confirm) == 1
                if toggle in kinds:
                    before = s.multi_select_mask
                    az.apply_action(s, kinds.index(toggle))
                    assert s.multi_select_mask != before and bin(s.multi_select_mask).count("1") == bin(before).count("1") + 1
                    e2 = az.encode(s)
                    assert confirm in e2["act_kind"].tolist()
                az.apply_action(s, az.encode(s)["act_kind"].tolist().index(confirm))
                assert s.multi_select_mask == 0
                break
            az.apply_action(s, int(rng.integers(len(kinds))))
        if found:
            break
    if not found:
        pytest.skip("no multi-select state reached under random play")
