"""Tests for the token transformer, the utility function and the target helpers (no C++ engine needed)."""

import numpy as np
import pytest
import torch

from stsrl.az.model import MODEL_SIZES, LossWeights, az_loss, build_model, count_parameters
from stsrl.az.schema import MANAGER, WORKER, Schema
from stsrl.az.utility import (
    blend_value_targets,
    soft_policy_target,
    terminal_utility,
    utility,
)

SCHEMA = Schema()


def make_batch(b=4, t=12, a=9, seed=0, n_tokens=None, n_actions=None, schema=SCHEMA):
    g = torch.Generator().manual_seed(seed)
    n_tokens = n_tokens or [t] * b
    n_actions = n_actions or [a] * b
    tok_type = torch.zeros(b, t, dtype=torch.long)
    tok_cat = torch.zeros(b, t, schema.n_cat, dtype=torch.long)
    tok_num = torch.zeros(b, t, schema.n_num)
    act_kind = torch.zeros(b, a, dtype=torch.long)
    act_src = torch.full((b, a), -1, dtype=torch.long)
    act_tgt = torch.full((b, a), -1, dtype=torch.long)
    act_feat = torch.zeros(b, a, schema.n_act_feat)
    for i in range(b):
        nt, na = n_tokens[i], n_actions[i]
        tok_type[i, 0] = 1  # RUN token
        tok_type[i, 1:nt] = torch.randint(2, schema.n_token_types, (nt - 1,), generator=g)
        tok_cat[i, :nt] = torch.randint(1, schema.cat_vocab, (nt, schema.n_cat), generator=g)
        tok_num[i, :nt] = torch.rand(nt, schema.n_num, generator=g)
        act_kind[i, :na] = torch.randint(1, schema.n_action_kinds, (na,), generator=g)
        act_src[i, :na] = torch.randint(-1, nt, (na,), generator=g)
        act_tgt[i, :na] = torch.randint(-1, nt, (na,), generator=g)
        act_feat[i, :na] = torch.rand(na, schema.n_act_feat, generator=g)
    return {
        "tok_type": tok_type, "tok_cat": tok_cat, "tok_num": tok_num,
        "act_kind": act_kind, "act_src": act_src, "act_tgt": act_tgt, "act_feat": act_feat,
        "head_id": torch.tensor([i % 2 for i in range(b)]),
        "root_head": torch.tensor([i % 2 for i in range(b)]),
        "floor": torch.randint(1, schema.num_floors + 1, (b,), generator=g),
    }


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    m = build_model(SCHEMA, "S")
    m.eval()
    return m


def test_output_shapes_and_action_masking(model):
    batch = make_batch(n_actions=[9, 3, 1, 5])
    out = model(batch)
    assert out["policy_logits"].shape == (4, 9)
    assert out["outcome_logits"].shape == (4, SCHEMA.n_outcome)
    assert out["hp_now_logits"].shape == (4, SCHEMA.hp_bins)
    assert out["hp_floor"].shape == (4, SCHEMA.num_floors)
    probs = torch.softmax(out["policy_logits"], -1)
    assert torch.all(probs[1, 3:] == 0) and torch.all(probs[2, 1:] == 0)
    assert torch.allclose(probs.sum(-1), torch.ones(4))
    assert torch.all((out["hp_floor"] >= 0) & (out["hp_floor"] <= 1))


def test_head_id_selects_manager_or_worker_head(model):
    batch = make_batch(b=2)
    batch["head_id"] = torch.tensor([MANAGER, MANAGER])
    lm = model(batch)["policy_logits"]
    batch["head_id"] = torch.tensor([WORKER, WORKER])
    lw = model(batch)["policy_logits"]
    assert not torch.allclose(lm, lw)
    batch["head_id"] = torch.tensor([MANAGER, WORKER])
    mixed = model(batch)["policy_logits"]
    assert torch.allclose(mixed[0], lm[0]) and torch.allclose(mixed[1], lw[1])


def test_padding_invariance(model):
    """Extra padded tokens and actions must not change any real output (batching correctness)."""
    small = make_batch(b=1, t=7, a=4, seed=3)
    big = make_batch(b=1, t=20, a=11, seed=99)
    for k in ("tok_type", "tok_cat", "tok_num"):
        big[k].zero_()
        big[k][:, :7] = small[k]
    for k in ("act_kind", "act_feat"):
        big[k].zero_()
        big[k][:, :4] = small[k]
    for k in ("act_src", "act_tgt"):
        big[k].fill_(-1)
        big[k][:, :4] = small[k]
    for k in ("head_id", "root_head", "floor"):
        big[k] = small[k]
    o_s, o_b = model(small), model(big)
    assert torch.allclose(o_s["policy_logits"], o_b["policy_logits"][:, :4], atol=1e-5)
    assert torch.allclose(o_s["outcome_logits"], o_b["outcome_logits"], atol=1e-5)
    assert torch.allclose(o_s["hp_floor"], o_b["hp_floor"], atol=1e-5)


def test_token_permutation_invariance(model):
    """Token order (except the RUN token at index 0) carries no information.

    This lets the draw pile be encoded as an unordered multiset without leaking order.
    """
    batch = make_batch(b=1, t=10, a=6, seed=5)
    perm = torch.cat([torch.tensor([0]), torch.randperm(9, generator=torch.Generator().manual_seed(1)) + 1])
    inv = torch.argsort(perm)
    pb = dict(batch)
    for k in ("tok_type", "tok_cat", "tok_num"):
        pb[k] = batch[k][:, perm]
    for k in ("act_src", "act_tgt"):
        idx = batch[k]
        pb[k] = torch.where(idx >= 0, inv[idx.clamp(min=0)], idx)
    o, op = model(batch), model(pb)
    assert torch.allclose(o["policy_logits"], op["policy_logits"], atol=1e-5)
    assert torch.allclose(o["outcome_logits"], op["outcome_logits"], atol=1e-5)


@pytest.mark.parametrize("mode", ["FH", "split"])
def test_utility_bounds(model, mode):
    batch = make_batch(b=8, seed=11)
    out = model.evaluate(batch, utility_mode=mode)
    u = out["utility"]
    assert u.shape == (8,)
    assert torch.all((u >= 0) & (u <= 1))


@pytest.mark.parametrize("mode", ["FH", "split"])
@pytest.mark.parametrize("root_head", [MANAGER, WORKER])
def test_utility_matches_terminal_utility_for_certain_outcomes(mode, root_head):
    nf = SCHEMA.num_floors
    rng = np.random.default_rng(0)
    for won, death_floor in [(True, 0), (False, 1), (False, 17), (False, nf)]:
        floor = 10
        hp = rng.uniform(0, 1, nf)
        if not won:
            hp[death_floor - 1:] = 0.0
        logits = torch.full((1, nf + 1), -50.0)
        logits[0, nf if won else death_floor - 1] = 50.0
        u = utility(logits, torch.tensor(hp, dtype=torch.float32)[None], torch.tensor([floor]),
                    torch.tensor([root_head]), mode, nf).item()
        ut = terminal_utility(won, death_floor, hp, floor, root_head, mode, nf)
        assert u == pytest.approx(ut, abs=1e-5)


def test_utility_orders_outcomes_sensibly():
    nf = SCHEMA.num_floors
    hp = torch.full((1, nf), 0.3)

    def u_for(cls):
        logits = torch.full((1, nf + 1), -50.0)
        logits[0, cls] = 50.0
        return utility(logits, hp, torch.tensor([5]), torch.tensor([WORKER]), "FH", nf).item()

    assert u_for(4) < u_for(20) < u_for(nf - 1) < u_for(nf)  # die on 5 < die on 21 < die on nf < win


def test_loss_backward_and_overfit():
    torch.manual_seed(0)
    m = build_model(SCHEMA, "S")
    batch = make_batch(b=8, seed=7)
    a = batch["act_kind"].shape[1]
    tgt_pol = torch.zeros(8, a)
    tgt_pol[torch.arange(8), torch.randint(0, a, (8,))] = 1.0
    outcome = torch.zeros(8, SCHEMA.n_outcome)
    outcome[torch.arange(8), torch.randint(0, SCHEMA.n_outcome, (8,))] = 1.0
    targets = {
        "policy": tgt_pol, "soft_policy": tgt_pol, "has_policy": torch.tensor([1, 1, 1, 1, 0, 0, 1, 1]).bool(),
        "outcome": outcome, "hp_now": torch.randint(0, SCHEMA.hp_bins, (8,)),
        "hp_floor": torch.rand(8, SCHEMA.num_floors), "hp_floor_mask": torch.rand(8, SCHEMA.num_floors) > 0.3,
    }
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3)
    first = None
    for _ in range(60):
        loss, metrics = az_loss(m, batch, targets, LossWeights())
        assert torch.isfinite(loss)
        opt.zero_grad()
        loss.backward()
        opt.step()
        first = first if first is not None else loss.detach().item()
    assert loss.item() < 0.5 * first


def test_parameter_counts_in_planned_ranges():
    counts = {k: count_parameters(build_model(SCHEMA, k)) for k in MODEL_SIZES}
    assert 0.3e6 < counts["S"] < 1.2e6, counts
    assert 1.0e6 < counts["M"] < 4.0e6, counts
    assert 3.5e6 < counts["L"] < 12e6, counts


def test_soft_policy_target_flattens_and_keeps_support():
    p = np.array([0.9, 0.1, 0.0, 0.0])
    s = soft_policy_target(p)
    assert s.sum() == pytest.approx(1.0)
    assert s[2] == 0 and s[3] == 0
    assert s[1] > p[1] and s[0] < p[0]


def test_blend_value_targets():
    observed = np.tile(np.array([[0.0, 1.0]]), (3, 1))
    preds = np.array([[1.0, 0.0], [1.0, 0.0], [1.0, 0.0]])
    out = blend_value_targets(observed, preds, lam=0.0, observed_weight=0.5)
    assert np.allclose(out, 0.5)  # lam=0 means the EWA is the prediction itself
    out = blend_value_targets(observed, preds, lam=1.0, observed_weight=0.5)
    assert np.allclose(out, observed)  # lam=1 means everything falls on the observed tail


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_cuda_fp16_inference_matches_fp32(model):
    batch = make_batch(b=6, seed=21)
    ref = model.evaluate(batch, "FH")
    m16 = build_model(SCHEMA, "S")
    m16.load_state_dict(model.state_dict())
    m16 = m16.cuda().half().eval()
    cb = {k: v.cuda() for k, v in batch.items()}
    out = m16.evaluate(cb, "FH")
    assert torch.allclose(out["utility"].float().cpu(), ref["utility"], atol=2e-2)
    p_ref = torch.softmax(ref["policy_logits"], -1)
    p16 = torch.softmax(out["policy_logits"].float().cpu(), -1)
    assert (p_ref - p16).abs().max() < 2e-2
