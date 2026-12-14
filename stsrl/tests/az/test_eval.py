import json

import torch

from stsrl.az import eval as az_eval
from stsrl.az.config import RunConfig, RunDir
from stsrl.az.model import build_model
from stsrl.az.records import parse_record, read_frames
from stsrl.az.schema import Schema


def test_wilson_bounds_contain_estimate():
    lo, hi = az_eval.wilson(30, 100)
    assert lo < 0.30 < hi
    assert az_eval.wilson(0, 50)[0] == 0.0
    assert az_eval.wilson(50, 50)[1] == 1.0


def test_mcnemar_symmetric_and_extreme():
    assert az_eval.mcnemar_p(0, 0) == 1.0
    assert az_eval.mcnemar_p(5, 5) == 1.0
    assert az_eval.mcnemar_p(20, 2) < 0.001
    assert abs(az_eval.mcnemar_p(3, 9) - az_eval.mcnemar_p(9, 3)) < 1e-12


def test_eval_seed_set_is_fixed():
    assert az_eval.eval_seeds(3) == az_eval.eval_seeds(3)
    assert az_eval.eval_seeds(2, offset=5)[0] == az_eval.EVAL_SEED_BASE + 5


def test_eval_end_to_end_tiny(tmp_path):
    """Untrained model on CPU: each budget plays exactly the fixed seeds once, results are paired."""
    run = RunDir(tmp_path / "run")
    run.create()
    run.save_config(RunConfig())
    schema = Schema.from_engine()
    model = build_model(schema, "S")
    torch.save({"state_dict": model.state_dict(), "model_size": "S", "version": 7, "utility_mode": "FH"},
               run.weights / "latest.pt")

    az_eval.main(["--run", str(run.root), "--budgets", "2", "4", "--games", "3", "--threads", "2",
                  "--max-decisions", "200", "--device", "cpu"])

    res = json.loads((run.root / "eval" / "v7_A0.json").read_text())
    seeds = {str(s) for s in az_eval.eval_seeds(3)}
    for b in ("2", "4"):
        assert res["budgets"][b]["games"] == 3
        assert set(res["per_seed"][b]) == seeds
        frames, _, bad = read_frames(run.root / "eval" / f"v7_A0_b{b}.azr")
        assert bad == 0 and len(frames) == 3
        for f in frames:
            s, steps = parse_record(f.payload, with_steps=True)
            assert s.ascension == 0
            assert not any(st[2] & 16 for st in steps)  # no forced picks in evaluation
            assert not any(st[6] for st in steps)       # no training targets recorded
    assert res["paired"]["4_vs_2"]["games"] == 3
