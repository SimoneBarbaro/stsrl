"""Phase 3 pipeline: record shards (crash safety), replay buffer -> loss, learner checkpoint/resume."""

from __future__ import annotations

import struct
import time

import numpy as np
import pytest
import torch

sts = pytest.importorskip("stsrl.slaythespire")

from stsrl.az.config import RunConfig, RunDir  # noqa: E402
from stsrl.az.learner import Learner, batch_to_tensors  # noqa: E402
from stsrl.az.model import az_loss, build_model  # noqa: E402
from stsrl.az.records import (  # noqa: E402
    FRAME,
    ShardTailer,
    ShardWriter,
    list_shards,
    parse_record,
    read_frames,
    shard_path,
)
from stsrl.az.schema import Schema  # noqa: E402


def generate_records(n_games: int = 40, seed: int = 3) -> list[bytes]:
    """Self-play with a uniform stand-in evaluator (no model): fast, valid records."""
    cfg = sts.az.EngineConfig()
    cfg.num_threads = 4
    cfg.games_per_thread = 8
    cfg.full_simulations = 8
    cfg.fast_simulations = 4
    cfg.p_full = 0.5
    cfg.seed = seed
    eng = sts.az.Engine(cfg)
    eng.start()
    recs: list[bytes] = []
    t0 = time.time()
    try:
        while len(recs) < n_games and time.time() - t0 < 120:
            b = eng.wait_batch(4096, 20)
            if b is not None:
                n, a = b["act_kind"].shape
                eng.submit(b["id"], np.zeros((n, a), np.float32), np.full(n, 0.5, np.float32),
                           np.full((n, 56), 1 / 56, np.float32), np.full((n, 55), 0.3, np.float32))
            recs.extend(eng.pop_records())
    finally:
        eng.stop()
    recs.extend(eng.pop_records())
    return recs


@pytest.fixture(scope="module")
def records() -> list[bytes]:
    r = generate_records()
    assert len(r) >= 40
    return r


def test_record_parse(records):
    s = parse_record(records[0])
    assert s.n_steps > 0 and 1 <= s.final_floor <= 55 and s.n_searched >= s.n_full


def test_shards_roundtrip_and_torn_tail(tmp_path, records):
    w = ShardWriter(tmp_path, rotate_s=1e9)
    w.write(records[:10], model_version=5)
    w.close()
    p = shard_path(tmp_path, w.idx)
    frames, end, bad = read_frames(p)
    assert [f.payload for f in frames] == records[:10] and bad == 0 and all(f.model_version == 5 for f in frames)
    # A torn frame at the tail (crash mid-write) is not returned and does not move the cursor past it.
    with open(p, "ab") as f:
        f.write(FRAME.pack(b"AZF1", len(records[10]), 0, 5) + records[10][:7])
    frames2, end2, _ = read_frames(p)
    assert len(frames2) == 10 and end2 == end
    # A corrupted payload is skipped and counted.
    data = bytearray(p.read_bytes()[:end])
    data[FRAME.size + 3] ^= 0xFF
    p.write_bytes(bytes(data))
    frames3, _, bad3 = read_frames(p)
    assert len(frames3) == 9 and bad3 == 1


def test_tailer_follows_new_shards(tmp_path, records):
    w1 = ShardWriter(tmp_path, rotate_s=1e9)
    w1.write(records[:5], 1)
    w1.close()
    t = ShardTailer(tmp_path)
    assert len(t.poll()) == 5 and t.poll() == []
    w2 = ShardWriter(tmp_path, rotate_s=1e9)  # a restart opens a new shard
    w2.write(records[5:12], 2)
    w2.close()
    got = t.poll()
    assert [f.payload for f in got] == records[5:12] and t.shard == w2.idx
    assert list_shards(tmp_path) == [w1.idx, w2.idx]


def test_replay_batch_trains(records):
    schema = Schema.from_engine()
    rc = sts.az.ReplayConfig()
    rc.capacity = 10**6
    buf = sts.az.ReplayBuffer(rc)
    added = buf.add_records(records, 4)
    assert added > 0 and buf.counters()["mismatches"] == 0
    b = buf.sample(64, 1)
    inputs, targets = batch_to_tensors(b, schema.num_floors, torch.device("cpu"))
    assert torch.allclose(targets["policy"].sum(-1), torch.ones(64), atol=1e-3)
    assert torch.allclose(targets["soft_policy"].sum(-1), torch.ones(64), atol=1e-3)
    assert torch.allclose(targets["outcome"].sum(-1), torch.ones(64), atol=1e-3)
    # Policy support stays inside the legal action list.
    assert bool(((targets["policy"] > 0) <= (inputs["act_kind"] != 0)).all())
    model = build_model(schema, "S")
    loss, m = az_loss(model, inputs, targets)
    assert torch.isfinite(loss)
    loss.backward()


def test_model_upgrade_kickstart_and_resume(tmp_path, records):
    run = RunDir(tmp_path / "run")
    run.create()
    cfg = RunConfig(name="u", batch_size=16, min_replay=1, max_reuse=1e9, warmup_steps=1, ingest_threads=2,
                    upgrade_pretrain_steps=2, kickstart_max_steps=3)
    run.save_config(cfg)
    w = ShardWriter(run.games, rotate_s=1e9)
    w.write(records, 0)
    w.close()
    lr = Learner(run, cfg, device="cpu")
    lr.ingest()
    lr.publish_weights()
    lr.start_upgrade()
    assert lr.current_size() == "M" and lr.teacher is not None and lr.pretrain_left == 2
    lr.train_step(lr.buffer.sample(16, 1))
    published = torch.load(run.weights / "latest.pt", weights_only=False)
    assert published["model_size"] == "S"  # still the teacher while pretraining
    lr.train_step(lr.buffer.sample(16, 2))  # pretraining ends: the student is published
    published = torch.load(run.weights / "latest.pt", weights_only=False)
    assert published["model_size"] == "M" and published["budget"] == [128, 24] and published["utility_mode"] == "split"
    assert lr.teacher is not None  # kickstarting continues
    lr.save_checkpoint()
    l2 = Learner(run, cfg, device="cpu")
    assert l2.load_checkpoint()
    assert l2.current_size() == "M" and l2.teacher_size == "S" and l2.utility_mode == "split"
    for _ in range(3):
        l2.train_step(l2.buffer.sample(16, l2.step) if l2.buffer.size() else lr.buffer.sample(16, 3))
    assert l2.teacher is None  # kickstart step limit reached


def test_learner_checkpoint_resume(tmp_path, records):
    run = RunDir(tmp_path / "run")
    run.create()
    cfg = RunConfig(name="t", batch_size=32, min_replay=1, max_reuse=1e9, replay_min_capacity=10**6,
                    warmup_steps=1, ingest_threads=2)
    run.save_config(cfg)
    w = ShardWriter(run.games, rotate_s=1e9)
    w.write(records[:25], 0)
    w.close()

    l1 = Learner(run, cfg, device="cpu")
    l1.ingest()
    size1 = l1.buffer.size()
    assert l1.games_ingested == 25 and size1 > 0
    for _ in range(3):
        l1.train_step(l1.buffer.sample(cfg.batch_size, l1.step))
    l1.save_checkpoint()
    w = ShardWriter(run.games, rotate_s=1e9)  # more games arrive after the checkpoint
    w.write(records[25:], 0)
    w.close()

    l2 = Learner(run, cfg, device="cpu")
    assert l2.load_checkpoint()
    assert l2.step == 3 and l2.games_ingested == 25 and l2.stats.total_games == 25
    for k, v in l1.model.state_dict().items():
        assert torch.equal(v, l2.model.state_dict()[k])
    l2.rebuild_replay()
    assert l2.buffer.size() == size1          # the window before the cursor is rebuilt exactly
    l2.ingest()
    assert l2.games_ingested == len(records)  # and tailing continues after the cursor, no duplicates
