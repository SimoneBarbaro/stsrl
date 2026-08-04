"""Self-play fine-tuning on a boss/elite-weighted battle-start distribution.

The stratified baseline (`stratified_battle_eval.py`) showed the current
self-play net loses to the C++ base policy on every tier, worst on boss
(-0.17 win) and elite (-0.13 win), and that MCTS even *hurts* boss win-rate —
a signature of poor value/policy priors on boss states. The root cause is
distributional: the mainline self-play loop draws start states from
`StsBattleEnvironment`'s uniform-random walk, which is ~73% normal early-act
encounters with incoherent decks, so the net rarely trains on real boss/elite
states.

This runner fixes that: it draws self-play start states from the recorded
battle pool (`battle_logs_A0.log`, which carries `room_type`), **oversampled
toward boss/elite**, while holding out a per-tier slice for a leakage-free
stratified evaluation logged every eval interval. Warm-starts from the current
best net so we fine-tune rather than restart.

Usage (from repo root, conda env stsrl):
  python -m stsrl.scripts.run_battle_selfplay_finetune \
      --warm-start experiments/self_play/run2_newreward/checkpoint_last_newreward_v1.pt \
      --experiment-dir experiments/self_play/boss_finetune --run-name boss_ft \
      --num-iterations 200 --games-per-iteration 20 --num-simulations 100 \
      --frac-boss 0.4 --frac-elite 0.4 --frac-normal 0.2 \
      --eval-per-tier 20 --eval-interval 10
"""
import argparse
import logging
from pathlib import Path

import numpy as np

from stsrl.environments.battle_env import load_prerecorded_battle
from stsrl.imitation.evaluation import classify_battle
from stsrl.trainer.self_play_trainer import SelfPlayConfig, run_self_play_training

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)


def build_pools(eval_per_tier: int, fracs: dict, pool_size: int, seed: int):
    """Split recorded battles into a held-out per-tier eval set and a
    tier-weighted training start pool (no overlap between the two)."""
    battles = [b.strip() for b in load_prerecorded_battle(num_battles=None) if b.strip()]
    by_tier = {"normal": [], "elite": [], "boss": []}
    for b in battles:
        try:
            tier = classify_battle(b)["tier"]
        except Exception:
            continue
        if tier in by_tier:
            by_tier[tier].append(b)

    rng = np.random.default_rng(seed)
    eval_tagged = []
    train_by_tier = {}
    for tier, items in by_tier.items():
        items = list(items)
        rng.shuffle(items)
        n_eval = min(eval_per_tier, len(items) // 2)  # never hold out more than half
        eval_slice = items[:n_eval]
        train_slice = items[n_eval:]
        eval_tagged.extend((b, {"tier": tier}) for b in eval_slice)
        train_by_tier[tier] = train_slice
        logger.info("tier %-6s: total=%d -> eval=%d train=%d", tier, len(items), len(eval_slice), len(train_slice))

    # Weighted training pool: replicate each tier's train battles to a size
    # proportional to its target fraction, so random.choice over the pool draws
    # tiers at ~the requested frequencies regardless of raw counts.
    train_pool = []
    for tier, frac in fracs.items():
        src = train_by_tier.get(tier, [])
        if not src or frac <= 0:
            continue
        target = int(round(frac * pool_size))
        reps = int(np.ceil(target / len(src)))
        expanded = (src * reps)[:target]
        train_pool.extend(expanded)
    rng.shuffle(train_pool)
    logger.info("training start pool size=%d (target fracs=%s)", len(train_pool), fracs)
    return train_pool, eval_tagged


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--warm-start", type=Path, default=None)
    ap.add_argument("--resume-from", type=Path, default=None)
    ap.add_argument("--experiment-dir", type=Path, required=True)
    ap.add_argument("--run-name", default="boss_ft")
    ap.add_argument("--num-iterations", type=int, default=200)
    ap.add_argument("--games-per-iteration", type=int, default=20)
    ap.add_argument("--num-simulations", type=int, default=100)
    ap.add_argument("--train-steps-per-iteration", type=int, default=50)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--replay-buffer-size", type=int, default=50_000)
    ap.add_argument("--learning-rate", type=float, default=1e-4)
    ap.add_argument("--hp-penalty-weight", type=float, default=0.0,
                    help="Dense HP-preservation shaping weight (0=off). Penalizes winning "
                         "trajectories by post-state damage taken, to close the HP gap vs cpp.")
    ap.add_argument("--use-teacher-policy", action="store_true",
                    help="Distill cpp: collect data with the C++ base searcher picking actions "
                         "(one-hot policy targets) instead of the net's MCTS. Teaches cpp's HP-efficient play.")
    ap.add_argument("--teacher-sims", type=int, default=200,
                    help="C++ base searcher per-move budget when --use-teacher-policy is set.")
    ap.add_argument("--hp-leaf-weight", type=float, default=0.0,
                    help="Leaf-rollout-resolved MCTS blend weight for self-play collection (0=off). "
                         "See SelfPlayConfig.hp_leaf_weight.")
    ap.add_argument("--leaf-rollout-sims", type=int, default=0,
                    help="cpp rollout budget to resolve non-terminal collection leaves toward a "
                         "real terminal before scoring (0=off, the prior default behavior).")
    ap.add_argument("--forced-playout-c", type=float, default=0.0,
                    help="Forced playouts + policy-target pruning at the search root during "
                         "collection (Wu 2019 SS3.3; 0=off). See MCTSConfig.forced_playout_c.")
    ap.add_argument("--c-puct", type=float, default=1.25)
    ap.add_argument("--mcts-batch-size", type=int, default=32)
    ap.add_argument("--frac-boss", type=float, default=0.4)
    ap.add_argument("--frac-elite", type=float, default=0.4)
    ap.add_argument("--frac-normal", type=float, default=0.2)
    ap.add_argument("--pool-size", type=int, default=3000)
    ap.add_argument("--eval-per-tier", type=int, default=20)
    ap.add_argument("--eval-interval", type=int, default=10)
    ap.add_argument("--eval-mcts-sims", type=int, default=100)
    ap.add_argument("--eval-teacher-sims", type=int, default=500)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    if bool(args.warm_start) == bool(args.resume_from):
        raise SystemExit("Provide exactly one of --warm-start or --resume-from")

    fracs = {"boss": args.frac_boss, "elite": args.frac_elite, "normal": args.frac_normal}
    train_pool, eval_tagged = build_pools(args.eval_per_tier, fracs, args.pool_size, args.seed)

    config = SelfPlayConfig(
        num_simulations=args.num_simulations,
        c_puct=args.c_puct,
        games_per_iteration=args.games_per_iteration,
        train_steps_per_iteration=args.train_steps_per_iteration,
        batch_size=args.batch_size,
        replay_buffer_size=args.replay_buffer_size,
        learning_rate=args.learning_rate,
        hp_penalty_weight=args.hp_penalty_weight,
        use_teacher_policy=args.use_teacher_policy,
        teacher_sims=args.teacher_sims,
        hp_leaf_weight=args.hp_leaf_weight,
        leaf_rollout_sims=args.leaf_rollout_sims,
        forced_playout_c=args.forced_playout_c,
        mcts_batch_size=args.mcts_batch_size,
        eval_interval=args.eval_interval,
        eval_mcts_sims=args.eval_mcts_sims,
        eval_teacher_sims=args.eval_teacher_sims,
        seed=args.seed,
    )
    summary = run_self_play_training(
        config,
        experiment_path=args.experiment_dir,
        num_iterations=args.num_iterations,
        warm_start_checkpoint=args.warm_start,
        resume_from=args.resume_from,
        run_name=args.run_name,
        device=args.device,
        start_battles=train_pool,
        eval_tagged_battles=eval_tagged,
    )
    logger.info("Fine-tune complete: %s", summary)


if __name__ == "__main__":
    main()
