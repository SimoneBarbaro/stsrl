"""CLI entry point for `stsrl.trainer.game_self_play_trainer` — AlphaZero-style
self-play training for the out-of-combat (game-level) net, the game-level
counterpart to `stsrl.scripts` battle self-play launchers.

Usage:
    conda run -n stsrl python -m stsrl.scripts.run_game_self_play_training \
        --experiment-path experiments/game_mcts/self_play_v1 \
        --num-iterations 2000 \
        --warm-start-checkpoint experiments/hierarchical/ppo_scaleup2_fixed/checkpoint_best_game_joint.pt
"""
import argparse
import logging
from pathlib import Path

from stsrl.trainer.game_self_play_trainer import GameSelfPlayConfig, run_game_self_play_training

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Run game-level AlphaZero self-play training")
    p.add_argument("--experiment-path", type=str, required=True)
    p.add_argument("--num-iterations", type=int, required=True)
    p.add_argument("--warm-start-checkpoint", type=str, default=None)
    p.add_argument("--resume-from", type=str, default=None)
    p.add_argument("--run-name", type=str, default="game_self_play")
    p.add_argument("--device", type=str, default="cpu")

    p.add_argument("--num-simulations", type=int, default=100)
    p.add_argument("--c-puct", type=float, default=1.5)
    p.add_argument("--mcts-max-depth", type=int, default=20)
    p.add_argument("--battle-resolve-sims", type=int, default=100)
    p.add_argument("--mcts-batch-size", type=int, default=16)

    p.add_argument("--num-workers", type=int, default=1,
                   help="Ray actor pool size for parallel self-play generation (1 = sequential, single-process)")
    p.add_argument("--games-per-iteration", type=int, default=10)
    p.add_argument("--train-steps-per-iteration", type=int, default=50)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--replay-buffer-size", type=int, default=50_000,
                   help="Max replay-buffer steps (deque maxlen). Lower to cut resident memory; "
                        "each step holds a ~5785-float state (~23KB), so 50k ~= 1.15GB of states alone.")
    p.add_argument("--eval-interval", type=int, default=20)
    p.add_argument("--eval-num-games", type=int, default=20)
    p.add_argument("--eval-mcts-sims", type=int, default=100)
    p.add_argument("--seed", type=int, default=0)

    p.add_argument("--seed-states-path", type=str, default=None,
                   help="Recorded battle log to draw strong deep-floor starting states from "
                        "(e.g. resources/imitation/battle_logs_A0.log). Enables strong-starting-point seeding.")
    p.add_argument("--seed-fraction", type=float, default=0.0,
                   help="Fraction of self-play games per iteration started from a deep-floor recorded "
                        "state instead of floor 1 (0 = original always-floor-1 behavior).")
    p.add_argument("--seed-min-floor", type=int, default=17,
                   help="Only use recorded states at/after this floor for seeding (default 17 = past Act 1).")
    return p


def main():
    args = build_arg_parser().parse_args()
    config = GameSelfPlayConfig(
        num_simulations=args.num_simulations, c_puct=args.c_puct,
        mcts_max_depth=args.mcts_max_depth, battle_resolve_sims=args.battle_resolve_sims,
        mcts_batch_size=args.mcts_batch_size,
        num_workers=args.num_workers,
        games_per_iteration=args.games_per_iteration,
        train_steps_per_iteration=args.train_steps_per_iteration,
        batch_size=args.batch_size,
        replay_buffer_size=args.replay_buffer_size,
        eval_interval=args.eval_interval, eval_num_games=args.eval_num_games,
        eval_mcts_sims=args.eval_mcts_sims, seed=args.seed,
        seed_states_path=args.seed_states_path, seed_fraction=args.seed_fraction,
        seed_min_floor=args.seed_min_floor,
    )
    run_game_self_play_training(
        config=config,
        experiment_path=Path(args.experiment_path),
        num_iterations=args.num_iterations,
        warm_start_checkpoint=Path(args.warm_start_checkpoint) if args.warm_start_checkpoint else None,
        resume_from=Path(args.resume_from) if args.resume_from else None,
        device=args.device,
        run_name=args.run_name,
    )


if __name__ == "__main__":
    main()
