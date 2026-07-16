"""AlphaZero self-play training entry point.

Warm-starts from a BC checkpoint (`stsrl.imitation.training`'s
`BattlePolicyValueNetwork` format) and runs the self-play loop in
`stsrl.trainer.self_play_trainer`. See that module's docstring for the
algorithm. TensorBoard logs go to `<experiment-dir>/tensorboard/<run-name>`.

Usage (smoke test — a handful of cheap iterations to sanity-check the loop):
    python -m stsrl.scripts.run_self_play_training \
        --warm-start experiments/bc/imitation_v4_tuned/checkpoint_best_simple.pt \
        --experiment-dir experiments/self_play/smoke \
        --num-iterations 2 --games-per-iteration 3 --num-simulations 50

This has NOT yet been run as a real (many-iteration, high-simulation-count)
training loop — per project direction, that waits until BC is confirmed
"good enough" first. The smoke test only verifies the loop runs end-to-end
and starts from a sensible baseline.
"""
import argparse
import logging
from pathlib import Path

from stsrl.trainer.self_play_trainer import SelfPlayConfig, run_self_play_training

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="AlphaZero self-play training")
    parser.add_argument("--warm-start", type=Path, default=None,
                        help="BC checkpoint to warm-start the network from")
    parser.add_argument("--resume-from", type=Path, default=None,
                        help="Self-play checkpoint to resume from (mutually exclusive with --warm-start)")
    parser.add_argument("--experiment-dir", type=Path, required=True)
    parser.add_argument("--run-name", type=str, default="self_play")
    parser.add_argument("--num-iterations", type=int, default=100)
    parser.add_argument("--games-per-iteration", type=int, default=20)
    parser.add_argument("--num-simulations", type=int, default=200)
    parser.add_argument("--train-steps-per-iteration", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--replay-buffer-size", type=int, default=50_000)
    parser.add_argument("--buffer-save-interval", type=int, default=50,
                        help="Save the (potentially multi-GB) replay buffer snapshot every N "
                             "iterations instead of every iteration, to a separate file from the "
                             "model checkpoint. A crash loses at most N iterations of buffer "
                             "freshness, in exchange for far less disk I/O per iteration.")
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--c-puct", type=float, default=1.25)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--temperature-decay-moves", type=int, default=15,
                        help="Number of moves per game to sample at --temperature before "
                             "switching to --temperature-final for the rest of the game.")
    parser.add_argument("--temperature-final", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--no-batched-search", action="store_true",
                        help="Disable batched (virtual-loss) leaf evaluation; falls back to one "
                             "network call per simulation. Batched is faster with no quality loss "
                             "in testing, so this is opt-out, not opt-in.")
    parser.add_argument("--mcts-batch-size", type=int, default=32)
    parser.add_argument("--eval-interval", type=int, default=100,
                        help="Run the held-out evaluation harness (win-rate/HP-preserved vs the "
                             "scrum teacher ceiling) every N iterations, log it to TensorBoard under "
                             "eval/*, and save a non-overwritten checkpoint snapshot. 0 disables it.")
    parser.add_argument("--eval-num-battles", type=int, default=30)
    parser.add_argument("--eval-mcts-sims", type=int, default=200)
    parser.add_argument("--eval-teacher-sims", type=int, default=500)
    return parser


def main():
    args = build_arg_parser().parse_args()
    if bool(args.warm_start) == bool(args.resume_from):
        raise SystemExit("Provide exactly one of --warm-start or --resume-from")

    config = SelfPlayConfig(
        num_simulations=args.num_simulations,
        c_puct=args.c_puct,
        temperature=args.temperature,
        temperature_decay_moves=args.temperature_decay_moves,
        temperature_final=args.temperature_final,
        games_per_iteration=args.games_per_iteration,
        train_steps_per_iteration=args.train_steps_per_iteration,
        batch_size=args.batch_size,
        replay_buffer_size=args.replay_buffer_size,
        buffer_save_interval=args.buffer_save_interval,
        eval_interval=args.eval_interval,
        eval_num_battles=args.eval_num_battles,
        eval_mcts_sims=args.eval_mcts_sims,
        eval_teacher_sims=args.eval_teacher_sims,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        seed=args.seed,
        use_batched_search=not args.no_batched_search,
        mcts_batch_size=args.mcts_batch_size,
    )
    summary = run_self_play_training(
        config,
        experiment_path=args.experiment_dir,
        num_iterations=args.num_iterations,
        warm_start_checkpoint=args.warm_start,
        resume_from=args.resume_from,
        run_name=args.run_name,
    )
    logger.info(f"Self-play training complete: {summary}")


if __name__ == "__main__":
    main()
