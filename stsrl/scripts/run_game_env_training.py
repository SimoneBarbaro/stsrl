"""Phase-A game (out-of-combat) policy training + credit-assignment comparison.

Trains an out-of-combat policy on `StsSkipbattleEnvironment` (battles resolved
by the C++ heuristic) and compares several credit-assignment reward designs
under identical conditions. See `stsrl/trainer/game_env_trainer.py` for the
algorithm and the arm definitions (`REWARD_ARMS`).

Run one arm:
    conda run -n stsrl python -m stsrl.scripts.run_game_env_training \
        --arm dense_score_hp --num-iterations 200 \
        --experiment-dir experiments/game_env/run1

Run every arm back-to-back on matched seeds and print a comparison table
(this is the intended Phase-A experiment):
    conda run -n stsrl python -m stsrl.scripts.run_game_env_training \
        --arm all --num-iterations 200 --episodes-per-iteration 16 \
        --battle-sims 200 --experiment-dir experiments/game_env/compare1

Phase B: bootstrap the battle cost from a trained battle net instead of the
C++ heuristic (`--battle-checkpoint`). Compares against the Phase-A winner
(`dense_score_hp`) by default:
    conda run -n stsrl python -m stsrl.scripts.run_game_env_training \
        --arm phase_b --num-iterations 200 --episodes-per-iteration 16 \
        --battle-checkpoint experiments/self_play/run1/checkpoint_last_self_play_v1.pt \
        --experiment-dir experiments/game_env/phase_b_compare1
"""
import argparse
import json
import logging
from pathlib import Path

from stsrl.trainer.game_env_trainer import (PHASE_B_REWARD_ARMS, REWARD_ARMS,
                                            GameTrainConfig, run_game_env_training)

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)

ALL_ARMS = {**REWARD_ARMS, **PHASE_B_REWARD_ARMS}


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Phase-A/B out-of-combat policy training / arm comparison")
    p.add_argument("--arm", type=str, default="all",
                   help="Credit-assignment arm to train, or 'all' (Phase-A arms), or 'phase_b' "
                        f"(Phase-A winner dense_score_hp + the Phase-B bootstrap arms). "
                        f"Options: {list(ALL_ARMS)}")
    p.add_argument("--battle-checkpoint", type=str, default=None,
                   help="Trained battle checkpoint (self-play or BC format). Required for the "
                        "Phase-B bootstrap arms (bootstrap_only, bootstrap_hybrid); resolves "
                        "battles with this network instead of the C++ heuristic when set.")
    p.add_argument("--experiment-dir", type=Path, required=True)
    p.add_argument("--num-iterations", type=int, default=200)
    p.add_argument("--episodes-per-iteration", type=int, default=16)
    p.add_argument("--battle-sims", type=int, default=200,
                   help="C++ battle-resolution budget per action (env difficulty; fixed across arms)")
    p.add_argument("--ascension", type=int, default=0)
    p.add_argument("--max-episode-steps", type=int, default=250)
    p.add_argument("--learning-rate", type=float, default=3e-4)
    p.add_argument("--entropy-coef", type=float, default=0.01)
    p.add_argument("--value-loss-weight", type=float, default=0.5)
    p.add_argument("--eval-interval", type=int, default=10)
    p.add_argument("--eval-num-games", type=int, default=20)
    p.add_argument("--no-ceiling", action="store_true",
                   help="Skip the (slow) C++ full-game ceiling eval.")
    p.add_argument("--eval-ceiling-sims", type=int, default=500)
    p.add_argument("--seed", type=int, default=0)
    return p


def _print_comparison(results: dict):
    print("\n" + "=" * 100)
    print("PHASE-A CREDIT-ASSIGNMENT COMPARISON  (greedy eval on held-out seeds)")
    print("=" * 100)
    header = f"{'arm':<22}{'win_rate':>10}{'final_score':>13}{'floor':>8}{'act':>7}{'final_hp':>10}"
    print(header)
    print("-" * len(header))
    # Reference lines (identical across arms — pulled from any run).
    any_run = next(iter(results.values()))
    for ref_name, ref in [("CEILING (C++ agent)", any_run.get("ceiling")),
                          ("RANDOM baseline", any_run.get("random_baseline"))]:
        if ref:
            print(f"{ref_name:<22}{ref.get('victory_rate', float('nan')):>10.3f}"
                  f"{ref.get('mean_final_score', float('nan')):>13.1f}"
                  f"{ref.get('mean_floor', float('nan')):>8.1f}"
                  f"{ref.get('mean_act', float('nan')):>7.1f}{'-':>10}")
    print("-" * len(header))
    for arm, summ in results.items():
        ev = summ["final_eval"]
        print(f"{arm:<22}{ev['victory_rate']:>10.3f}{ev['mean_final_score']:>13.1f}"
              f"{ev['mean_floor']:>8.1f}{ev['mean_act']:>7.1f}{ev['mean_final_hp']:>10.1f}")
    print("=" * 100)
    best = max(results.items(), key=lambda kv: kv[1]["final_eval"]["mean_final_score"])
    print(f"Best by mean_final_score: {best[0]} "
          f"({best[1]['final_eval']['mean_final_score']:.1f})\n")


def main():
    args = build_arg_parser().parse_args()
    config = GameTrainConfig(
        battle_sims=args.battle_sims,
        ascension=args.ascension,
        episodes_per_iteration=args.episodes_per_iteration,
        max_episode_steps=args.max_episode_steps,
        learning_rate=args.learning_rate,
        entropy_coef=args.entropy_coef,
        value_loss_weight=args.value_loss_weight,
        eval_interval=args.eval_interval,
        eval_num_games=args.eval_num_games,
        eval_ceiling=not args.no_ceiling,
        eval_ceiling_sims=args.eval_ceiling_sims,
        seed=args.seed,
        battle_checkpoint=args.battle_checkpoint,
    )

    if args.arm == "all":
        arms = list(REWARD_ARMS.values())
    elif args.arm == "phase_b":
        if not args.battle_checkpoint:
            raise SystemExit("--arm phase_b requires --battle-checkpoint")
        arms = [REWARD_ARMS["dense_score_hp"], *PHASE_B_REWARD_ARMS.values()]
    elif args.arm in ALL_ARMS:
        if args.arm in PHASE_B_REWARD_ARMS and not args.battle_checkpoint:
            raise SystemExit(f"--arm {args.arm} requires --battle-checkpoint")
        arms = [ALL_ARMS[args.arm]]
    else:
        raise SystemExit(f"Unknown arm '{args.arm}'. Options: {list(ALL_ARMS)}, 'all', or 'phase_b'.")

    results = {}
    for reward_cfg in arms:
        logger.info(f"===== Training arm '{reward_cfg.name}' =====")
        summary = run_game_env_training(
            reward_cfg, config, experiment_path=args.experiment_dir,
            num_iterations=args.num_iterations, run_name=reward_cfg.name)
        results[reward_cfg.name] = summary

    with open(args.experiment_dir / "comparison.json", "w") as f:
        json.dump(results, f, indent=2, default=str)

    if len(results) > 1:
        _print_comparison(results)
    logger.info(f"Wrote comparison to {args.experiment_dir / 'comparison.json'}")


if __name__ == "__main__":
    main()
