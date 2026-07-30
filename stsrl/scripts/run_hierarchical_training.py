"""Phase-C joint hierarchical training + arm comparison (frozen battle net vs.
jointly-updated battle net). See `stsrl/trainer/hierarchical_trainer.py` for
the algorithm and what's being compared.

Run one arm:
    conda run -n stsrl python -m stsrl.scripts.run_hierarchical_training \
        --arm frozen_battle --num-iterations 60 \
        --game-checkpoint experiments/game_env/floor_bootstrap_scaleup1/checkpoint_best_floor_bootstrap.pt \
        --battle-checkpoint experiments/self_play/run2_newreward/checkpoint_last_newreward_v1.pt \
        --experiment-dir experiments/hierarchical/compare1

Run both arms back-to-back on matched seeds:
    conda run -n stsrl python -m stsrl.scripts.run_hierarchical_training \
        --arm all --num-iterations 60 \
        --game-checkpoint ... --battle-checkpoint ... \
        --experiment-dir experiments/hierarchical/compare1
"""
import argparse
import json
import logging
from pathlib import Path

from stsrl.trainer.hierarchical_trainer import (HierarchicalTrainConfig, run_hierarchical_training,
                                                 verify_checkpoint)

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)

ARMS = ["frozen_battle", "joint"]


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Phase-C hierarchical joint-training arm comparison")
    p.add_argument("--arm", type=str, default="all", choices=[*ARMS, "all"])
    p.add_argument("--algorithm", type=str, default="reinforce",
                   choices=["reinforce", "ppo", "alphazero"],
                   help="reinforce: today's baseline. ppo: clipped-surrogate updates for both nets. "
                        "alphazero: battle net trains via real MCTS self-play distillation (arm=joint "
                        "only); game net falls back to ppo (no out-of-combat MCTS exists).")
    p.add_argument("--ppo-epochs", type=int, default=4)
    p.add_argument("--ppo-clip-eps", type=float, default=0.2)
    p.add_argument("--ppo-minibatch-size", type=int, default=256)
    p.add_argument("--alphazero-train-sims", type=int, default=25)
    p.add_argument("--alphazero-temperature", type=float, default=1.0)
    p.add_argument("--game-checkpoint", type=str, required=True)
    p.add_argument("--battle-checkpoint", type=str, required=True)
    p.add_argument("--experiment-dir", type=Path, required=True)
    p.add_argument("--num-iterations", type=int, default=60)
    p.add_argument("--episodes-per-iteration", type=int, default=4)
    p.add_argument("--max-episode-steps", type=int, default=1500)
    p.add_argument("--ascension", type=int, default=0)
    p.add_argument("--game-learning-rate", type=float, default=3e-4)
    p.add_argument("--battle-learning-rate", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--entropy-coef", type=float, default=0.01)
    p.add_argument("--hp-delta-weight", type=float, default=0.0,
                   help="Dense HP-preservation shaping on the game agent's own steps "
                        "(fractional-HP delta * weight). 0.0 preserves prior behavior.")
    p.add_argument("--shop-visit-weight", type=float, default=0.0,
                   help="Bonus reward for the game agent when it routes onto a shop room. "
                        "0.0 preserves prior behavior.")
    p.add_argument("--power-card-low-hp-penalty", type=float, default=0.0,
                   help="Penalty applied to the acting battle_N agent when it plays a Power "
                        "card while its own HP fraction is below --power-card-low-hp-threshold. "
                        "0.0 preserves prior behavior.")
    p.add_argument("--power-card-low-hp-threshold", type=float, default=0.5,
                   help="HP fraction below which a Power-card play is penalized.")
    p.add_argument("--potion-use-penalty", type=float, default=0.0,
                   help="Penalty applied to the acting battle_N agent when it drinks a potion "
                        "while its own HP fraction is above --potion-use-hp-threshold. "
                        "0.0 preserves prior behavior.")
    p.add_argument("--potion-use-hp-threshold", type=float, default=0.6,
                   help="HP fraction above which a potion use is penalized.")
    p.add_argument("--battle-bc-weight", type=float, default=0.0,
                   help="Weight for an auxiliary cross-entropy-to-teacher-action loss during battle "
                        "PPO training, sampled from --battle-bc-log-path. 0.0 preserves prior behavior.")
    p.add_argument("--battle-bc-log-path", type=str, default="resources/imitation/battle_logs_A0.log",
                   help="Prerecorded scrum-teacher battle log used for --battle-bc-weight.")
    p.add_argument("--eval-interval", type=int, default=5)
    p.add_argument("--eval-num-games", type=int, default=8)
    p.add_argument("--eval-battle-count", type=int, default=30)
    p.add_argument("--no-ceiling", action="store_true")
    p.add_argument("--eval-ceiling-sims", type=int, default=10_000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--verify", action="store_true",
                   help="Skip training; run the expensive full-tier end-to-end MCTS verification "
                        "on --game-checkpoint/--battle-checkpoint instead (use this on the winning "
                        "arm's saved checkpoints after a cheap comparison run).")
    p.add_argument("--verify-num-games", type=int, default=6)
    p.add_argument("--verify-num-battles", type=int, default=20)
    p.add_argument("--verify-mcts-sims", type=int, default=150)
    return p


def _print_comparison(results: dict):
    print("\n" + "=" * 135)
    print("PHASE-C JOINT-TRAINING COMPARISON  (greedy game eval; battle eval shown greedy + MCTS)")
    print("=" * 135)
    header = (f"{'arm':<16}{'game_win':>10}{'game_score':>12}{'game_floor':>11}"
             f"{'bat_win(gr)':>12}{'bat_hp(gr)':>11}{'bat_win(mcts)':>14}{'bat_hp(mcts)':>13}")
    print(header)
    print("-" * len(header))
    any_run = next(iter(results.values()))
    ceiling = any_run.get("ceiling")
    if ceiling:
        print(f"{'CEILING (C++)':<16}{ceiling.get('victory_rate', float('nan')):>10.3f}"
              f"{ceiling.get('mean_final_score', float('nan')):>12.1f}"
              f"{ceiling.get('mean_floor', float('nan')):>11.1f}{'-':>12}{'-':>11}{'-':>14}{'-':>13}")
    print("-" * len(header))
    for arm, summ in results.items():
        ge = summ["final_game_eval"]
        be = summ["final_battle_eval"]
        be_gr = be.get("greedy", {})
        be_mcts = be.get("mcts", {})
        print(f"{arm:<16}{ge['victory_rate']:>10.3f}{ge['mean_final_score']:>12.1f}"
              f"{ge['mean_floor']:>11.1f}{be_gr.get('win_rate', float('nan')):>12.3f}"
              f"{be_gr.get('mean_hp_preserved', float('nan')):>11.3f}"
              f"{be_mcts.get('win_rate', float('nan')):>14.3f}"
              f"{be_mcts.get('mean_hp_preserved', float('nan')):>13.3f}")
    print("=" * 135)


def main():
    args = build_arg_parser().parse_args()
    config = HierarchicalTrainConfig(
        ascension=args.ascension,
        episodes_per_iteration=args.episodes_per_iteration,
        max_episode_steps=args.max_episode_steps,
        game_learning_rate=args.game_learning_rate,
        battle_learning_rate=args.battle_learning_rate,
        weight_decay=args.weight_decay,
        entropy_coef=args.entropy_coef,
        hp_delta_weight=args.hp_delta_weight,
        shop_visit_weight=args.shop_visit_weight,
        power_card_low_hp_penalty=args.power_card_low_hp_penalty,
        power_card_low_hp_threshold=args.power_card_low_hp_threshold,
        potion_use_penalty=args.potion_use_penalty,
        potion_use_hp_threshold=args.potion_use_hp_threshold,
        battle_bc_weight=args.battle_bc_weight,
        battle_bc_log_path=args.battle_bc_log_path,
        eval_interval=args.eval_interval,
        eval_num_games=args.eval_num_games,
        eval_battle_count=args.eval_battle_count,
        eval_ceiling=not args.no_ceiling,
        eval_ceiling_sims=args.eval_ceiling_sims,
        seed=args.seed,
        game_checkpoint=args.game_checkpoint,
        battle_checkpoint=args.battle_checkpoint,
        algorithm=args.algorithm,
        ppo_epochs=args.ppo_epochs,
        ppo_clip_eps=args.ppo_clip_eps,
        ppo_minibatch_size=args.ppo_minibatch_size,
        alphazero_train_sims=args.alphazero_train_sims,
        alphazero_temperature=args.alphazero_temperature,
    )

    if args.verify:
        args.experiment_dir.mkdir(parents=True, exist_ok=True)
        result = verify_checkpoint(
            args.game_checkpoint, args.battle_checkpoint, config,
            num_games=args.verify_num_games, num_battles=args.verify_num_battles,
            mcts_sims=args.verify_mcts_sims)
        with open(args.experiment_dir / "verify.json", "w") as f:
            json.dump(result, f, indent=2, default=str)
        logger.info(f"Wrote verification to {args.experiment_dir / 'verify.json'}")
        return

    arms = ARMS if args.arm == "all" else [args.arm]

    results = {}
    for arm in arms:
        logger.info(f"===== Training arm '{arm}' =====")
        summary = run_hierarchical_training(
            arm, config, num_iterations=args.num_iterations,
            experiment_path=args.experiment_dir, run_name=arm)
        results[arm] = summary

    with open(args.experiment_dir / "comparison.json", "w") as f:
        json.dump(results, f, indent=2, default=str)

    if len(results) > 1:
        _print_comparison(results)
    logger.info(f"Wrote comparison to {args.experiment_dir / 'comparison.json'}")


if __name__ == "__main__":
    main()
