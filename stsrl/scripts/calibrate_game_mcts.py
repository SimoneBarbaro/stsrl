"""Calibration comparison: greedy game_net vs. `GameMCTS`-guided game_net,
holding the battle net fixed (greedy), on matched held-out seeds.

Neither `num_simulations` nor `max_depth`/`battle_resolve_sims` have any
prior calibration data in this codebase (no out-of-combat search has ever
existed here) — start cheap, inspect wall-clock and results, scale only if
healthy, per this project's established discipline.

Usage:
    conda run -n stsrl python -m stsrl.scripts.calibrate_game_mcts \
        --game-checkpoint experiments/hierarchical/ppo_scaleup2_fixed/checkpoint_best_game_joint.pt \
        --battle-checkpoint experiments/hierarchical/ppo_scaleup2_fixed/checkpoint_best_battle_joint.pt \
        --num-games 20 --mcts-sims 50 --max-depth 15 --battle-resolve-sims 50 \
        --out experiments/game_mcts/calibration_v1.json
"""
import argparse
import json
import logging
import time
from pathlib import Path

import numpy as np

from stsrl.game_encoding import StsEncodings
from stsrl.mcts.game_mcts import GameMCTSConfig
from stsrl.trainer.hierarchical_trainer import (HierarchicalTrainConfig, evaluate_game_level,
                                                 load_battle_net, load_game_net)

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Calibrate GameMCTS lift over greedy game-net play")
    p.add_argument("--game-checkpoint", type=str, required=True)
    p.add_argument("--battle-checkpoint", type=str, required=True)
    p.add_argument("--num-games", type=int, default=20)
    p.add_argument("--ascension", type=int, default=0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--mcts-sims", type=int, default=50)
    p.add_argument("--max-depth", type=int, default=15)
    p.add_argument("--battle-resolve-sims", type=int, default=50)
    p.add_argument("--mcts-batch-size", type=int, default=8)
    p.add_argument("--c-puct", type=float, default=1.0)
    p.add_argument("--out", type=Path, default=None)
    return p


def main():
    args = build_arg_parser().parse_args()
    config = HierarchicalTrainConfig(
        game_checkpoint=args.game_checkpoint,
        battle_checkpoint=args.battle_checkpoint,
        ascension=args.ascension,
        device="cpu",
        mcts_batch_size=args.mcts_batch_size,
    )
    game_net, _, _ = load_game_net(config, num_actions=StsEncodings.encodingInstance.game_action_space_size)
    battle_net, _ = load_battle_net(config)

    rng = np.random.RandomState(args.seed)
    seeds = [int(s) for s in rng.randint(0, 2**31 - 1, size=args.num_games)]

    logger.info(f"=== Baseline: greedy game_net, greedy battle_net (n={args.num_games}) ===")
    t0 = time.time()
    greedy_result = evaluate_game_level(game_net, battle_net, seeds, config)
    greedy_time = time.time() - t0
    logger.info(f"greedy: {greedy_result} ({greedy_time:.1f}s, {greedy_time / args.num_games:.2f}s/game)")

    game_mcts_config = GameMCTSConfig(
        num_simulations=args.mcts_sims, max_depth=args.max_depth,
        battle_resolve_sims=args.battle_resolve_sims, c_puct=args.c_puct,
    )
    logger.info(f"=== GameMCTS-guided game_net, greedy battle_net "
               f"(n={args.num_games}, sims={args.mcts_sims}, max_depth={args.max_depth}, "
               f"battle_resolve_sims={args.battle_resolve_sims}) ===")
    t0 = time.time()
    mcts_result = evaluate_game_level(game_net, battle_net, seeds, config, game_mcts_config=game_mcts_config)
    mcts_time = time.time() - t0
    logger.info(f"mcts: {mcts_result} ({mcts_time:.1f}s, {mcts_time / args.num_games:.2f}s/game)")

    result = {
        "config": {
            "num_games": args.num_games, "ascension": args.ascension, "seed": args.seed,
            "mcts_sims": args.mcts_sims, "max_depth": args.max_depth,
            "battle_resolve_sims": args.battle_resolve_sims, "c_puct": args.c_puct,
        },
        "greedy": greedy_result, "greedy_wall_time_s": greedy_time,
        "game_mcts": mcts_result, "game_mcts_wall_time_s": mcts_time,
        "game_mcts_s_per_game": mcts_time / args.num_games,
    }
    print(json.dumps(result, indent=2))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(result, f, indent=2)
        logger.info(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
