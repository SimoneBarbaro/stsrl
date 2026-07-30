"""Sim-budget sweep for GameMCTS on a trained game-self-play checkpoint.

The in-training eval (`evaluate_game_self_play`) already compares greedy vs
GameMCTS-guided play, but only at a single `eval_mcts_sims` (100), where the
two are near-identical. This sweeps the MCTS sim budget to answer the open
question directly: does *more* out-of-combat search lift floor / score /
victory over the greedy net, or is game-level search giving ~zero lift at any
budget?

Reuses `evaluate_game_self_play` verbatim (same battle-resolution-by-heuristic,
same metrics) — only `eval_mcts_sims` varies per run. Greedy is budget-
independent, so it's evaluated once as the baseline.

Usage:
    conda run -n stsrl python -m stsrl.scripts.sweep_game_mcts_budget \
        --checkpoint experiments/game_mcts/self_play_v1/checkpoint_last_game_self_play.pt \
        --budgets 100,200,400,800,1600 --num-games 40 \
        --out experiments/game_mcts/mcts_budget_sweep.json
"""
import argparse
import json
import logging
import time
from pathlib import Path

import numpy as np
import torch

import stsrl.slaythespire as sts  # noqa: F401  (ensures binary import / PLAYER_CLASS availability)
from stsrl.mcts.game_mcts import GameMCTSConfig
from stsrl.trainer.game_env_trainer import GameTrainConfig, build_game_network
from stsrl.trainer.game_self_play_trainer import (GameSelfPlayConfig,
                                                  evaluate_game_self_play)

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")


def load_net(checkpoint: Path, device: str):
    from stsrl.game_encoding import StsEncodings
    ckpt = torch.load(checkpoint, map_location=device, weights_only=False)
    net_cfg = GameTrainConfig(**{k: v for k, v in ckpt["net_config"].items()
                                 if k in {f.name for f in GameTrainConfig.__dataclass_fields__.values()}})
    num_actions = ckpt.get("num_actions", StsEncodings.encodingInstance.battle_action_space_size)
    net = build_game_network(net_cfg, num_actions=num_actions, device=device)
    net.load_state_dict(ckpt["model_state_dict"])
    net.eval()
    return net, ckpt.get("iteration", -1)


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="GameMCTS sim-budget sweep on a trained checkpoint")
    p.add_argument("--checkpoint", type=str,
                    default="experiments/game_mcts/self_play_v1/checkpoint_last_game_self_play.pt")
    p.add_argument("--budgets", type=str, default="100,200,400,800,1600")
    p.add_argument("--num-games", type=int, default=40)
    p.add_argument("--ascension", type=int, default=0)
    p.add_argument("--seed", type=int, default=12345)
    p.add_argument("--battle-resolve-sims", type=int, default=80)
    p.add_argument("--max-depth", type=int, default=20)
    p.add_argument("--mcts-batch-size", type=int, default=16)
    p.add_argument("--c-puct", type=float, default=1.5)
    p.add_argument("--device", type=str, default="cpu")
    p.add_argument("--out", type=Path, default=Path("experiments/game_mcts/mcts_budget_sweep.json"))
    return p


def main():
    args = build_arg_parser().parse_args()
    budgets = [int(b) for b in args.budgets.split(",")]

    net, ckpt_iter = load_net(Path(args.checkpoint), args.device)
    logger.info("Loaded checkpoint %s (iteration %s) on %s", args.checkpoint, ckpt_iter, args.device)

    rng = np.random.RandomState(args.seed)
    seeds = [int(s) for s in rng.randint(0, 2 ** 31 - 1, size=args.num_games)]

    base_config = GameSelfPlayConfig(
        ascension=args.ascension,
        battle_resolve_sims=args.battle_resolve_sims,
        mcts_batch_size=args.mcts_batch_size,
        mcts_max_depth=args.max_depth,
    )

    def mcts_cfg(sims: int) -> GameMCTSConfig:
        return GameMCTSConfig(
            num_simulations=sims, max_depth=args.max_depth,
            battle_resolve_sims=args.battle_resolve_sims, c_puct=args.c_puct,
        )

    # Greedy baseline is budget-independent — run it once (num_simulations here
    # is irrelevant to the greedy branch, which never touches the MCTS object).
    logger.info("=== Greedy baseline (n=%d) ===", args.num_games)
    t0 = time.time()
    greedy_full = evaluate_game_self_play(net, seeds, base_config, mcts_cfg(budgets[0]))
    greedy_time = time.time() - t0
    greedy = {k[len("greedy_"):]: v for k, v in greedy_full.items() if k.startswith("greedy_")}
    logger.info("greedy: floor=%.2f score=%.1f victory=%.3f (%.1fs)",
                greedy["mean_floor"], greedy["mean_final_score"], greedy["victory_rate"], greedy_time)

    import dataclasses
    results = []
    for sims in budgets:
        cfg = dataclasses.replace(base_config, eval_mcts_sims=sims)
        logger.info("=== GameMCTS sims=%d (n=%d) ===", sims, args.num_games)
        t0 = time.time()
        full = evaluate_game_self_play(net, seeds, cfg, mcts_cfg(sims))
        elapsed = time.time() - t0
        mcts = {k[len("mcts_"):]: v for k, v in full.items() if k.startswith("mcts_")}
        mcts["sims"] = sims
        mcts["wall_time_s"] = elapsed
        mcts["s_per_game"] = elapsed / args.num_games
        results.append(mcts)
        logger.info("mcts sims=%d: floor=%.2f score=%.1f victory=%.3f (%.1fs, %.2fs/game)",
                    sims, mcts["mean_floor"], mcts["mean_final_score"], mcts["victory_rate"],
                    elapsed, elapsed / args.num_games)

    output = {
        "config": {
            "checkpoint": args.checkpoint, "checkpoint_iteration": ckpt_iter,
            "budgets": budgets, "num_games": args.num_games, "ascension": args.ascension,
            "seed": args.seed, "battle_resolve_sims": args.battle_resolve_sims,
            "max_depth": args.max_depth, "c_puct": args.c_puct,
        },
        "greedy": {**greedy, "wall_time_s": greedy_time},
        "mcts_by_budget": results,
    }
    print(json.dumps(output, indent=2))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(output, f, indent=2)
        logger.info("Wrote %s", args.out)


if __name__ == "__main__":
    main()
