"""Headless BC data generation: play battles purely in the C++ sim using the
scrum teacher (`sts.BattleAgent`), no live game / CommunicationMod needed.

The original recorded log (`resources/imitation/battle_logs_A0.log`) came from
`record_battles.py` driving a real, live Slay the Spire process through
CommunicationMod — that machinery exists to capture *human* play for imitation
learning. For the scrum-teacher's own demonstrations there is nothing to
capture from a human: `sts.BattleAgent` is a pure C++ search agent that plays
just as well against the in-process sim (`StsBattleEnvironment`) as it does
against a live game, so this script generates arbitrarily many battles offline
and fast, directly producing `GameStateActionPair`s (see
`stsrl/imitation/behavioral_cloning.py`) with no JSON round-trip.

This exists because BC's value head was overfitting: with only ~101 distinct
game seeds in the original log, the network could memorize "which battle is
this" instead of learning a generalizable value function. Generating many more
distinct seeds attacks that root cause directly.

Usage:
    python -m stsrl.scripts.generate_bc_data \
        --num-battles 2000 \
        --num-simulations 1500 \
        --out resources/imitation/battle_logs_A0_generated.npz
"""
import argparse
import logging
import random
import time
from pathlib import Path

import numpy as np

import stsrl.slaythespire as sts
from stsrl.environments.battle_env import StsBattleEnvironment
from stsrl.game_encoding import StsEncodings
from stsrl.imitation.behavioral_cloning import GameStateActionPair
from stsrl.imitation.data_io import save_pairs_npz
from stsrl.imitation.trajectories import discounted_return_to_go_values_by_turn

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)


def generate_battle_trajectory(sim_seed: int, num_simulations: int,
                                value_discount_gamma: float, max_steps: int = 500, ascension: int = 0):
    """Play one battle to termination with the scrum teacher, returning
    `GameStateActionPair`s with per-state discounted return-to-go targets."""
    env = StsBattleEnvironment(ascension=ascension)
    obs, info = env.reset(seed=sim_seed)
    if env.bc is None or env.bc.outcome != sts.BattleOutcome.UNDECIDED:
        return []

    start_hp = env.starting_hp
    pending = []
    pending_turns = []
    steps = 0
    while env.bc.outcome == sts.BattleOutcome.UNDECIDED and steps < max_steps:
        searcher = sts.BattleAgent(env.bc)
        searcher.search(num_simulations)
        if not searcher.best_action_sequence:
            break
        action = searcher.best_action_sequence[0]
        action_idx = StsEncodings.encode_battle_action(action)
        # Encode now (state pre-action); value_target is patched once the
        # battle's outcome is known below.
        pending.append(GameStateActionPair(env.gc, env.bc, action_idx, value_target=0.0, seed=sim_seed))
        pending_turns.append(env.bc.turn)
        obs, reward, terminated, truncated, info = env.step(action)
        steps += 1
        if terminated or truncated:
            break

    final_hp = env.bc.player.hp if env.bc is not None else None
    final_potions = len(env.bc.potions) if env.bc is not None else None
    final_gold = env.bc.player.gold if env.bc is not None else None
    targets = discounted_return_to_go_values_by_turn(
        start_hp, final_hp, pending_turns, gamma=value_discount_gamma,
        potion_count=final_potions, gold=final_gold)
    for pair, target in zip(pending, targets):
        pair.value_target = target
    return pending


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Headless BC data generation via the scrum teacher")
    parser.add_argument("--num-battles", type=int, default=2000)
    parser.add_argument("--num-simulations", type=int, default=1500,
                        help="Teacher search budget per action. The original live-game recordings "
                             "used a much larger budget (600k) for a handful of hours-long games; "
                             "this is tuned for throughput across many more distinct battles instead.")
    parser.add_argument("--value-discount-gamma", type=float, default=0.98)
    parser.add_argument("--max-steps", type=int, default=500)
    parser.add_argument("--ascension", type=int, default=0,
                        help="Ascension level for GameContext (deck/relic generation and monster "
                             "difficulty scaling). Intended for building an ascension curriculum: "
                             "generate one dataset per level via separate script invocations.")
    parser.add_argument("--seed", type=int, default=0, help="Seeds this script's own RNG for reproducibility")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--log-every", type=int, default=50)
    return parser


def main():
    args = build_arg_parser().parse_args()
    random.seed(args.seed)
    rng = np.random.default_rng(args.seed)

    all_pairs = []
    start_time = time.time()
    for i in range(args.num_battles):
        # StsBattleEnvironment.reset() passes this same seed into both
        # sts.GameContext(...) (accepts arbitrarily large ints) and
        # bc.randomize_rng_counters(seed) (a 32-bit int parameter) — stay
        # within int32 range so the latter doesn't overflow.
        sim_seed = int(rng.integers(0, 2**31 - 1))
        try:
            pairs = generate_battle_trajectory(
                sim_seed, args.num_simulations, args.value_discount_gamma, args.max_steps, args.ascension)
            all_pairs.extend(pairs)
        except Exception as e:  # noqa: BLE001 - one bad seed shouldn't kill a multi-hour generation run
            logger.warning(f"Battle {i} (seed={sim_seed}) failed: {e}")

        if (i + 1) % args.log_every == 0:
            elapsed = time.time() - start_time
            rate = (i + 1) / elapsed
            eta = (args.num_battles - i - 1) / rate if rate > 0 else float("inf")
            logger.info(
                f"[{i + 1}/{args.num_battles}] {len(all_pairs)} pairs so far "
                f"({rate:.2f} battles/s, ETA {eta / 60:.1f} min)"
            )

    if not all_pairs:
        logger.error("No pairs generated; nothing to save")
        return

    save_pairs_npz(all_pairs, args.out)
    logger.info(f"Done: {len(all_pairs)} pairs from {args.num_battles} battles "
               f"in {(time.time() - start_time) / 60:.1f} min")


if __name__ == "__main__":
    main()
