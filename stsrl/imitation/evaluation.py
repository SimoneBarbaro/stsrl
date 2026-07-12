"""Policy-agnostic battle evaluation harness — the project's compass.

Given *any* policy, this plays a set of held-out battles in the C++ sim and
reports **interpretable** outcomes (win-rate, HP preserved, turns, invalid-action
rate) — not the opaque shaped-reward returns the old evaluator produced. The
point is to score three policies with the identical harness:

- the **scrum teacher** (`sts.BattleAgent`) → the ceiling we are cloning toward,
- a **BC network** (mask-aware greedy/sampled),
- a **BC network + AlphaZeroMCTS** → does search add value over the raw prior.

A "policy" is a callable ``policy(obs, env) -> action`` returning either a global
``action_idx`` (int) or a ``sts.SearchAction``; ``StsBattleEnvironment.step``
accepts both. Passing both ``obs`` and ``env`` lets observation-based policies
(the network) and state-based policies (scrum, MCTS) share one interface.
"""
import logging
from dataclasses import dataclass, asdict
from typing import Callable, Dict, List, Optional

import numpy as np
import torch

import stsrl.slaythespire as sts
from stsrl.environments.battle_env import StsBattleFromSavesEnvironment
from stsrl.models.battle_policy_value_network import BattlePolicyValueNetwork

logger = logging.getLogger(__name__)

Policy = Callable[[dict, StsBattleFromSavesEnvironment], object]


@dataclass
class BattleResult:
    won: bool
    hp_preserved: float      # final_hp / starting_hp
    starting_hp: int
    final_hp: int
    turns: int
    steps: int
    invalid_actions: int


def play_battle(env: StsBattleFromSavesEnvironment, policy: Policy,
                max_steps: int = 500) -> Optional[BattleResult]:
    """Play a single battle to termination with ``policy``."""
    obs, _ = env.reset()
    if env.bc is None:
        return None
    starting_hp = env.starting_hp
    invalid = 0
    steps = 0

    while env.bc.outcome == sts.BattleOutcome.UNDECIDED and steps < max_steps:
        action = policy(obs, env)
        # Detect illegal action_idx choices against the current mask.
        if isinstance(action, (int, np.integer)) and not obs["action_mask"][int(action)]:
            invalid += 1
        obs, _, terminated, truncated, _ = env.step(action)
        steps += 1
        if terminated or truncated:
            break

    final_hp = env.bc.player.hp
    won = env.bc.outcome == sts.BattleOutcome.PLAYER_VICTORY
    return BattleResult(
        won=won,
        hp_preserved=(final_hp / starting_hp) if starting_hp > 0 else 0.0,
        starting_hp=starting_hp,
        final_hp=final_hp,
        turns=env.bc.turn,
        steps=steps,
        invalid_actions=invalid,
    )


def evaluate_policy(policy: Policy, battles: List[str], max_steps: int = 500,
                    label: str = "policy") -> Dict[str, float]:
    """Play every held-out battle once and aggregate interpretable metrics."""
    results: List[BattleResult] = []
    for i, battle in enumerate(battles):
        env = StsBattleFromSavesEnvironment(battles=[battle])
        try:
            res = play_battle(env, policy, max_steps=max_steps)
        except Exception as e:  # noqa: BLE001 - one bad battle shouldn't kill eval
            logger.warning("Battle %d failed for %s: %s", i, label, e)
            res = None
        if res is not None:
            results.append(res)

    if not results:
        logger.warning("No battles evaluated for %s", label)
        return {}

    metrics = {
        "n_battles": len(results),
        "win_rate": float(np.mean([r.won for r in results])),
        "mean_hp_preserved": float(np.mean([r.hp_preserved for r in results])),
        "std_hp_preserved": float(np.std([r.hp_preserved for r in results])),
        "mean_turns": float(np.mean([r.turns for r in results])),
        "invalid_action_rate": float(
            np.sum([r.invalid_actions for r in results])
            / max(1, np.sum([r.steps for r in results]))
        ),
    }
    logger.info(
        "[%s] win_rate=%.3f  hp_preserved=%.3f±%.3f  turns=%.1f  invalid=%.4f  (n=%d)",
        label, metrics["win_rate"], metrics["mean_hp_preserved"],
        metrics["std_hp_preserved"], metrics["mean_turns"],
        metrics["invalid_action_rate"], metrics["n_battles"],
    )
    return metrics


# --------------------------------------------------------------------------- #
# Policy factories
# --------------------------------------------------------------------------- #

def make_scrum_policy(num_simulations: int = 1000) -> Policy:
    """The teacher: native C++ battle-scrum searcher. Establishes the ceiling."""
    def policy(obs, env):
        searcher = sts.BattleAgent(env.bc)
        searcher.search(num_simulations)
        return searcher.best_action_sequence[0]
    return policy


def make_network_policy(net: BattlePolicyValueNetwork, deterministic: bool = True) -> Policy:
    """A trained policy+value network, choosing over legal actions only."""
    net.eval()

    def policy(obs, env):
        obs_t = torch.as_tensor(obs["observations"], dtype=torch.float32)
        mask = torch.as_tensor(np.asarray(obs["action_mask"]), dtype=torch.bool)
        return net.act(obs_t, mask, deterministic=deterministic)
    return policy


def make_mcts_policy(net: BattlePolicyValueNetwork, mcts_config=None) -> Policy:
    """Network-guided AlphaZero MCTS — tests whether search beats the raw prior."""
    from stsrl.mcts.alpha_zero_mcts import AlphaZeroMCTS, MCTSConfig

    config = mcts_config or MCTSConfig()

    def policy(obs, env):
        mcts = AlphaZeroMCTS(net, config)
        mcts.search(env.bc, config.num_simulations, game_context=env.gc)
        return mcts.get_best_action()
    return policy
