"""Phase-A out-of-combat ("game") policy training + credit-assignment A/B.

This is the first step of the full-game (hierarchical) effort: train a policy
that makes the *out-of-combat* decisions (map path, card/relic/potion rewards,
shop, campfire, events) while battles are auto-resolved by the C++ heuristic
(`StsSkipbattleEnvironment`). Isolating the out-of-combat problem lets us reach
a decent "game manager" quickly, exactly as battle play was bootstrapped first.

**Why this file exists / what it measures.** The open question for Phase A is
*credit assignment*: the only unambiguous reward, `GameContext.get_final_score()`,
is ~45 decisions away from the start (see `investigate_full_game.py`). Rather
than guess a reward design, this trainer makes the reward a pluggable
`RewardConfig` and the training loop identical across configs, so several
credit-assignment schemes can be trained under matched conditions and compared
on the same training curves + held-out eval. The comparison — not any single
run — is the deliverable of Phase A.

**Algorithm.** Vanilla policy gradient (REINFORCE) with a learned value
baseline and an entropy bonus — deliberately *not* PPO and *not* MCTS (per
project direction those are out of scope for the game policy; MCTS over the
out-of-combat tree with card/map RNG chance nodes is a separate, heavier
effort). The point is a simple, transparent learner whose *only* moving part
across arms is the return definition, so differences are attributable to the
credit-assignment scheme and nothing else.

The network is the same `BattlePolicyValueNetwork` class used for battles (so a
game checkpoint stays format-compatible for later hierarchical phases), with the
game-specific `GameEmbeddingModule` encoder over the 5785-dim game observation.
"""
import dataclasses
import json
import logging
import random
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter

import stsrl.slaythespire as sts
from stsrl.environments.constants import PLAYER_CLASS
from stsrl.environments.sts_env import StsSkipbattleEnvironment
from stsrl.game_encoding import StsEncodings
from stsrl.models.battle_policy_value_network import (BattlePolicyValueNetwork,
                                                      masked_log_softmax, masked_softmax)
from stsrl.models.game_embeddings import GameEmbeddingModule

logger = logging.getLogger(__name__)


class BattleNetResolver:
    """Phase-B "battle worker": resolves combats with a trained
    `BattlePolicyValueNetwork` (greedy, no search) instead of the C++
    heuristic — see `StsSkipbattleEnvironment`'s `battle_resolver` hook.

    Two roles at once: (1) plays the battle, faster than tree search and
    consistent with the network that will eventually be the actual battle
    worker in the joint (Phase C) system; (2) exposes `predict_value`, a
    single forward pass on the pre-battle state, as a *bootstrapped* cost
    estimate the game trainer can use as a reward the instant a battle is
    entered — before the outcome is known — rather than waiting for the real
    post-battle HP delta (which is what Phase A's `dense_score_hp` used).
    """

    def __init__(self, net: BattlePolicyValueNetwork, device: str = "cpu"):
        self.net = net.eval()
        self.device = device

    @torch.no_grad()
    def predict_value(self, gc, bc) -> float:
        obs = StsEncodings.encode_battle(gc, bc) / StsEncodings.nniInstance.getBattleObservationMaximums()
        state = torch.tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        _, value = self.net(state)
        return float(value.item())

    @torch.no_grad()
    def act(self, gc, bc):
        obs = StsEncodings.encode_battle(gc, bc) / StsEncodings.nniInstance.getBattleObservationMaximums()
        mask = np.asarray(bc.get_valid_actions_mask(), dtype=bool)
        state = torch.tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        mask_t = torch.tensor(mask, dtype=torch.bool, device=self.device).unsqueeze(0)
        action_idx = self.net.act(state, mask_t, deterministic=True)
        return StsEncodings.decode_battle_action(action_idx)


@dataclasses.dataclass
class RewardConfig:
    """Defines one credit-assignment "arm". All rewards are normalized to keep
    discounted returns roughly within the value head's tanh range [-1, 1].

    Per out-of-combat step (which may include one auto-resolved battle):
        r_t = score_delta_weight * (score_after - score_before) / score_norm
              + floor_delta_weight * (floor_after - floor_before) / floor_norm
              - hp_cost_weight       * hp_lost / max_hp                    (real, post-battle)
              + bootstrap_value_weight * battle_net_value_pred             (predicted, pre-battle)
    Plus, on the terminal step:
        r_T += terminal_score_weight * final_score / score_norm
        r_T += victory_bonus if the run was won else loss_penalty

    ``bootstrap_value_weight`` is the Phase-B addition: `battle_net_value_pred`
    is the trained battle network's value estimate (tanh, [-1,1]) at the
    *start* of a battle the game policy just entered — a bootstrapped cost
    signal available before the battle plays out, vs. `hp_cost_weight`'s real
    but only-available-after-the-fact HP delta. Requires a `BattleNetResolver`
    to be wired into the environment (`GameTrainConfig.battle_checkpoint`);
    it is 0.0 (a no-op reward term) otherwise.

    ``floor_delta_weight`` isolates floor progression from `get_final_score()`,
    which also folds in gold/kill/deck bonuses. Floor advances by ~1 per
    real step and is the dominant, lowest-noise driver of final score (see
    investigate_full_game.py's floor/score correlation) — a candidate for a
    cleaner dense signal than the full score delta, especially where the
    battle-net resolver's stochastic HP outcomes make `hp_cost_weight` noisy.
    """
    name: str = "custom"
    score_delta_weight: float = 0.0     # dense per-step score progress
    floor_delta_weight: float = 0.0     # dense per-step floor progress (isolated from score noise)
    hp_cost_weight: float = 0.0         # penalize HP lost to battles (real, post-battle)
    bootstrap_value_weight: float = 0.0  # battle-net predicted value (Phase B, pre-battle)
    terminal_score_weight: float = 0.0  # sparse terminal final-score reward
    victory_bonus: float = 0.0
    loss_penalty: float = 0.0
    gamma: float = 0.99
    score_norm: float = 1000.0
    floor_norm: float = 20.0

    def to_dict(self) -> Dict:
        return dataclasses.asdict(self)


# The arms compared in Phase A. Each isolates a hypothesis about how to carry
# the terminal-score signal back across the ~45-decision horizon.
REWARD_ARMS: Dict[str, RewardConfig] = {
    # H1: pure sparse terminal reward — can PG even propagate it 45 steps back?
    "terminal_only": RewardConfig(
        name="terminal_only", terminal_score_weight=1.0, gamma=0.99),
    # H2: dense per-step score progress (telescopes to ~the same final score,
    # but delivered where the credit is earned).
    "dense_score": RewardConfig(
        name="dense_score", score_delta_weight=1.0, gamma=0.99),
    # H3: dense score progress minus the HP the auto-resolved battles cost — the
    # Phase-A analog of the Phase-B battle-value bootstrap (real HP cost now,
    # predicted HP cost later).
    "dense_score_hp": RewardConfig(
        name="dense_score_hp", score_delta_weight=1.0, hp_cost_weight=0.5, gamma=0.99),
    # H4: H3 plus an explicit win/lose terminal signal.
    "dense_score_hp_win": RewardConfig(
        name="dense_score_hp_win", score_delta_weight=1.0, hp_cost_weight=0.5,
        victory_bonus=1.0, loss_penalty=0.0, gamma=0.99),
}

# Phase-B arms: bootstrap the battle cost from the trained battle net's
# pre-battle value prediction instead of (or alongside) the real post-battle
# HP cost. Requires GameTrainConfig.battle_checkpoint to be set; compared
# against the Phase-A winner (`dense_score_hp`) under otherwise-identical
# conditions, same discipline as Phase A.
PHASE_B_REWARD_ARMS: Dict[str, RewardConfig] = {
    # B1: pure bootstrap — replace the real HP-cost term entirely with the
    # battle net's own pre-battle value estimate.
    "bootstrap_only": RewardConfig(
        name="bootstrap_only", score_delta_weight=1.0, bootstrap_value_weight=0.5, gamma=0.99),
    # B2: hybrid — both the real (delayed) HP cost and the predicted
    # (immediate) bootstrap estimate, each at half weight of their Phase-A/B1
    # counterparts so the combined magnitude stays comparable.
    "bootstrap_hybrid": RewardConfig(
        name="bootstrap_hybrid", score_delta_weight=1.0, hp_cost_weight=0.25,
        bootstrap_value_weight=0.25, gamma=0.99),
    # B3: floor progress instead of full score delta — isolates the dominant,
    # low-noise driver of score from the gold/kill/deck-bonus noise baked into
    # get_final_score(), on the theory that the real dense_score_hp arm
    # degraded here because the battle-net resolver's stochastic HP outcomes
    # made the *score* signal noisy, not because dense per-step reward itself
    # doesn't work. No HP or bootstrap term — the cleanest possible read on
    # "does floor-only reward avoid the degradation."
    "floor_only": RewardConfig(
        name="floor_only", floor_delta_weight=1.0, gamma=0.99),
    # B4: floor progress plus the bootstrap value estimate as the battle-cost
    # term — combines the cleaner floor signal with the low-noise predicted
    # (rather than real) battle cost.
    "floor_bootstrap": RewardConfig(
        name="floor_bootstrap", floor_delta_weight=1.0, bootstrap_value_weight=0.5, gamma=0.99),
}


@dataclasses.dataclass
class GameTrainConfig:
    battle_sims: int = 200          # C++ battle-resolution budget (env difficulty)
    ascension: int = 0
    episodes_per_iteration: int = 16
    max_episode_steps: int = 250
    learning_rate: float = 3e-4
    weight_decay: float = 1e-4
    value_loss_weight: float = 0.5
    entropy_coef: float = 0.01
    grad_clip: float = 1.0
    hidden_size: int = 256
    num_trunk_layers: int = 2
    dropout: float = 0.1
    seed: int = 0
    eval_interval: int = 10
    eval_num_games: int = 20
    eval_ceiling: bool = True       # score the C++ full-game agent once as a ceiling
    # NOTE: a sims sweep (2026-07-18 investigation) found the *full-game* agent's
    # out-of-combat planning — not its combat search — needs a large budget to be
    # a fair ceiling: floor progress was flat ~19-23 from 500-5000 sims, then
    # jumped to floor ~29 / 10% win rate at 10,000. Comparing against a
    # low-sims "ceiling" understates how far there is to go — default to 10k.
    eval_ceiling_sims: int = 10_000
    # Phase-B: path to a trained battle checkpoint (self-play or BC format,
    # either loadable via `load_trained_network`). When set, battles are
    # resolved by `BattleNetResolver` instead of the C++ heuristic, and its
    # pre-battle value prediction is available for `RewardConfig.bootstrap_value_weight`.
    battle_checkpoint: Optional[str] = None

    def to_dict(self) -> Dict:
        return dataclasses.asdict(self)


@dataclasses.dataclass
class RolloutStep:
    obs: np.ndarray
    mask: np.ndarray
    action: int
    reward: float
    # PPO: log-prob of `action` under the behavior policy at collection time
    # (needed for the importance-sampling ratio). AlphaZero: the MCTS
    # visit-count policy vector (needed as the distillation target). Both
    # None under plain REINFORCE, which doesn't use either — see
    # `stsrl.trainer.hierarchical_trainer` for the algorithms that set them.
    log_prob: Optional[float] = None
    mcts_policy: Optional[np.ndarray] = None


@dataclasses.dataclass
class EpisodeSummary:
    ret: float           # summed (undiscounted) per-step reward
    final_score: int
    floor: int
    act: int
    final_hp: int
    victory: bool
    length: int


def build_game_network(config: GameTrainConfig, num_actions: int, device: str) -> BattlePolicyValueNetwork:
    return BattlePolicyValueNetwork(
        num_actions=num_actions,
        encoder=GameEmbeddingModule(),
        hidden_size=config.hidden_size,
        num_trunk_layers=config.num_trunk_layers,
        dropout=config.dropout,
        device=device,
    )


def _select_action(net, obs_vec, mask, device, deterministic: bool):
    # eval() disables dropout: without it, "deterministic" argmax eval isn't
    # actually reproducible run-to-run (a fresh dropout mask can shift which
    # logit is largest), and training-time log-probs are contaminated by mask
    # noise unrelated to the actual policy. train_on_batch (the only caller
    # that needs gradients) sets .train() itself before its own forward pass.
    net.eval()
    state = torch.tensor(obs_vec, dtype=torch.float32, device=device).unsqueeze(0)
    mask_t = torch.tensor(mask, dtype=torch.bool, device=device).unsqueeze(0)
    with torch.no_grad():
        logits, _ = net(state)
        probs = masked_softmax(logits, mask_t)[0]
    if deterministic:
        return int(torch.argmax(probs).item())
    return int(torch.multinomial(probs, 1).item())


def play_episode(net, env: StsSkipbattleEnvironment, reward_cfg: RewardConfig,
                 seed: int, config: GameTrainConfig, device: str,
                 deterministic: bool = False):
    """Roll out one full game (out-of-combat policy, C++-resolved battles),
    computing this arm's per-step reward from game-state deltas."""
    obs, info = env.reset(seed=seed)
    steps: List[RolloutStep] = []
    max_hp = max(1, int(env.gc.max_hp))
    terminated = False
    n = 0
    while not terminated and n < config.max_episode_steps:
        if env.is_battle():
            # A skip-env reset can (rarely) land mid-battle; let the env resolve
            # it by stepping with a no-op-ish first legal action.
            legal = info.get("legal_actions", [])
            action = legal[0] if legal else 0
            obs, _, terminated, truncated, info = env.step(action)
            n += 1
            continue

        mask = np.asarray(obs["legal_actions_mask"], dtype=bool)
        if not mask.any():
            break
        obs_vec = np.asarray(obs["game"], dtype=np.float32)
        action = _select_action(net, obs_vec, mask, device, deterministic)

        score_before = int(env.gc.get_final_score())
        floor_before = int(env.gc.floor_num)
        hp_before = int(env.gc.cur_hp)
        obs, _, terminated, truncated, info = env.step(action)
        score_after = int(env.gc.get_final_score())
        floor_after = int(env.gc.floor_num)
        hp_after = int(env.gc.cur_hp)
        hp_lost = max(0, hp_before - hp_after)
        # Phase B: the battle net's pre-battle value prediction, only non-None
        # on the step that just resolved a battle (see StsSkipbattleEnvironment).
        battle_value_pred = getattr(env, "last_battle_value_pred", None)

        r = (reward_cfg.score_delta_weight * (score_after - score_before) / reward_cfg.score_norm
             + reward_cfg.floor_delta_weight * (floor_after - floor_before) / reward_cfg.floor_norm
             - reward_cfg.hp_cost_weight * hp_lost / max_hp)
        if battle_value_pred is not None:
            r += reward_cfg.bootstrap_value_weight * battle_value_pred
        steps.append(RolloutStep(obs=obs_vec, mask=mask, action=action, reward=float(r)))
        n += 1
        if terminated or truncated:
            break

    victory = env.gc.outcome == sts.GameOutcome.PLAYER_VICTORY
    final_score = int(env.gc.get_final_score())
    if steps:
        steps[-1].reward += reward_cfg.terminal_score_weight * final_score / reward_cfg.score_norm
        if env.gc.outcome != sts.GameOutcome.UNDECIDED:
            steps[-1].reward += reward_cfg.victory_bonus if victory else -reward_cfg.loss_penalty

    summary = EpisodeSummary(
        ret=float(sum(s.reward for s in steps)),
        final_score=final_score, floor=int(env.gc.floor_num), act=int(env.gc.act),
        final_hp=int(env.gc.cur_hp), victory=bool(victory), length=len(steps),
    )
    return steps, summary


def _discounted_returns(rewards: List[float], gamma: float) -> np.ndarray:
    g = 0.0
    out = np.zeros(len(rewards), dtype=np.float32)
    for i in reversed(range(len(rewards))):
        g = rewards[i] + gamma * g
        out[i] = g
    return np.clip(out, -1.0, 1.0)  # value head is tanh-bounded


def train_on_batch(net, optimizer, steps: List[RolloutStep], returns: np.ndarray,
                   config: GameTrainConfig, device: str) -> Dict[str, float]:
    obs = torch.tensor(np.stack([s.obs for s in steps]), dtype=torch.float32, device=device)
    masks = torch.tensor(np.stack([s.mask for s in steps]), dtype=torch.bool, device=device)
    actions = torch.tensor([s.action for s in steps], dtype=torch.long, device=device)
    ret = torch.tensor(returns, dtype=torch.float32, device=device)

    net.train()
    logits, values = net(obs)
    log_probs = masked_log_softmax(logits, masks)
    chosen_log_probs = log_probs.gather(1, actions.unsqueeze(1)).squeeze(1)

    advantages = ret - values.detach()
    advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

    policy_loss = -(advantages * chosen_log_probs).mean()
    value_loss = F.mse_loss(values, ret)
    probs = log_probs.exp()
    entropy = -(probs * log_probs.masked_fill(~masks, 0.0)).sum(dim=-1).mean()

    loss = policy_loss + config.value_loss_weight * value_loss - config.entropy_coef * entropy

    optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(net.parameters(), config.grad_clip)
    optimizer.step()
    return {
        "policy_loss": float(policy_loss.detach().item()),
        "value_loss": float(value_loss.detach().item()),
        "entropy": float(entropy.detach().item()),
        "total_loss": float(loss.detach().item()),
    }


def _random_policy_action(mask):
    legal = np.flatnonzero(np.asarray(mask, dtype=bool))
    return int(np.random.choice(legal)) if len(legal) else 0


def build_skip_battle_env(config: GameTrainConfig, device: str) -> StsSkipbattleEnvironment:
    """Construct the training/eval environment, wiring in a `BattleNetResolver`
    when `config.battle_checkpoint` is set (Phase B) instead of the default
    C++ heuristic resolver (Phase A)."""
    resolver = None
    if config.battle_checkpoint:
        from stsrl.imitation.training import load_trained_network
        battle_net = load_trained_network(config.battle_checkpoint, device=device)
        resolver = BattleNetResolver(battle_net, device=device)
    return StsSkipbattleEnvironment(ascension_level=config.ascension, battle_sims=config.battle_sims,
                                    battle_resolver=resolver)


def evaluate_game_policy(net, seeds: List[int], config: GameTrainConfig,
                         device: str, policy: str = "greedy",
                         env: Optional[StsSkipbattleEnvironment] = None) -> Dict[str, float]:
    """Greedy (or random) rollouts on fixed held-out seeds. Reports interpretable
    run-quality metrics — the compass for comparing arms."""
    if env is None:
        env = build_skip_battle_env(config, device)
    scores, floors, acts, hps, wins, lengths = [], [], [], [], [], []
    dummy_reward = RewardConfig()  # rewards irrelevant for eval; we read state directly
    for s in seeds:
        if policy == "random":
            obs, info = env.reset(seed=s)
            terminated, n = False, 0
            while not terminated and n < config.max_episode_steps:
                if env.is_battle():
                    legal = info.get("legal_actions", [])
                    a = legal[0] if legal else 0
                else:
                    a = _random_policy_action(obs["legal_actions_mask"])
                obs, _, terminated, truncated, info = env.step(a)
                n += 1
                if truncated:
                    break
        else:
            _, summ = play_episode(net, env, dummy_reward, s, config, device, deterministic=True)
        scores.append(int(env.gc.get_final_score()))
        floors.append(int(env.gc.floor_num))
        acts.append(int(env.gc.act))
        hps.append(int(env.gc.cur_hp))
        wins.append(env.gc.outcome == sts.GameOutcome.PLAYER_VICTORY)
        lengths.append(0)
    return {
        "n_games": len(seeds),
        "victory_rate": float(np.mean(wins)),
        "mean_final_score": float(np.mean(scores)),
        "mean_floor": float(np.mean(floors)),
        "mean_act": float(np.mean(acts)),
        "mean_final_hp": float(np.mean(hps)),
    }


def evaluate_ceiling(seeds: List[int], config: GameTrainConfig) -> Dict[str, float]:
    """C++ full-game heuristic agent (`sts.Agent`) as a run-quality ceiling on
    the same held-out seeds — this plays out-of-combat too, so it is the honest
    'good full-game play' reference the learned policy is chasing."""
    scores, floors, acts, wins = [], [], [], []
    for s in seeds:
        try:
            gc = sts.GameContext(PLAYER_CLASS, s, config.ascension)
            agent = sts.Agent()
            agent.simulation_count_base = config.eval_ceiling_sims
            agent.playout(gc)
            scores.append(int(gc.get_final_score()))
            floors.append(int(gc.floor_num))
            acts.append(int(gc.act))
            wins.append(gc.outcome == sts.GameOutcome.PLAYER_VICTORY)
        except Exception as e:  # noqa: BLE001
            logger.warning(f"ceiling playout failed for seed {s}: {e}")
    if not scores:
        return {}
    return {
        "n_games": len(scores),
        "victory_rate": float(np.mean(wins)),
        "mean_final_score": float(np.mean(scores)),
        "mean_floor": float(np.mean(floors)),
        "mean_act": float(np.mean(acts)),
    }


def run_game_env_training(reward_cfg: RewardConfig, config: GameTrainConfig,
                          experiment_path: Path, num_iterations: int,
                          device: str = "cuda" if torch.cuda.is_available() else "cpu",
                          run_name: Optional[str] = None) -> Dict:
    run_name = run_name or reward_cfg.name
    experiment_path = Path(experiment_path)
    experiment_path.mkdir(parents=True, exist_ok=True)
    tb = SummaryWriter(log_dir=str(experiment_path / "tensorboard" / run_name))

    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)
    seed_rng = np.random.default_rng(config.seed)

    # num_actions = battle action space size (the mask width the env emits; the
    # out-of-combat-legal actions occupy the low indices, the rest are masked).
    from stsrl.game_encoding import StsEncodings
    num_actions = StsEncodings.encodingInstance.battle_action_space_size

    net = build_game_network(config, num_actions=num_actions, device=device)
    optimizer = torch.optim.Adam(net.parameters(), lr=config.learning_rate,
                                 weight_decay=config.weight_decay)
    env = build_skip_battle_env(config, device)

    # Fixed held-out eval seeds (disjoint from the training seed stream, which is
    # drawn fresh each iteration below — collisions are astronomically unlikely).
    eval_rng = np.random.default_rng(config.seed + 10_000)
    eval_seeds = [int(eval_rng.integers(0, 2**31 - 1)) for _ in range(config.eval_num_games)]

    ceiling = None
    random_baseline = None
    if config.eval_ceiling:
        ceiling = evaluate_ceiling(eval_seeds, config)
        random_baseline = evaluate_game_policy(net, eval_seeds, config, device, policy="random", env=env)
        if ceiling:
            logger.info(f"[{run_name}] CEILING (C++ full-game agent): "
                        f"win={ceiling['victory_rate']:.3f} score={ceiling['mean_final_score']:.1f} "
                        f"floor={ceiling['mean_floor']:.1f}")
        logger.info(f"[{run_name}] RANDOM out-of-combat baseline: "
                    f"win={random_baseline['victory_rate']:.3f} score={random_baseline['mean_final_score']:.1f} "
                    f"floor={random_baseline['mean_floor']:.1f}")

    history = []
    best_eval_score = -1.0
    for it in range(num_iterations):
        batch_steps: List[RolloutStep] = []
        batch_returns: List[float] = []
        ep_summaries: List[EpisodeSummary] = []
        for _ in range(config.episodes_per_iteration):
            sim_seed = int(seed_rng.integers(0, 2**31 - 1))
            steps, summ = play_episode(net, env, reward_cfg, sim_seed, config, device)
            if not steps:
                continue
            returns = _discounted_returns([s.reward for s in steps], reward_cfg.gamma)
            batch_steps.extend(steps)
            batch_returns.extend(returns.tolist())
            ep_summaries.append(summ)

        metrics = {}
        if batch_steps:
            metrics = train_on_batch(net, optimizer, batch_steps,
                                     np.array(batch_returns, dtype=np.float32), config, device)

        if ep_summaries:
            mean_ret = float(np.mean([e.ret for e in ep_summaries]))
            mean_score = float(np.mean([e.final_score for e in ep_summaries]))
            mean_floor = float(np.mean([e.floor for e in ep_summaries]))
            win_rate = float(np.mean([e.victory for e in ep_summaries]))
            mean_len = float(np.mean([e.length for e in ep_summaries]))
            tb.add_scalar("train/mean_return", mean_ret, it)
            tb.add_scalar("train/mean_final_score", mean_score, it)
            tb.add_scalar("train/mean_floor", mean_floor, it)
            tb.add_scalar("train/win_rate", win_rate, it)
            tb.add_scalar("train/mean_episode_len", mean_len, it)
            for k, v in metrics.items():
                tb.add_scalar(f"train/{k}", v, it)
            logger.info(
                f"[{run_name}] it {it}: ret={mean_ret:+.3f} score={mean_score:.1f} "
                f"floor={mean_floor:.1f} win={win_rate:.2f} len={mean_len:.1f} "
                f"ploss={metrics.get('policy_loss', float('nan')):.3f} "
                f"vloss={metrics.get('value_loss', float('nan')):.3f}")

        is_last = it == num_iterations - 1
        if config.eval_interval > 0 and (it % config.eval_interval == 0 or is_last):
            ev = evaluate_game_policy(net, eval_seeds, config, device, policy="greedy", env=env)
            tb.add_scalar("eval/victory_rate", ev["victory_rate"], it)
            tb.add_scalar("eval/mean_final_score", ev["mean_final_score"], it)
            tb.add_scalar("eval/mean_floor", ev["mean_floor"], it)
            tb.add_scalar("eval/mean_final_hp", ev["mean_final_hp"], it)
            logger.info(f"[{run_name}] eval @ it {it}: win={ev['victory_rate']:.3f} "
                        f"score={ev['mean_final_score']:.1f} floor={ev['mean_floor']:.1f} "
                        f"hp={ev['mean_final_hp']:.1f}")
            history.append({"iteration": it, **ev})
            if ev["mean_final_score"] > best_eval_score:
                best_eval_score = ev["mean_final_score"]
                torch.save({
                    "iteration": it, "model_state_dict": net.state_dict(),
                    "net_config": config.to_dict(), "reward_config": reward_cfg.to_dict(),
                    "num_actions": num_actions, "eval": ev,
                }, experiment_path / f"checkpoint_best_{run_name}.pt")

    final_eval = evaluate_game_policy(net, eval_seeds, config, device, policy="greedy", env=env)
    summary = {
        "run_name": run_name,
        "reward_config": reward_cfg.to_dict(),
        "train_config": config.to_dict(),
        "final_eval": final_eval,
        "best_eval_mean_score": best_eval_score,
        "ceiling": ceiling,
        "random_baseline": random_baseline,
        "eval_history": history,
    }
    with open(experiment_path / f"summary_{run_name}.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)
    tb.close()
    return summary
