"""AlphaZero-style self-play training loop for STS battles.

This is the Phase-2 loop the imitation-learning plan's BC work was warming up
for. It differs from BC in the one way that matters: **the network is trained
against its own MCTS-improved play, not a fixed teacher's demonstrations.**
Concretely, each iteration:

1. **Self-play.** The current network + `AlphaZeroMCTS` play battles against
   themselves (fresh random seeds via `StsBattleEnvironment`, not the finite
   pool of recorded/generated BC seeds). At each move, MCTS's root visit-count
   distribution (`policy` from `mcts.search`) is recorded as the **policy
   target** — this is the "improved policy" that made AlphaZero work: search
   is a policy-improvement operator, and the network is trained to imitate its
   own improved self, not a teacher's raw output.
2. **Value target.** Per-state discounted return-to-go from the game's real
   outcome (`discounted_return_to_go_values_by_turn`, reused from BC data
   generation for consistency), discounted by real in-battle turn distance
   rather than by action-step index — playing more cards within one turn must
   not cost extra discount decay — rather than a single broadcast terminal
   `z`; this project already established that per-trajectory constant targets
   starve the value head of independent labels, and separately that
   step-index discounting penalizes spending energy within a turn (see
   `trajectories.discounted_return_to_go_values_by_turn`'s docstring).
3. **Training.** Soft cross-entropy against the MCTS policy distribution
   (`masked_log_softmax`) plus value MSE, on a replay buffer of recent
   self-play data — the standard AlphaZero loss.

**Explicitly out of scope (by design, not oversight):** no arena/gating step
(AlphaGo Zero's "does the challenger beat the incumbent" tournament) — this is
the simpler, continuous self-play variant from the original AlphaZero paper.
Revisit if training proves unstable without it.
"""
import dataclasses
import json
import logging
import os
import random
from collections import deque
from pathlib import Path
from typing import Deque, Dict, List, Optional

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter

import stsrl.slaythespire as sts
from stsrl.game_encoding import StsEncodings
from stsrl.environments.battle_env import (
    StsBattleEnvironment, StsBattleFromSavesEnvironment, load_prerecorded_battle)
from stsrl.imitation.evaluation import (
    evaluate_policy, evaluate_policy_stratified, make_mcts_policy, make_network_policy,
    make_scrum_policy)
from stsrl.imitation.trajectories import discounted_return_to_go_values_by_turn
from stsrl.imitation.training import load_checkpoint, load_trained_network
from stsrl.mcts.alpha_zero_mcts import AlphaZeroMCTS, MCTSConfig
from stsrl.models.battle_policy_value_network import BattlePolicyValueNetwork, masked_log_softmax

logger = logging.getLogger(__name__)


@dataclasses.dataclass
class SelfPlayStep:
    state: np.ndarray
    mask: np.ndarray
    mcts_policy: np.ndarray  # visit-count distribution over the full action space
    value_target: float
    seed: int


@dataclasses.dataclass
class SelfPlayConfig:
    # MCTS
    num_simulations: int = 200
    c_puct: float = 1.25
    k_pw: float = 1.0
    alpha_pw: float = 0.5
    # Temperature schedule: `temperature` for the first `temperature_decay_moves`
    # moves of a game (exploration, matches AlphaZero's early-game sampling),
    # then `temperature_final` (near-greedy) for the rest. run1 (300 iterations)
    # used a flat temperature=1.0 for the whole game; policy_loss improved much
    # more slowly than value_loss over that run, and applying full-strength
    # sampling noise deep into every game (long past the point where it helps
    # exploration) is a plausible contributor — later-game states are where the
    # policy target quality matters most for learning to close out battles well.
    temperature: float = 1.0
    temperature_decay_moves: int = 15
    temperature_final: float = 0.1
    max_steps: int = 500
    value_discount_gamma: float = 0.98
    # Dense HP-preservation shaping weight (see play_self_play_game). 0.0 = off
    # (terminal-HP value only, the original behavior). >0 subtracts a penalty
    # proportional to post-state damage taken, on winning trajectories, to
    # teach HP-efficient play and close the structural HP gap vs the C++ base.
    hp_penalty_weight: float = 0.0
    # Teacher-distillation mode: collect data by having the C++ base searcher
    # (sts.BattleAgent) pick actions (one-hot policy targets) instead of the
    # net's own MCTS — distills cpp's HP-efficient play into the net. See
    # play_self_play_game. `teacher_sims` is cpp's per-move search budget.
    use_teacher_policy: bool = False
    teacher_sims: int = 200
    # Leaf-rollout-resolved MCTS for self-play COLLECTION (not just eval): see
    # MCTSConfig.hp_leaf_weight/leaf_rollout_sims in alpha_zero_mcts.py. A
    # static leaf heuristic made things worse (cpp's own non-terminal state
    # scoring has no player-HP term); resolving leaves toward a real terminal
    # via a short cpp rollout before scoring them is what actually closed the
    # HP gap and beat cpp on boss win-rate+HP at deploy time. This wires the
    # SAME rollout-augmented search into collection, so self-play targets (and
    # eventually the net's own value head) can internalize that signal instead
    # of needing the expensive rollout at every future inference.
    hp_leaf_weight: float = 0.0
    leaf_rollout_sims: int = 0
    # Forced playouts + policy-target pruning at the search root (Wu 2019
    # §3.3; see MCTSConfig.forced_playout_c). 0.0 = off. Wiring this into
    # COLLECTION (not just eval) means the policy targets fed to training are
    # themselves corrected for PUCT's visit-vs-Q mismatch, instead of relying
    # on inference-time search alone to rediscover a systematically
    # underrated-but-good action (e.g. an order-sensitive setup card) every
    # single game.
    forced_playout_c: float = 0.0
    # search_batched batches leaf network evaluations across simulations
    # (virtual loss) for a real speed win at self-play scale (see
    # alpha_zero_mcts.py's docstring); verified to preserve search quality
    # (identical win-rate vs the unbatched search() in an n=20 A/B).
    use_batched_search: bool = True
    mcts_batch_size: int = 32

    # Self-play / training loop
    games_per_iteration: int = 20
    train_steps_per_iteration: int = 50
    batch_size: int = 128
    replay_buffer_size: int = 50_000
    # The replay buffer snapshot (up to replay_buffer_size steps) can run into
    # gigabytes and is written to its own file (see save_replay_buffer);
    # saving it every single iteration means a multi-GB disk write every few
    # minutes, which is slow and raises the odds of catching an interrupt
    # (crash, forced OS restart) mid-write. Save it every N iterations instead
    # — losing at most N iterations of buffer freshness on a crash is a much
    # better trade than that write cost every iteration.
    buffer_save_interval: int = 50
    learning_rate: float = 1e-4
    weight_decay: float = 1e-4
    policy_loss_weight: float = 1.0
    value_loss_weight: float = 1.0
    seed: int = 0

    # Periodic held-out evaluation (win-rate / HP-preserved against the scrum
    # teacher ceiling — the project's actual compass, not the noisy self-play
    # stats above which are averaged over only games_per_iteration games of
    # the network playing *itself*). Without this, judging "are we actually
    # improving" requires manually re-running a one-off script against
    # whatever the current checkpoint happens to be — which nobody remembers
    # to do, and which has nothing to compare against once the single
    # checkpoint_last file has moved on. This closes that loop: eval runs
    # in-line, gets logged next to the training curves, and a non-overwritten
    # snapshot is kept at every eval point so a later "are we better than we
    # were at iteration X" comparison is always possible. 0 disables it.
    eval_interval: int = 100
    eval_num_battles: int = 30
    eval_mcts_sims: int = 200
    eval_teacher_sims: int = 500

    def to_dict(self) -> Dict:
        return dataclasses.asdict(self)


def play_self_play_game(mcts: AlphaZeroMCTS, sim_seed: int, config: SelfPlayConfig,
                        start_battles: Optional[List[str]] = None) -> List[SelfPlayStep]:
    """Play one battle with the current network+MCTS against itself.

    Returns per-state `(state, mask, mcts_policy, value_target, seed)` steps,
    the AlphaZero training triples for this game.

    `start_battles`: if given, the battle *start state* is drawn from this pool
    of recorded battle JSON strings (via `StsBattleFromSavesEnvironment`) rather
    than from `StsBattleEnvironment`'s uniform-random walk. This is how we steer
    the training distribution toward mid/late-game and boss/elite encounters —
    the tiers the network is measurably weakest on (see stratified eval). Each
    game re-randomizes the battle's RNG counters by `sim_seed` so repeated draws
    of the same recorded start still explore different draws/outcomes (the
    `StsBattleEnvironment` path already does this via its seeded reset).
    """
    if start_battles:
        env = StsBattleFromSavesEnvironment(battles=start_battles)
        obs, info = env.reset(seed=sim_seed)
        if env.bc is not None and env.bc.outcome == sts.BattleOutcome.UNDECIDED:
            env.bc.randomize_rng_counters(sim_seed)
            obs = env._get_obs()
    else:
        env = StsBattleEnvironment()
        obs, info = env.reset(seed=sim_seed)
    if env.bc is None or env.bc.outcome != sts.BattleOutcome.UNDECIDED:
        return []

    start_hp = env.starting_hp
    pending_obs: List[np.ndarray] = []
    pending_masks: List[np.ndarray] = []
    pending_policies: List[np.ndarray] = []
    pending_turns: List[int] = []
    pending_hp: List[float] = []
    steps = 0

    action_space_size = StsEncodings.encodingInstance.battle_action_space_size
    while env.bc.outcome == sts.BattleOutcome.UNDECIDED and steps < config.max_steps:
        if config.use_teacher_policy:
            # Distillation mode: the C++ base searcher (the HP-efficient
            # exemplar) picks the action, and its choice becomes a one-hot
            # policy target. The net reaches win-parity with cpp via self-play
            # but trails it ~0.12 on HP *everywhere* (even 100%-win normals) —
            # because self-play imitates its own sub-optimal blocking. Learning
            # cpp's actual actions transfers its HP-efficient play; net+MCTS at
            # deploy can then match cpp's HP and exceed on win via search.
            searcher = sts.BattleAgent(env.bc)
            searcher.search(config.teacher_sims)
            action = searcher.best_action_sequence[0]
            policy = np.zeros(action_space_size, dtype=np.float32)
            policy[StsEncodings.encode_battle_action(action)] = 1.0
        else:
            if config.use_batched_search:
                policy, root = mcts.search_batched(env.bc, config.num_simulations, game_context=env.gc,
                                                   batch_size=config.mcts_batch_size)
            else:
                policy, root = mcts.search(env.bc, config.num_simulations, game_context=env.gc)
            move_temperature = config.temperature if steps < config.temperature_decay_moves else config.temperature_final
            action = root.get_action_with_temperature(move_temperature)
            if action is None:
                legal_actions = env.bc.get_available_actions()
                if not legal_actions:
                    break
                action = legal_actions[0]

        pending_obs.append(obs["observations"].copy())
        pending_masks.append(obs["action_mask"].copy())
        pending_policies.append(policy.copy())
        pending_turns.append(env.bc.turn)
        pending_hp.append(float(env.bc.player.hp))

        obs, reward, terminated, truncated, info = env.step(action)
        steps += 1
        if terminated or truncated:
            break

    final_hp = env.bc.player.hp if env.bc is not None else None
    final_potions = len(env.bc.potions) if env.bc is not None else None
    final_gold = env.bc.player.gold if env.bc is not None else None
    value_targets = discounted_return_to_go_values_by_turn(
        start_hp, final_hp, pending_turns, gamma=config.value_discount_gamma,
        potion_count=final_potions, gold=final_gold)

    # Dense HP-preservation shaping (opt-in): the terminal value only credits
    # final HP, giving no signal about *where* avoidable damage was taken. The
    # rigorous multi-seed scorecard showed the net reaches win-rate PARITY with
    # the C++ base but trails it by ~0.12 on HP — it wins as often but bleeds
    # more, because it can't tell which lines were HP-efficient. This penalizes
    # each pre-terminal (winning) state by the damage taken between it and the
    # battle's end (normalized by start HP), pushing search toward lines that
    # win *and* take less damage. Only applied on wins (a loss stays at its -1
    # floor); clamped to the value head's [-1, 1] range.
    if config.hp_penalty_weight > 0 and final_hp is not None and final_hp > 0 and start_hp > 0:
        value_targets = [
            max(-1.0, v - config.hp_penalty_weight * max(0.0, (hp_i - final_hp) / start_hp))
            for v, hp_i in zip(value_targets, pending_hp)
        ]

    return [
        SelfPlayStep(state=s, mask=m, mcts_policy=p, value_target=v, seed=sim_seed)
        for s, m, p, v in zip(pending_obs, pending_masks, pending_policies, value_targets)
    ]


class SelfPlayReplayBuffer:
    def __init__(self, maxlen: int):
        self._buffer: Deque[SelfPlayStep] = deque(maxlen=maxlen)

    def extend(self, steps: List[SelfPlayStep]):
        self._buffer.extend(steps)

    def __len__(self):
        return len(self._buffer)

    def sample(self, batch_size: int, rng: random.Random) -> List[SelfPlayStep]:
        n = min(batch_size, len(self._buffer))
        return rng.sample(self._buffer, n)

    def state_dict(self) -> Optional[Dict]:
        """Serialize buffer contents for checkpointing. `None` for an empty
        buffer (e.g. a warm-started run that hasn't collected anything yet)."""
        if not self._buffer:
            return None
        return {
            "states": np.stack([s.state for s in self._buffer]),
            "masks": np.stack([s.mask for s in self._buffer]),
            "mcts_policies": np.stack([s.mcts_policy for s in self._buffer]),
            "value_targets": np.array([s.value_target for s in self._buffer], dtype=np.float32),
            "seeds": np.array([s.seed for s in self._buffer], dtype=np.int64),
        }

    def load_state_dict(self, data: Optional[Dict]):
        self._buffer.clear()
        if not data:
            return
        for i in range(len(data["states"])):
            self._buffer.append(SelfPlayStep(
                state=data["states"][i], mask=data["masks"][i],
                mcts_policy=data["mcts_policies"][i],
                value_target=float(data["value_targets"][i]),
                seed=int(data["seeds"][i]),
            ))


def train_step(net: BattlePolicyValueNetwork, optimizer: torch.optim.Optimizer,
               batch: List[SelfPlayStep], config: SelfPlayConfig, device: str) -> Dict[str, float]:
    """One gradient step: masked soft-policy cross-entropy against the MCTS
    visit distribution + value MSE. Unlike BC (hard action-index labels), the
    policy target here is a full distribution, so this is soft cross-entropy
    (`-sum(target * log_pred)`), not `F.cross_entropy`."""
    states = torch.tensor(np.stack([s.state for s in batch]), dtype=torch.float32, device=device)
    masks = torch.tensor(np.stack([s.mask for s in batch]), dtype=torch.bool, device=device)
    policy_targets = torch.tensor(np.stack([s.mcts_policy for s in batch]), dtype=torch.float32, device=device)
    value_targets = torch.tensor(np.array([s.value_target for s in batch]), dtype=torch.float32, device=device)

    net.train()
    logits, values = net(states)
    log_probs = masked_log_softmax(logits, masks)

    # Rows where the MCTS policy target has no mass under the current legal
    # mask (shouldn't happen in normal play, but a defensive floor keeps a
    # stray bad sample from producing inf/nan loss) are skipped.
    target_mass = policy_targets.sum(dim=-1)
    valid = target_mass > 1e-6
    if valid.any():
        normalized_targets = policy_targets[valid] / target_mass[valid].unsqueeze(-1)
        policy_loss = -(normalized_targets * log_probs[valid]).sum(dim=-1).mean()
    else:
        policy_loss = torch.tensor(0.0, device=device)

    value_loss = F.mse_loss(values, value_targets)
    total_loss = config.policy_loss_weight * policy_loss + config.value_loss_weight * value_loss

    optimizer.zero_grad()
    total_loss.backward()
    optimizer.step()

    return {
        "policy_loss": float(policy_loss.detach().item()),
        "value_loss": float(value_loss.detach().item()),
        "total_loss": float(total_loss.detach().item()),
    }


def _atomic_torch_save(obj, path: Path):
    """Write via a temp file + rename so a save that's interrupted mid-write
    (crash, forced restart) can never leave a truncated/corrupt file at
    `path` — `os.replace` is atomic on both POSIX and Windows NTFS."""
    tmp_path = Path(str(path) + ".tmp")
    torch.save(obj, tmp_path)
    os.replace(tmp_path, path)


def save_checkpoint(path: Path, net: BattlePolicyValueNetwork, optimizer: torch.optim.Optimizer,
                    iteration: int, config: SelfPlayConfig, net_config: Dict, num_actions: int):
    """Model-only checkpoint (weights, optimizer, metadata) — deliberately
    excludes the replay buffer so this stays small and fast to write every
    iteration. See `save_replay_buffer` for the (large, less frequent) buffer
    snapshot."""
    _atomic_torch_save({
        "iteration": iteration,
        "model_state_dict": net.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "self_play_config": config.to_dict(),
        "net_config": net_config,
        "num_actions": num_actions,
    }, path)


def save_replay_buffer(path: Path, replay_buffer_state: Optional[Dict]):
    """Separate from `save_checkpoint`: a full replay buffer (up to
    `replay_buffer_size` steps, each a state/mask/policy vector) can run into
    the gigabytes, so it's written to its own file, on its own (much less
    frequent) cadence — see `buffer_save_interval` in the training loop."""
    if replay_buffer_state is None:
        return
    _atomic_torch_save(replay_buffer_state, path)


def run_self_play_training(
    config: SelfPlayConfig,
    experiment_path: Path,
    num_iterations: int,
    warm_start_checkpoint: Optional[Path] = None,
    resume_from: Optional[Path] = None,
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
    run_name: str = "self_play",
    start_battles: Optional[List[str]] = None,
    eval_tagged_battles: Optional[List] = None,
) -> Dict:
    """Run `num_iterations` of self-play -> train, AlphaZero-style.

    Exactly one of `warm_start_checkpoint` (a BC checkpoint, loaded via
    `load_trained_network` — weights only, fresh optimizer) or `resume_from`
    (a self-play checkpoint from this loop, with optimizer state) should
    normally be given.

    `start_battles`: optional pool of recorded battle JSON strings to draw
    self-play *start states* from (see `play_self_play_game`), steering the
    training distribution toward specific encounter tiers (e.g. boss/elite)
    rather than the default random-walk. `eval_tagged_battles`: optional list of
    `(battle_json, tag)` pairs (from `classify_battle`) — when given, the
    periodic evaluation is run **stratified by tier** (greedy + MCTS vs the C++
    teacher, per normal/elite/boss) instead of the flat first-N aggregate, so
    progress against bosses is visible during training.
    """
    experiment_path = Path(experiment_path)
    experiment_path.mkdir(parents=True, exist_ok=True)
    tb_writer = SummaryWriter(log_dir=str(experiment_path / "tensorboard" / run_name))

    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)
    rng = random.Random(config.seed)
    seed_rng = np.random.default_rng(config.seed)

    start_iteration = 0
    if resume_from is not None and Path(resume_from).exists():
        ckpt = load_checkpoint(resume_from, device)
        from stsrl.imitation.training import TrainingConfig, build_network
        net_config = TrainingConfig(**ckpt["net_config"])
        net = build_network(net_config, num_actions=ckpt["num_actions"], device=device)
        net.load_state_dict(ckpt["model_state_dict"])
        optimizer = torch.optim.Adam(net.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        start_iteration = ckpt["iteration"] + 1
        net_config_dict = ckpt["net_config"]
        num_actions = ckpt["num_actions"]
        logger.info(f"Resumed self-play from {resume_from} at iteration {start_iteration}")
    elif warm_start_checkpoint is not None:
        net = load_trained_network(warm_start_checkpoint, device=device)
        bc_ckpt = load_checkpoint(warm_start_checkpoint, device)
        net_config_dict = bc_ckpt.get("config") or bc_ckpt["net_config"]
        num_actions = bc_ckpt["num_actions"]
        optimizer = torch.optim.Adam(net.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
        logger.info(f"Warm-started self-play network from BC checkpoint {warm_start_checkpoint}")
    else:
        raise ValueError("Must provide either warm_start_checkpoint or resume_from")

    mcts_config = MCTSConfig(
        num_simulations=config.num_simulations, c_puct=config.c_puct,
        k_pw=config.k_pw, alpha_pw=config.alpha_pw, temperature=config.temperature,
        seed=config.seed,
        hp_leaf_weight=config.hp_leaf_weight, leaf_rollout_sims=config.leaf_rollout_sims,
        forced_playout_c=config.forced_playout_c,
    )
    buffer_path = experiment_path / f"replay_buffer_{run_name}.pt"
    replay_buffer = SelfPlayReplayBuffer(config.replay_buffer_size)
    if resume_from is not None and Path(resume_from).exists():
        if buffer_path.exists():
            buffer_state = torch.load(buffer_path, map_location="cpu", weights_only=False)
        else:
            # Back-compat: earlier checkpoints (before the buffer moved to
            # its own file) stored it inline under this key.
            buffer_state = ckpt.get("replay_buffer_state")
        replay_buffer.load_state_dict(buffer_state)
        logger.info(f"Restored replay buffer with {len(replay_buffer)} steps")

    last_path = experiment_path / f"checkpoint_last_{run_name}.pt"

    stratified_eval = eval_tagged_battles is not None
    eval_battles = None
    teacher_metrics = None
    teacher_strat = None
    if config.eval_interval > 0:
        # The teacher (C++ base policy) doesn't depend on the network, so it's
        # evaluated once and logged as a flat reference alongside the evolving
        # self-play curves.
        if stratified_eval:
            teacher_strat = evaluate_policy_stratified(
                make_scrum_policy(num_simulations=config.eval_teacher_sims),
                eval_tagged_battles, group_key="tier", label="eval/teacher")
            logger.info(
                f"[{run_name}] teacher ceiling (stratified): " +
                "  ".join(f"{t}={m['win_rate']:.2f}/{m['mean_hp_preserved']:.2f}"
                          for t, m in sorted(teacher_strat.items()) if m))
        else:
            eval_battles = load_prerecorded_battle(num_battles=None)[:config.eval_num_battles]
            teacher_metrics = evaluate_policy(
                make_scrum_policy(num_simulations=config.eval_teacher_sims),
                eval_battles, label="eval/teacher",
            )
            logger.info(
                f"[{run_name}] teacher ceiling (n={config.eval_num_battles}): "
                f"win_rate={teacher_metrics.get('win_rate', float('nan')):.3f} "
                f"hp_preserved={teacher_metrics.get('mean_hp_preserved', float('nan')):.3f}"
            )

    summary = {}
    for iteration in range(start_iteration, num_iterations):
        mcts = AlphaZeroMCTS(net, mcts_config)

        iter_steps: List[SelfPlayStep] = []
        game_outcomes = []
        for _ in range(config.games_per_iteration):
            sim_seed = int(seed_rng.integers(0, 2**31 - 1))
            game_steps = play_self_play_game(mcts, sim_seed, config, start_battles=start_battles)
            if game_steps:
                iter_steps.extend(game_steps)
                game_outcomes.append(game_steps[-1].value_target)
        replay_buffer.extend(iter_steps)

        tb_writer.add_scalar("self_play/games_played", len(game_outcomes), iteration)
        tb_writer.add_scalar("self_play/steps_collected", len(iter_steps), iteration)
        tb_writer.add_scalar("self_play/replay_buffer_size", len(replay_buffer), iteration)
        if game_outcomes:
            win_rate = float(np.mean([v > -1.0 + 1e-6 for v in game_outcomes]))
            tb_writer.add_scalar("self_play/win_rate", win_rate, iteration)
            tb_writer.add_scalar("self_play/mean_terminal_value", float(np.mean(game_outcomes)), iteration)

        train_metrics_accum = {"policy_loss": [], "value_loss": [], "total_loss": []}
        if len(replay_buffer) >= config.batch_size:
            for _ in range(config.train_steps_per_iteration):
                batch = replay_buffer.sample(config.batch_size, rng)
                metrics = train_step(net, optimizer, batch, config, device)
                for k, v in metrics.items():
                    train_metrics_accum[k].append(v)

            for k, values in train_metrics_accum.items():
                if values:
                    tb_writer.add_scalar(f"train/{k}", float(np.mean(values)), iteration)

        # An empty train_metrics_accum here means training was skipped this
        # iteration (replay_buffer smaller than batch_size), not a NaN loss —
        # spell that out rather than printing "nan", which reads as a crash.
        policy_loss_str = (f"{np.mean(train_metrics_accum['policy_loss']):.4f}"
                           if train_metrics_accum['policy_loss'] else "skipped (buffer<batch_size)")
        value_loss_str = (f"{np.mean(train_metrics_accum['value_loss']):.4f}"
                          if train_metrics_accum['value_loss'] else "skipped (buffer<batch_size)")
        logger.info(
            f"[{run_name}] iteration {iteration}: games={len(game_outcomes)} "
            f"steps={len(iter_steps)} buffer={len(replay_buffer)} "
            f"policy_loss={policy_loss_str} value_loss={value_loss_str}"
        )

        save_checkpoint(last_path, net, optimizer, iteration, config, net_config_dict, num_actions)
        is_last_iteration = iteration == num_iterations - 1
        if (iteration - start_iteration) % config.buffer_save_interval == 0 or is_last_iteration:
            save_replay_buffer(buffer_path, replay_buffer.state_dict())

        if config.eval_interval > 0 and (iteration % config.eval_interval == 0 or is_last_iteration):
            if stratified_eval:
                greedy_strat = evaluate_policy_stratified(
                    make_network_policy(net, deterministic=True), eval_tagged_battles,
                    group_key="tier", label=f"eval/greedy@{iteration}")
                mcts_strat = evaluate_policy_stratified(
                    make_mcts_policy(net, MCTSConfig(num_simulations=config.eval_mcts_sims)),
                    eval_tagged_battles, group_key="tier", label=f"eval/mcts@{iteration}")

                # Log per-tier scalars so boss/elite progress is a curve, not a
                # number lost inside the aggregate. Teacher lines are flat refs.
                for policy_name, strat in [("greedy", greedy_strat), ("mcts", mcts_strat),
                                           ("teacher", teacher_strat)]:
                    if not strat:
                        continue
                    for tier, m in strat.items():
                        if m:
                            tb_writer.add_scalar(f"eval_{tier}/{policy_name}_win_rate", m["win_rate"], iteration)
                            tb_writer.add_scalar(f"eval_{tier}/{policy_name}_hp_preserved", m["mean_hp_preserved"], iteration)
                logger.info(
                    f"[{run_name}] stratified eval @ iter {iteration} (win/hp): " +
                    " | ".join(
                        f"{tier}: g={greedy_strat.get(tier, {}).get('win_rate', float('nan')):.2f}/"
                        f"{greedy_strat.get(tier, {}).get('mean_hp_preserved', float('nan')):.2f} "
                        f"m={mcts_strat.get(tier, {}).get('win_rate', float('nan')):.2f}/"
                        f"{mcts_strat.get(tier, {}).get('mean_hp_preserved', float('nan')):.2f} "
                        f"t={teacher_strat.get(tier, {}).get('win_rate', float('nan')):.2f}/"
                        f"{teacher_strat.get(tier, {}).get('mean_hp_preserved', float('nan')):.2f}"
                        for tier in ("normal", "elite", "boss", "all")))
                eval_payload = {"iteration": iteration, "stratified": True,
                                "greedy": greedy_strat, "mcts": mcts_strat, "teacher": teacher_strat}
            else:
                greedy_metrics = evaluate_policy(
                    make_network_policy(net, deterministic=True), eval_battles, label=f"eval/greedy@{iteration}")
                mcts_metrics = evaluate_policy(
                    make_mcts_policy(net, MCTSConfig(num_simulations=config.eval_mcts_sims)),
                    eval_battles, label=f"eval/mcts@{iteration}")

                for name, m in [("greedy", greedy_metrics), ("mcts", mcts_metrics), ("teacher", teacher_metrics)]:
                    if m:
                        tb_writer.add_scalar(f"eval/{name}_win_rate", m["win_rate"], iteration)
                        tb_writer.add_scalar(f"eval/{name}_hp_preserved", m["mean_hp_preserved"], iteration)
                logger.info(
                    f"[{run_name}] eval @ iteration {iteration} (n={config.eval_num_battles}): "
                    f"greedy win_rate={greedy_metrics.get('win_rate', float('nan')):.3f} "
                    f"hp={greedy_metrics.get('mean_hp_preserved', float('nan')):.3f} | "
                    f"mcts win_rate={mcts_metrics.get('win_rate', float('nan')):.3f} "
                    f"hp={mcts_metrics.get('mean_hp_preserved', float('nan')):.3f} | "
                    f"teacher win_rate={teacher_metrics.get('win_rate', float('nan')):.3f} "
                    f"hp={teacher_metrics.get('mean_hp_preserved', float('nan')):.3f}"
                )
                eval_payload = {"iteration": iteration, "greedy": greedy_metrics,
                                "mcts": mcts_metrics, "teacher": teacher_metrics}

            # Non-overwritten snapshot so a later "are we better than we were
            # at iteration X" comparison is always possible — checkpoint_last
            # is overwritten every iteration and can't serve that purpose.
            snapshot_path = experiment_path / f"checkpoint_iter{iteration}_{run_name}.pt"
            save_checkpoint(snapshot_path, net, optimizer, iteration, config, net_config_dict, num_actions)
            with open(experiment_path / f"eval_iter{iteration}_{run_name}.json", "w") as f:
                json.dump(eval_payload, f, indent=2, default=str)

        summary = {
            "run_name": run_name,
            "iteration": iteration,
            "self_play_config": config.to_dict(),
            "checkpoint_path": str(last_path),
            "buffer_path": str(buffer_path),
        }
        with open(experiment_path / f"summary_{run_name}.json", "w") as f:
            json.dump(summary, f, indent=2, default=str)

    tb_writer.close()
    return summary
