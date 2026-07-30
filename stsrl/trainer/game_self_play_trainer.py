"""AlphaZero-style self-play training loop for STS out-of-combat (game-level)
decisions — the game-level counterpart to `stsrl.trainer.self_play_trainer`
(battles). Mirrors that module's proven recipe field-for-field wherever the
two levels are structurally identical; see its module docstring for the full
rationale (search-as-policy-improvement-operator, real-outcome value targets,
soft cross-entropy + value MSE training on a replay buffer).

**Why this exists as a separate loop from `hierarchical_trainer.py`'s
end-to-end `HierarchicalStsEnvironment` rollouts**: those rollouts play real
battles step-by-step through both agents, which is 5-15x slower per game and
couples game-net training to whatever state the battle net happens to be in.
This loop instead plays full games with the C++ `BattleAgent` heuristic
resolving every battle instantly (via `GameMCTS.resolve_battle_via_heuristic`,
already proven empirically stronger than the trained battle net), so 100% of
the wall-clock and 100% of the training signal is about game-level decisions.
This isolates the actual open question — can search-guided self-play lift the
game net's out-of-combat play at all — from every other confound. Mirrors how
`self_play_trainer.py` itself isolates battle-level training from the game
level.

**Value targets**: unlike battle self-play's per-turn HP-preservation shaping
(`discounted_return_to_go_values_by_turn` — a battle-specific concern about
not penalizing spending energy within a turn), game-level progress has no
comparable intra-step nuance: floors are sequential, roughly equal-weighted
decision points. So this uses a plain Monte-Carlo return-to-go: every step's
target is the game's real terminal value (`clip(final_score/1000, -1, 1)`,
the game net's own existing training convention — see
`GameMCTS._evaluate_terminal_state`), discounted by `value_discount_gamma` **
(steps remaining until the terminal state)`. This keeps early-game states
appropriately less certain than late-game states without inventing a new
value scale.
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
from stsrl.environments.constants import PLAYER_CLASS
from stsrl.game_encoding import StsEncodings
from stsrl.mcts.game_mcts import GameMCTS, GameMCTSConfig, resolve_battle_via_heuristic
from stsrl.models.battle_policy_value_network import masked_log_softmax
from stsrl.trainer.game_env_trainer import GameTrainConfig, build_game_network
from stsrl.trainer.self_play_trainer import _atomic_torch_save

logger = logging.getLogger(__name__)

# `sts.GameContext`/`GameMCTS` hold pybind11 C++ handles and are not
# picklable, so Ray actors each build their own net + GameMCTS locally
# (constructed once per actor) and only ever exchange plain tensors/numpy
# arrays (state_dict for weights in, GameSelfPlayStep lists for games out).
try:
    import ray
    _RAY_AVAILABLE = True
except ImportError:  # pragma: no cover - ray is a project dependency, but keep this module importable without it
    _RAY_AVAILABLE = False


@dataclasses.dataclass
class GameSelfPlayStep:
    state: np.ndarray
    mask: np.ndarray
    mcts_policy: np.ndarray  # visit-count distribution over the wide (shared) action space
    value_target: float
    seed: int


@dataclasses.dataclass
class GameSelfPlayConfig:
    # GameMCTS
    num_simulations: int = 100
    c_puct: float = 1.5
    k_pw: float = 1.0
    alpha_pw: float = 0.5
    mcts_max_depth: int = 20
    chance_sampling_breadth: int = 4
    battle_resolve_sims: int = 100
    mcts_batch_size: int = 16

    # Temperature schedule: full-strength sampling early (self-play exploration,
    # matches AlphaZero and self_play_trainer.py's own battle-level schedule),
    # then near-greedy for the rest of the game — see self_play_trainer's
    # SelfPlayConfig docstring for why a flat temperature hurt policy_loss
    # convergence there.
    temperature: float = 1.0
    temperature_decay_moves: int = 20
    temperature_final: float = 0.1
    max_steps: int = 400
    value_discount_gamma: float = 0.99
    ascension: int = 0

    # Self-play / training loop
    games_per_iteration: int = 10
    train_steps_per_iteration: int = 50
    batch_size: int = 128
    replay_buffer_size: int = 50_000
    buffer_save_interval: int = 20
    learning_rate: float = 1e-4
    weight_decay: float = 1e-4
    policy_loss_weight: float = 1.0
    value_loss_weight: float = 1.0
    # Guards against the ~1e33 policy_loss blowup: masked_log_softmax fills
    # illegal actions with finfo.min (~-3.4e38), so any tiny target mass landing
    # on an action the stored mask marks illegal makes the cross-entropy term
    # explode. log_prob_floor clamps that contamination at the source;
    # grad_clip_norm bounds the resulting update regardless. Both are cheap and
    # inert for well-formed batches.
    log_prob_floor: float = -100.0
    grad_clip_norm: float = 5.0
    seed: int = 0
    hidden_size: int = 256
    num_trunk_layers: int = 2
    dropout: float = 0.1

    # Periodic held-out evaluation (greedy vs. GameMCTS-guided, on fresh seeds
    # not used for self-play) — the actual compass, since self-play stats
    # (games_per_iteration only) are noisy self-vs-self numbers.
    eval_interval: int = 20
    eval_num_games: int = 20
    eval_mcts_sims: int = 100

    # Self-play generation is embarrassingly parallel (independent games, each
    # single-threaded CPU work) — `num_workers > 1` fans it out across a Ray
    # actor pool instead of running `games_per_iteration` sequentially on one
    # core. `games_per_iteration` is then the TOTAL games generated per
    # iteration, split ~evenly across workers. Training itself stays on the
    # single learner process (it's a small fraction of the wall-clock and
    # gradient steps must be sequential anyway).
    num_workers: int = 1
    # Some reconstructed seed states trigger an UNINTERRUPTIBLE native (C++)
    # infinite loop inside battle resolution — no Python-level turn cap can stop
    # it, and it spins a core forever. So each iteration's parallel self-play is
    # bounded: collect whatever finished within `iteration_timeout_s`, then kill
    # and respawn any actor still running (its in-flight chunk is dropped). 0
    # disables the timeout (original always-wait-for-all behavior).
    iteration_timeout_s: float = 60.0

    # Strong-starting-point seeding. When every game starts at floor 1, most die
    # in Act 1, so the replay buffer is dominated by early-game states and the
    # net is undertrained on the Act 2/3 decisions where the win-rate gap
    # actually is. Seeding a fraction of games from recorded deep-floor states
    # (reconstructed via `GameContext.init_from_json`) rebalances the buffer
    # toward the hard part of the game. `seed_states_path` points at a recorded
    # battle log (e.g. resources/imitation/battle_logs_A0.log); `seed_fraction`
    # is the fraction of games per iteration started from that pool (0 = the
    # original always-floor-1 behavior); `seed_min_floor` filters the pool.
    # These recorded states are mid-battle (the log only recorded combat), so a
    # seeded game starts in a fight at floor N, resolves it, then continues.
    seed_states_path: Optional[str] = None
    seed_fraction: float = 0.0
    seed_min_floor: int = 17

    def to_dict(self) -> Dict:
        return dataclasses.asdict(self)


def load_seed_states(path: str, min_floor: int) -> List[str]:
    """Load a pool of strong mid-run starting states (as `init_from_json` JSON
    strings) from a recorded battle log, filtered to floor >= `min_floor`.

    See `GameSelfPlayConfig.seed_states_path` for why: without seeding, the
    replay buffer is dominated by Act 1 states and the net is undertrained on
    the deep-floor decisions where the win-rate gap is. The round-trip
    (`GameContext.init_from_json` -> play a full game forward) is verified to
    reconstruct floor/HP/deck faithfully and remain playable to a terminal
    outcome.

    A pre-filtered `.json` file (a plain list of `init_from_json` state-JSON
    strings) is also accepted and is the recommended input: a small fraction of
    raw recorded states trigger an uninterruptible native C++ loop in battle
    resolution, so they are removed once offline (scripts/filter_seed_states)
    and the surviving clean pool saved as `.json`, sparing every training run
    the per-hang kill/respawn cost. A `.json` pool is assumed already
    floor-filtered, so `min_floor` does not apply to it."""
    if str(path).endswith(".json"):
        with open(path) as f:
            states = json.load(f)
        logger.info("Loaded %d pre-filtered seed states from %s", len(states), path)
        return states
    from stsrl.imitation.trajectories import group_trajectories, load_records
    trajectories = group_trajectories(load_records(Path(path)))
    states = [t[0].state_json for t in trajectories if (t[0].floor or 0) >= min_floor]
    logger.info("Loaded %d seed states (floor >= %d) from %s", len(states), min_floor, path)
    return states


def play_self_play_game(mcts: GameMCTS, sim_seed: int, config: GameSelfPlayConfig,
                        seed_state_json: Optional[str] = None) -> List[GameSelfPlayStep]:
    """Play one full game with the current network+GameMCTS against itself.
    Battles are resolved instantly via the C++ heuristic (see module
    docstring), so every recorded step is a genuine out-of-combat decision.

    When `seed_state_json` is given, the game starts from that reconstructed
    mid-run state instead of a fresh floor-1 context — see
    `GameSelfPlayConfig.seed_states_path`. Seed states are reconstructed
    *mid-battle*, so that opening battle is resolved here (restored from the
    recorded JSON via init_from_json) BEFORE randomizing RNG counters:
    randomizing first can drive battle resolution into an uninterruptible native
    C++ loop for some offsets (the recorded-RNG path is validated hang-free),
    and resolving first still lets the rest of the game diverge across repeated
    seedings via the post-battle `randomize_rng_counters`.

    Returns per-state `(state, mask, mcts_policy, value_target, seed)` steps,
    the AlphaZero training triples for this game.
    """
    if seed_state_json is not None:
        gc = sts.GameContext()
        gc.init_from_json(seed_state_json)
        # Resolve the reconstructed opening battle with the recorded RNG first
        # (validated hang-free), then randomize so subsequent play diverges.
        if gc.screen_state == sts.ScreenState.BATTLE:
            resolve_battle_via_heuristic(gc, config.battle_resolve_sims,
                                         battle_json=seed_state_json)
        gc.randomize_rng_counters(sim_seed % (2 ** 31))
    else:
        gc = sts.GameContext(PLAYER_CLASS, sim_seed, config.ascension)

    pending_obs: List[np.ndarray] = []
    pending_masks: List[np.ndarray] = []
    pending_policies: List[np.ndarray] = []
    steps = 0

    while gc.outcome == sts.GameOutcome.UNDECIDED and steps < config.max_steps:
        if gc.screen_state == sts.ScreenState.BATTLE:
            # Any battle reached here is genuinely new (the seeded opening battle
            # was already resolved above), so bc.init(gc) is correct.
            resolve_battle_via_heuristic(gc, config.battle_resolve_sims)
            if gc.screen_state == sts.ScreenState.BATTLE:
                # Battle failed to resolve/exit (unresolvable stall) — cannot
                # make progress, so truncate the game here instead of looping.
                break
            continue

        actions = gc.get_available_actions()
        if not actions:
            break

        if len(actions) == 1:
            # No real decision to search or record — running MCTS here would
            # spend an entire simulation budget concentrating on the sole
            # legal child, learning nothing.
            actions[0].execute(gc)
            steps += 1
            continue

        policy, root = mcts.search_batched(gc, config.num_simulations, batch_size=config.mcts_batch_size)
        move_temperature = config.temperature if steps < config.temperature_decay_moves else config.temperature_final
        action = root.get_action_with_temperature(move_temperature)
        if action is None:
            action = actions[0]

        obs = mcts._get_state_vector(gc)
        mask = mcts._get_legal_mask(gc)
        pending_obs.append(obs.copy())
        pending_masks.append(mask.copy())
        pending_policies.append(policy.copy())

        action.execute(gc)
        steps += 1

    if not pending_obs:
        return []

    terminal_value = float(np.clip(gc.get_final_score() / 1000.0, -1.0, 1.0))
    n = len(pending_obs)
    # Monte-Carlo return-to-go: each recorded step's target is the terminal
    # value, discounted by how many *recorded decision steps* separate it
    # from the end of the game (steps==len(pending_obs), not raw
    # env steps, since only genuine decision points are recorded above).
    value_targets = [terminal_value * (config.value_discount_gamma ** (n - 1 - i)) for i in range(n)]

    return [
        GameSelfPlayStep(state=s, mask=m, mcts_policy=p, value_target=v, seed=sim_seed)
        for s, m, p, v in zip(pending_obs, pending_masks, pending_policies, value_targets)
    ]


def _build_ray_worker_cls():
    @ray.remote(num_cpus=1)
    class GameSelfPlayWorker:
        """One self-play actor: owns its own net + GameMCTS (both hold
        non-picklable C++/torch state, so they're built locally, never sent
        over the wire) and plays whole games in a tight loop. Only weights
        (in) and finished `GameSelfPlayStep` lists — plain numpy/float/int —
        cross the Ray boundary, so a single actor is cheap to keep alive for
        the whole run and just gets re-synced each iteration."""

        def __init__(self, net_config_dict: Dict, num_actions: int, mcts_config: GameMCTSConfig,
                    config: GameSelfPlayConfig, seed_states: Optional[List[str]] = None):
            # Each actor is one process sharing the machine's cores with N-1
            # others; without this, torch's default intra-op parallelism has
            # every actor try to claim all cores for its own tiny MLP forward
            # passes, causing thrashing instead of the intended N-way split.
            torch.set_num_threads(1)
            self.net_cfg = GameTrainConfig(**{k: v for k, v in net_config_dict.items()
                                              if k in {f.name for f in GameTrainConfig.__dataclass_fields__.values()}})
            self.net = build_game_network(self.net_cfg, num_actions=num_actions, device="cpu")
            self.net.eval()
            self.mcts_config = mcts_config
            self.config = config
            # Plain list of JSON strings — picklable, so it's fine to ship once
            # at actor construction and reuse for the whole run.
            self.seed_states = seed_states or []

        def set_weights(self, state_dict: Dict):
            self.net.load_state_dict(state_dict)
            self.net.eval()

        def play_games(self, seeds: List[int]):
            mcts = GameMCTS(self.net, self.mcts_config)
            all_steps: List[GameSelfPlayStep] = []
            terminal_values: List[float] = []
            for seed in seeds:
                # Per-game seeding decision, deterministic in `seed` so a run is
                # reproducible: with probability `seed_fraction`, start from a
                # random deep-floor recorded state instead of floor 1.
                seed_state_json = None
                if self.seed_states and self.config.seed_fraction > 0:
                    grng = random.Random(seed)
                    if grng.random() < self.config.seed_fraction:
                        seed_state_json = grng.choice(self.seed_states)
                game_steps = play_self_play_game(mcts, seed, self.config, seed_state_json)
                if game_steps:
                    all_steps.extend(game_steps)
                    terminal_values.append(game_steps[-1].value_target)
            return all_steps, terminal_values, mcts.statistics.battles_resolved

    return GameSelfPlayWorker


class GameSelfPlayReplayBuffer:
    def __init__(self, maxlen: int):
        self._buffer: Deque[GameSelfPlayStep] = deque(maxlen=maxlen)

    def extend(self, steps: List[GameSelfPlayStep]):
        self._buffer.extend(steps)

    def __len__(self):
        return len(self._buffer)

    def sample(self, batch_size: int, rng: random.Random) -> List[GameSelfPlayStep]:
        n = min(batch_size, len(self._buffer))
        return rng.sample(self._buffer, n)

    def state_dict(self) -> Optional[Dict]:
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
            self._buffer.append(GameSelfPlayStep(
                state=data["states"][i], mask=data["masks"][i],
                mcts_policy=data["mcts_policies"][i],
                value_target=float(data["value_targets"][i]),
                seed=int(data["seeds"][i]),
            ))


def train_step(net, optimizer: torch.optim.Optimizer, batch: List[GameSelfPlayStep],
               config: GameSelfPlayConfig, device: str) -> Dict[str, float]:
    states = torch.tensor(np.stack([s.state for s in batch]), dtype=torch.float32, device=device)
    masks = torch.tensor(np.stack([s.mask for s in batch]), dtype=torch.bool, device=device)
    policy_targets = torch.tensor(np.stack([s.mcts_policy for s in batch]), dtype=torch.float32, device=device)
    value_targets = torch.tensor(np.array([s.value_target for s in batch]), dtype=torch.float32, device=device)

    net.train()
    logits, values = net(states)
    log_probs = masked_log_softmax(logits, masks)
    # Clamp the finfo.min fill on illegal entries so a target/mask mismatch
    # can't turn one masked entry into a ~1e33 cross-entropy term. -100 is far
    # below any log-prob a legal action realistically takes, so well-formed
    # terms are untouched.
    log_probs = log_probs.clamp_min(config.log_prob_floor)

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
    if config.grad_clip_norm and config.grad_clip_norm > 0:
        torch.nn.utils.clip_grad_norm_(net.parameters(), config.grad_clip_norm)
    optimizer.step()

    return {
        "policy_loss": float(policy_loss.detach().item()),
        "value_loss": float(value_loss.detach().item()),
        "total_loss": float(total_loss.detach().item()),
    }


def save_checkpoint(path: Path, net, optimizer: torch.optim.Optimizer, iteration: int,
                    config: GameSelfPlayConfig, net_config: Dict, num_actions: int):
    _atomic_torch_save({
        "iteration": iteration,
        "model_state_dict": net.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "self_play_config": config.to_dict(),
        "net_config": net_config,
        "num_actions": num_actions,
    }, path)


def save_replay_buffer(path: Path, replay_buffer_state: Optional[Dict]):
    if replay_buffer_state is None:
        return
    _atomic_torch_save(replay_buffer_state, path)


def evaluate_game_self_play(net, seeds: List[int], config: GameSelfPlayConfig,
                            mcts_config: GameMCTSConfig) -> Dict[str, float]:
    """Light held-out compass: greedy game_net vs GameMCTS-guided, battles
    resolved by the same C++ heuristic used during self-play (kept consistent
    with what the network is actually trained against). Not directly
    comparable to `hierarchical_trainer.evaluate_game_level` (which uses a
    trained battle net) — this measures game-level policy quality in
    isolation, matching this loop's own training distribution."""
    def rollout(use_mcts: bool, seed: int) -> Dict[str, float]:
        gc = sts.GameContext(PLAYER_CLASS, seed, config.ascension)
        mcts = GameMCTS(net, mcts_config) if use_mcts else None
        steps = 0
        while gc.outcome == sts.GameOutcome.UNDECIDED and steps < config.max_steps:
            if gc.screen_state == sts.ScreenState.BATTLE:
                resolve_battle_via_heuristic(gc, config.battle_resolve_sims)
                if gc.screen_state == sts.ScreenState.BATTLE:
                    break  # unresolvable battle — don't spin
                continue
            actions = gc.get_available_actions()
            if not actions:
                break
            if len(actions) == 1 or mcts is None:
                if mcts is not None:
                    action = actions[0]
                else:
                    from stsrl.trainer.game_env_trainer import _select_action
                    obs = (StsEncodings.encode_game(gc) /
                           (np.array(StsEncodings.nniInstance.getObservationMaximums(), dtype=np.float32) + 1e-8))
                    narrow_mask = np.asarray(gc.get_valid_actions_mask(), dtype=bool)
                    pad = StsEncodings.encodingInstance.battle_action_space_size - len(narrow_mask)
                    wide_mask = np.concatenate([narrow_mask, np.zeros(max(pad, 0), dtype=bool)])
                    net_device = net.device if hasattr(net, "device") else "cpu"
                    idx = _select_action(net, obs, wide_mask, net_device, True)
                    action = StsEncodings.decode_game_action(idx)
            else:
                mcts.search_batched(gc, config.eval_mcts_sims, batch_size=config.mcts_batch_size)
                action = mcts.get_best_action() or actions[0]
            action.execute(gc)
            steps += 1
        return {
            "victory": gc.outcome == sts.GameOutcome.PLAYER_VICTORY,
            "final_score": gc.get_final_score(), "floor": gc.floor_num,
        }

    results = {}
    for use_mcts, prefix in [(False, "greedy"), (True, "mcts")]:
        outs = [rollout(use_mcts, s) for s in seeds]
        results[f"{prefix}_victory_rate"] = float(np.mean([o["victory"] for o in outs]))
        results[f"{prefix}_mean_final_score"] = float(np.mean([o["final_score"] for o in outs]))
        results[f"{prefix}_mean_floor"] = float(np.mean([o["floor"] for o in outs]))
    return results


def run_game_self_play_training(
    config: GameSelfPlayConfig,
    experiment_path: Path,
    num_iterations: int,
    warm_start_checkpoint: Optional[Path] = None,
    resume_from: Optional[Path] = None,
    device: str = "cpu",
    run_name: str = "game_self_play",
) -> Dict:
    """Run `num_iterations` of self-play -> train, AlphaZero-style, for the
    game (out-of-combat) net. Mirrors `self_play_trainer.run_self_play_training`
    field-for-field; see that function's docstring for the resume/warm-start
    contract."""
    experiment_path = Path(experiment_path)
    experiment_path.mkdir(parents=True, exist_ok=True)
    tb_writer = SummaryWriter(log_dir=str(experiment_path / "tensorboard" / run_name))

    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)
    rng = random.Random(config.seed)
    seed_rng = np.random.default_rng(config.seed)

    num_actions = StsEncodings.encodingInstance.battle_action_space_size

    start_iteration = 0
    if resume_from is not None and Path(resume_from).exists():
        ckpt = torch.load(resume_from, map_location=device, weights_only=False)
        net_cfg = GameTrainConfig(**{k: v for k, v in ckpt["net_config"].items()
                                     if k in {f.name for f in GameTrainConfig.__dataclass_fields__.values()}})
        net = build_game_network(net_cfg, num_actions=ckpt["num_actions"], device=device)
        net.load_state_dict(ckpt["model_state_dict"])
        optimizer = torch.optim.Adam(net.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        start_iteration = ckpt["iteration"] + 1
        net_config_dict = ckpt["net_config"]
        num_actions = ckpt["num_actions"]
        logger.info(f"Resumed game self-play from {resume_from} at iteration {start_iteration}")
    elif warm_start_checkpoint is not None:
        ckpt = torch.load(warm_start_checkpoint, map_location=device, weights_only=False)
        net_cfg = GameTrainConfig(**{k: v for k, v in ckpt["net_config"].items()
                                     if k in {f.name for f in GameTrainConfig.__dataclass_fields__.values()}})
        net = build_game_network(net_cfg, num_actions=ckpt["num_actions"], device=device)
        net.load_state_dict(ckpt["model_state_dict"])
        net_config_dict = ckpt["net_config"]
        num_actions = ckpt["num_actions"]
        optimizer = torch.optim.Adam(net.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
        logger.info(f"Warm-started game self-play network from {warm_start_checkpoint}")
    else:
        net_cfg = GameTrainConfig(hidden_size=config.hidden_size, num_trunk_layers=config.num_trunk_layers,
                                  dropout=config.dropout)
        net = build_game_network(net_cfg, num_actions=num_actions, device=device)
        net_config_dict = net_cfg.to_dict()
        optimizer = torch.optim.Adam(net.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
        logger.info("Starting game self-play from a freshly initialized network")

    mcts_config = GameMCTSConfig(
        num_simulations=config.num_simulations, c_puct=config.c_puct,
        k_pw=config.k_pw, alpha_pw=config.alpha_pw, max_depth=config.mcts_max_depth,
        chance_sampling_breadth=config.chance_sampling_breadth,
        battle_resolve_sims=config.battle_resolve_sims, seed=config.seed,
    )

    buffer_path = experiment_path / f"replay_buffer_{run_name}.pt"
    replay_buffer = GameSelfPlayReplayBuffer(config.replay_buffer_size)
    if resume_from is not None and Path(resume_from).exists() and buffer_path.exists():
        buffer_state = torch.load(buffer_path, map_location="cpu", weights_only=False)
        replay_buffer.load_state_dict(buffer_state)
        logger.info(f"Restored replay buffer with {len(replay_buffer)} steps")

    last_path = experiment_path / f"checkpoint_last_{run_name}.pt"
    eval_seed_rng = np.random.default_rng(config.seed + 999_999)
    eval_seeds = [int(s) for s in eval_seed_rng.integers(0, 2**31 - 1, size=config.eval_num_games)]

    seed_states: List[str] = []
    if config.seed_states_path and config.seed_fraction > 0:
        seed_states = load_seed_states(config.seed_states_path, config.seed_min_floor)
        if not seed_states:
            logger.warning("seed_fraction=%.2f but no seed states matched floor >= %d in %s; "
                           "falling back to floor-1 starts", config.seed_fraction,
                           config.seed_min_floor, config.seed_states_path)

    actors = None
    if config.num_workers > 1:
        if not _RAY_AVAILABLE:
            raise RuntimeError("GameSelfPlayConfig.num_workers > 1 requires ray to be installed")
        if not ray.is_initialized():
            ray.init(num_cpus=config.num_workers, include_dashboard=False, ignore_reinit_error=True)
        worker_cls = _build_ray_worker_cls()
        actors = [worker_cls.remote(net_config_dict, num_actions, mcts_config, config, seed_states)
                 for _ in range(config.num_workers)]
        logger.info(f"[{run_name}] started {config.num_workers} Ray self-play actors")

    summary = {}
    for iteration in range(start_iteration, num_iterations):
        iter_steps: List[GameSelfPlayStep] = []
        game_final_values = []
        battles_resolved_total = 0

        if actors is not None:
            cpu_state_dict = {k: v.cpu() for k, v in net.state_dict().items()}
            ray.get([a.set_weights.remote(cpu_state_dict) for a in actors])

            all_seeds = [int(seed_rng.integers(0, 2**31 - 1)) for _ in range(config.games_per_iteration)]
            chunks: List[List[int]] = [[] for _ in actors]
            for i, s in enumerate(all_seeds):
                chunks[i % len(actors)].append(s)
            fut_to_actor = {a.play_games.remote(chunk): a
                            for a, chunk in zip(actors, chunks) if chunk}
            futures = list(fut_to_actor.keys())
            timeout = config.iteration_timeout_s if config.iteration_timeout_s > 0 else None
            ready, not_ready = ray.wait(futures, num_returns=len(futures), timeout=timeout)
            for fut in ready:
                game_steps, terminal_values, battles_resolved = ray.get(fut)
                iter_steps.extend(game_steps)
                game_final_values.extend(terminal_values)
                battles_resolved_total += battles_resolved
            if not_ready:
                # These actors are stuck in an uninterruptible native loop on some
                # seed state (see iteration_timeout_s). Kill the processes (only
                # way to stop a native spin) and respawn fresh ones so the pool
                # stays at full width; the dropped chunks are simply skipped.
                hung = [fut_to_actor[f] for f in not_ready]
                logger.warning("[%s] iter %d: %d/%d self-play chunks exceeded %.0fs — "
                               "killing & respawning hung actors",
                               run_name, iteration, len(not_ready), len(futures),
                               config.iteration_timeout_s)
                for a in hung:
                    ray.kill(a, no_restart=True)
                actors = [a for a in actors if a not in hung]
                actors.extend(worker_cls.remote(net_config_dict, num_actions,
                                                mcts_config, config, seed_states)
                              for _ in hung)
        else:
            mcts = GameMCTS(net, mcts_config)
            for _ in range(config.games_per_iteration):
                sim_seed = int(seed_rng.integers(0, 2**31 - 1))
                seed_state_json = None
                if seed_states and config.seed_fraction > 0:
                    grng = random.Random(sim_seed)
                    if grng.random() < config.seed_fraction:
                        seed_state_json = grng.choice(seed_states)
                game_steps = play_self_play_game(mcts, sim_seed, config, seed_state_json)
                if game_steps:
                    iter_steps.extend(game_steps)
                    game_final_values.append(game_steps[-1].value_target)
            battles_resolved_total = mcts.statistics.battles_resolved

        replay_buffer.extend(iter_steps)

        tb_writer.add_scalar("self_play/games_played", config.games_per_iteration, iteration)
        tb_writer.add_scalar("self_play/steps_collected", len(iter_steps), iteration)
        tb_writer.add_scalar("self_play/replay_buffer_size", len(replay_buffer), iteration)
        tb_writer.add_scalar("self_play/battles_resolved", battles_resolved_total, iteration)
        if game_final_values:
            tb_writer.add_scalar("self_play/mean_terminal_value", float(np.mean(game_final_values)), iteration)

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

        policy_loss_str = (f"{np.mean(train_metrics_accum['policy_loss']):.4f}"
                           if train_metrics_accum['policy_loss'] else "skipped (buffer<batch_size)")
        value_loss_str = (f"{np.mean(train_metrics_accum['value_loss']):.4f}"
                          if train_metrics_accum['value_loss'] else "skipped (buffer<batch_size)")
        logger.info(
            f"[{run_name}] iteration {iteration}: games={len(game_final_values)} "
            f"steps={len(iter_steps)} buffer={len(replay_buffer)} "
            f"policy_loss={policy_loss_str} value_loss={value_loss_str}"
        )

        save_checkpoint(last_path, net, optimizer, iteration, config, net_config_dict, num_actions)
        is_last_iteration = iteration == num_iterations - 1
        if (iteration - start_iteration) % config.buffer_save_interval == 0 or is_last_iteration:
            save_replay_buffer(buffer_path, replay_buffer.state_dict())

        if config.eval_interval > 0 and (iteration % config.eval_interval == 0 or is_last_iteration):
            eval_metrics = evaluate_game_self_play(net, eval_seeds, config, mcts_config)
            for k, v in eval_metrics.items():
                tb_writer.add_scalar(f"eval/{k}", v, iteration)
            logger.info(
                f"[{run_name}] eval @ iteration {iteration} (n={config.eval_num_games}): "
                f"greedy win={eval_metrics['greedy_victory_rate']:.3f} "
                f"score={eval_metrics['greedy_mean_final_score']:.1f} "
                f"floor={eval_metrics['greedy_mean_floor']:.1f} | "
                f"mcts win={eval_metrics['mcts_victory_rate']:.3f} "
                f"score={eval_metrics['mcts_mean_final_score']:.1f} "
                f"floor={eval_metrics['mcts_mean_floor']:.1f}"
            )
            snapshot_path = experiment_path / f"checkpoint_iter{iteration}_{run_name}.pt"
            save_checkpoint(snapshot_path, net, optimizer, iteration, config, net_config_dict, num_actions)
            with open(experiment_path / f"eval_iter{iteration}_{run_name}.json", "w") as f:
                json.dump({"iteration": iteration, **eval_metrics}, f, indent=2, default=str)

        summary = {
            "run_name": run_name, "iteration": iteration,
            "self_play_config": config.to_dict(),
            "checkpoint_path": str(last_path), "buffer_path": str(buffer_path),
        }
        with open(experiment_path / f"summary_{run_name}.json", "w") as f:
            json.dump(summary, f, indent=2, default=str)

    tb_writer.close()
    return summary
