"""Phase-C joint training: `HierarchicalStsEnvironment` played end-to-end (real
battles, not skip-resolved), with the game (manager) agent and the battle_N
(worker) sub-agents each collecting their own attributed rollout.

**The open question this compares**: does jointly updating the battle net from
these hierarchical rollouts improve it, or does it just add noise relative to
letting it keep improving via the existing, cleanly-shaped self-play loop while
only the game net trains here? Two arms:

- ``frozen_battle``: battle net is loaded once and never updated; only the game
  net trains. The "manager learns to route around a fixed worker" baseline.
- ``joint``: both nets receive gradient updates from the same rollouts, each
  from its own attributed steps (game steps -> game net, all battle_N steps,
  pooled across sub-episodes, -> the single shared battle net).

Same vanilla-REINFORCE-with-baseline algorithm as `game_env_trainer.py`
(deliberately not PPO/not MCTS, per project direction) — this module reuses
its `RolloutStep`, `_discounted_returns`, and `train_on_batch` directly, since
those are agent-agnostic.

Two compass metrics are tracked, separately, so a regression in one is never
hidden by an improvement in the other:
- game-level: win-rate / floor / score on held-out seeds (vs. the 10k-sim
  C++ ceiling and a random baseline), via a light greedy-rollout evaluator.
- battle-level: win-rate / HP-preserved on held-out battles, via the existing
  policy-agnostic harness (`stsrl/imitation/evaluation.py`) — this is what
  would catch "joint training quietly made the battle net worse."
"""
import dataclasses
import logging
from pathlib import Path
from typing import Dict, List, Literal, Optional

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter

import stsrl.slaythespire as sts
from stsrl.environments.battle_env import load_prerecorded_battle
from stsrl.environments.hierarchical_env import HierarchicalStsEnvironment
from stsrl.game_encoding import StsEncodings
from stsrl.imitation.evaluation import evaluate_policy, make_network_policy
from stsrl.models.battle_policy_value_network import masked_log_softmax
from stsrl.trainer.game_env_trainer import (GameTrainConfig, RolloutStep, _discounted_returns,
                                            _select_action, build_game_network, evaluate_ceiling,
                                            train_on_batch)

logger = logging.getLogger(__name__)

Arm = Literal["frozen_battle", "joint"]
# "reinforce": today's vanilla policy-gradient-with-baseline (both nets).
# "ppo": clipped-surrogate multi-epoch updates (both nets, both arms).
# "alphazero": battle net trains via MCTS-visit-count distillation (real
#   search during rollout collection, not just eval) + real-outcome value
#   regression; only meaningful with arm="joint" (frozen_battle never trains
#   the battle net at all). The game net has no equivalent search available
#   (no out-of-combat MCTS exists in this codebase — building one is a
#   separate, heavier effort) so it falls back to "ppo" in this mode.
Algorithm = Literal["reinforce", "ppo", "alphazero"]


@dataclasses.dataclass
class HierarchicalTrainConfig:
    ascension: int = 0
    episodes_per_iteration: int = 4        # full hierarchical episodes run 5-15x longer than skip-battle
    max_episode_steps: int = 1500
    game_learning_rate: float = 3e-4
    battle_learning_rate: float = 1e-4
    value_loss_weight: float = 0.5
    entropy_coef: float = 0.01
    grad_clip: float = 1.0
    weight_decay: float = 1e-4
    game_gamma: float = 0.99
    battle_gamma: float = 0.98
    hidden_size: int = 256          # only used if a net is built from scratch (no checkpoint)
    num_trunk_layers: int = 2
    dropout: float = 0.1
    seed: int = 0
    eval_interval: int = 5
    eval_num_games: int = 8
    eval_ceiling: bool = True
    eval_ceiling_sims: int = 10_000
    eval_battle_count: int = 30      # held-out battles for the greedy battle-level compass
    # MCTS eval is real but expensive (per-action network search inside every
    # battle, inside every game). The routine end-to-end MCTS pass baked into
    # every training run (used to pick between arms) stays CHEAP: few sims,
    # few games/battles, batched leaf inference. It's meant to catch a large,
    # qualitative difference between arms, not to produce a live-strength
    # number. Once an arm is chosen, run `verify_checkpoint()` / the
    # `--verify` CLI mode separately at a larger sample/sim budget to confirm
    # the win before trusting it for anything higher-stakes.
    eval_battle_mcts_sims: int = 50
    final_mcts_eval_games: int = 3       # subset of eval_num_games used for the routine MCTS game-level pass
    final_mcts_eval_battles: int = 10    # subset of eval_battle_count used for the routine MCTS battle-level pass
    mcts_batch_size: int = 16            # leaf-batch size for search_batched (see AlphaZeroMCTS.search_batched)
    game_checkpoint: Optional[str] = None
    battle_checkpoint: Optional[str] = None
    device: str = "cpu"

    algorithm: Algorithm = "reinforce"
    # PPO (algorithm="ppo", or the game net under algorithm="alphazero"):
    # clipped-surrogate updates reusing one fixed advantage estimate (computed
    # from the pre-update net) across several epochs of shuffled minibatches.
    ppo_epochs: int = 4
    ppo_clip_eps: float = 0.2
    ppo_minibatch_size: int = 256
    # AlphaZero (algorithm="alphazero", battle net only): real MCTS search
    # during *training* rollout collection, not just eval. Kept far cheaper
    # than the eval-tier sims (50+, see eval_battle_mcts_sims) since this runs
    # on every battle step of every training episode, not just periodically —
    # calibrate cheap first (per this project's established discipline) before
    # scaling up episodes_per_iteration/num_iterations.
    alphazero_train_sims: int = 25
    alphazero_temperature: float = 1.0   # visit-count sampling temperature for self-play exploration

    # HP-preservation shaping for the game (manager) agent's own out-of-combat
    # steps, on top of the existing floor-progress shaping. See
    # HierarchicalStsEnvironment.__init__ for the motivation (diagnose_deaths.py
    # found 100% of losses are HP-attrition deaths, mostly still in Act 1,
    # despite a high battle-level win-rate — the manager has no dense signal
    # that resting/routing decisions affect survival). Default 0.0 preserves
    # prior behavior; set > 0 to test the shaping.
    hp_delta_weight: float = 0.0

    # Map-routing shaping: rewards the manager for actually entering a shop
    # room when it steps onto one. See HierarchicalStsEnvironment.__init__ for
    # the motivation (check_map_routing.py found shop nodes are routed onto
    # only ~53% of the time they're reachable, vs ~87% for rest sites).
    # Default 0.0 preserves prior behavior.
    shop_visit_weight: float = 0.0

    # Battle-agent behavioral shaping, targeting two specific defects found by
    # diagnose_battle_gap.py (net vs C++ heuristic teacher on identical
    # shadowed battle states): the net plays Power cards ~6x more often than
    # the teacher, including at low HP when attacking/defending would be
    # better, and drinks potions ~2.4x more often with no HP-threshold
    # rationale. Both penalize the acting battle_N agent's own decision,
    # evaluated against its own (bc-level) HP fraction just before the action
    # executes. Defaults 0.0 preserve prior behavior.
    power_card_low_hp_penalty: float = 0.0
    power_card_low_hp_threshold: float = 0.5
    potion_use_penalty: float = 0.0
    potion_use_hp_threshold: float = 0.6

    # Auxiliary BC-to-teacher regularization for the battle net's PPO update
    # (algorithm="ppo" only): an extra cross-entropy term toward the C++
    # scrum-teacher's recorded action on states from the existing prerecorded
    # battle logs, mixed into `train_on_batch_ppo`'s loss alongside the PPO
    # objective. Targets the same diagnosed defects as
    # power_card_low_hp_penalty/potion_use_penalty (net overplays Power
    # cards/potions vs. the teacher) via direct imitation instead of a scalar
    # reward penalty — tried after every tested penalty magnitude (0.1/0.05
    # down to 0.02/0.01) made the checkpoint worse, not better. Default 0.0
    # preserves prior behavior.
    battle_bc_weight: float = 0.0
    battle_bc_log_path: str = "resources/imitation/battle_logs_A0.log"

    def to_dict(self) -> Dict:
        return dataclasses.asdict(self)


def load_game_net(config: HierarchicalTrainConfig, num_actions: int):
    """Warm-start from a Phase-A/B game checkpoint (falls back to a fresh net
    if none given — not the expected path, since Phase C should build on
    floor_bootstrap). Returns ``(net, net_config_dict, num_actions_used)`` —
    when loading from a checkpoint, the net is built with *that checkpoint's*
    ``num_actions`` (which can differ from the ``num_actions`` argument if the
    current `StsEncodings.game_action_space_size` has since changed), not the
    passed-in value. Callers must persist both the config dict *and*
    ``num_actions_used`` in any checkpoint they save — saving the wrong one
    silently breaks reloading (size-mismatch on `load_state_dict`)."""
    device = config.device
    if config.game_checkpoint:
        ckpt = torch.load(config.game_checkpoint, map_location=device, weights_only=False)
        field_names = {f.name for f in GameTrainConfig.__dataclass_fields__.values()}
        net_cfg = GameTrainConfig(**{k: v for k, v in ckpt["net_config"].items() if k in field_names})
        net = build_game_network(net_cfg, num_actions=ckpt["num_actions"], device=device)
        net.load_state_dict(ckpt["model_state_dict"])
        logger.info(f"Loaded game net from {config.game_checkpoint} (iter={ckpt.get('iteration')})")
        return net, net_cfg.to_dict(), ckpt["num_actions"]
    net_cfg = GameTrainConfig(hidden_size=config.hidden_size, num_trunk_layers=config.num_trunk_layers,
                              dropout=config.dropout)
    return build_game_network(net_cfg, num_actions=num_actions, device=device), net_cfg.to_dict(), num_actions


def load_battle_net(config: HierarchicalTrainConfig):
    """Returns ``(net, net_config_dict)``. Callers that save a new battle
    checkpoint must persist ``net_config_dict`` under the ``"net_config"`` key
    (matching what `load_trained_network` expects on reload) — a checkpoint
    saved with only weights and no config cannot be rebuilt later (see the
    ``KeyError`` in `stsrl.imitation.training.load_trained_network`)."""
    if not config.battle_checkpoint:
        raise ValueError("HierarchicalTrainConfig.battle_checkpoint is required (Phase C builds on "
                         "an existing self-play battle net, not a from-scratch one).")
    from stsrl.imitation.training import TrainingConfig, build_network, load_checkpoint
    ckpt = load_checkpoint(config.battle_checkpoint, config.device)
    config_dict = ckpt.get("config") or ckpt.get("net_config")
    if config_dict is None:
        raise KeyError(f"Checkpoint {config.battle_checkpoint} has neither 'config' nor 'net_config'; "
                       f"keys present: {sorted(ckpt.keys())}")
    field_names = {f.name for f in TrainingConfig.__dataclass_fields__.values()}
    net_cfg = TrainingConfig(**{k: v for k, v in config_dict.items() if k in field_names})
    net = build_network(net_cfg, num_actions=ckpt["num_actions"], device=config.device)
    net.load_state_dict(ckpt["model_state_dict"])
    logger.info(f"Loaded battle net from {config.battle_checkpoint}")
    return net, net_cfg.to_dict()


@dataclasses.dataclass
class HierarchicalEpisodeSummary:
    game_ret: float
    battle_ret: float
    final_score: int
    floor: int
    victory: bool
    n_battles: int
    length: int


def _select_action_with_log_prob(net, obs_vec: np.ndarray, mask: np.ndarray, device: str):
    """PPO behavior-policy action selection: samples stochastically (PPO needs
    on-policy exploration to have anything to clip) and returns the sampled
    action's log-prob under the *current* net, to be stored as the "old"
    log-prob for the importance-sampling ratio at update time.

    Must run in eval() mode: dropout left active here would make the "old"
    log-prob a function of a random dropout mask rather than the parameters,
    so the ratio computed later (exp(new_log_prob - old_log_prob)) would
    reflect mask noise, not any real policy change — a spurious signal that
    compounds every PPO update. `net` is left in eval() mode; callers that
    need train() (the update functions) set it themselves."""
    net.eval()
    state = torch.tensor(obs_vec, dtype=torch.float32, device=device).unsqueeze(0)
    mask_t = torch.tensor(mask, dtype=torch.bool, device=device).unsqueeze(0)
    with torch.no_grad():
        logits, _ = net(state)
        log_probs = masked_log_softmax(logits, mask_t)[0]
        probs = log_probs.exp()
    action = int(torch.multinomial(probs, 1).item())
    return action, float(log_probs[action].item())


def _select_battle_action_mcts_with_policy(battle_net, env: HierarchicalStsEnvironment, mask: np.ndarray,
                                           mcts_config, batch_size: int = 16, temperature: float = 1.0):
    """AlphaZero self-play action selection: run real MCTS search and return
    both the played action (sampled proportional to visit counts, per
    AlphaZero's self-play exploration convention — not the greedy
    `get_best_action` used at eval time) and the full visit-count policy
    vector, which `train_battle_alphazero_batch` distills the network's
    policy head onto."""
    from stsrl.mcts.alpha_zero_mcts import AlphaZeroMCTS
    mcts = AlphaZeroMCTS(battle_net, mcts_config)
    policy, _root = mcts.search_batched(env.bc, mcts_config.num_simulations, game_context=env.gc,
                                        batch_size=batch_size)
    search_action = mcts.get_action_with_temperature(temperature)
    if search_action is None:
        action = int(np.flatnonzero(mask)[0])
    else:
        action = StsEncodings.encode_battle_action(search_action)
    return action, policy


def _select_battle_action_mcts(battle_net, env: HierarchicalStsEnvironment, mask: np.ndarray,
                               mcts_config, batch_size: int = 16) -> int:
    """Choose the battle action via real MCTS search on the env's current
    `bc`/`gc`, exactly as `play_live_alpha_zero.py` does live — this is what's
    actually deployed, and self-play's own eval shows it reliably beats the
    raw greedy network. Only used for evaluation (never for training rollout
    collection, which stays cheap/greedy per project direction). Uses
    `search_batched` (batched leaf network inference, same tree semantics as
    `search()`) since unbatched search's per-simulation forward passes are the
    dominant cost of end-to-end MCTS eval."""
    from stsrl.mcts.alpha_zero_mcts import AlphaZeroMCTS
    mcts = AlphaZeroMCTS(battle_net, mcts_config)
    mcts.search_batched(env.bc, mcts_config.num_simulations, game_context=env.gc, batch_size=batch_size)
    search_action = mcts.get_best_action()
    if search_action is None:
        return int(np.flatnonzero(mask)[0])
    return StsEncodings.encode_battle_action(search_action)


def _select_game_action_mcts(game_net, env: HierarchicalStsEnvironment, mask: np.ndarray,
                             game_mcts_config, batch_size: int = 16) -> int:
    """Choose the game (out-of-combat) action via real MCTS search on the
    env's current `gc`, mirroring `_select_battle_action_mcts` for the game
    level (see `stsrl.mcts.game_mcts.GameMCTS`). Eval/inference only, never
    used for training rollout collection."""
    from stsrl.mcts.game_mcts import GameMCTS
    mcts = GameMCTS(game_net, game_mcts_config)
    mcts.search_batched(env.gc, game_mcts_config.num_simulations, batch_size=batch_size)
    search_action = mcts.get_best_action()
    if search_action is None:
        return int(np.flatnonzero(mask)[0])
    return StsEncodings.encode_game_action(search_action)


def collect_episode(env: HierarchicalStsEnvironment, game_net, battle_net,
                    config: HierarchicalTrainConfig, seed: int, deterministic: bool = False,
                    battle_mcts_config=None, game_mcts_config=None, algorithm: Algorithm = "reinforce"):
    """Roll out one full hierarchical episode, routing each step to the acting
    agent's own buffer. Battle sub-episodes are collected independently (each
    terminates at its own battle end) so their discounted returns don't leak
    across battles; the game agent's steps form one continuous trajectory for
    the whole episode.

    ``battle_mcts_config``: when set, battle_N actions come from real MCTS
    search instead of the raw greedy network (see `_select_battle_action_mcts`)
    — used for the "what we actually care about" end-to-end eval, not training
    rollout collection. ``game_mcts_config``: same idea for the game (manager)
    agent's own steps, via `_select_game_action_mcts`/`GameMCTS`.

    ``algorithm``: only affects *training* rollout collection (``deterministic
    =False`` and no ``battle_mcts_config`` override, i.e. never touches eval
    calls). ``"ppo"`` samples stochastically and records the action's log-prob
    (needed for PPO's importance-sampling ratio) for both game and battle
    steps. ``"alphazero"`` additionally drives battle_N actions via real MCTS
    self-play (`_select_battle_action_mcts_with_policy`) at
    ``config.alphazero_train_sims``, recording the visit-count policy as the
    distillation target; the game net still uses the PPO path (no
    out-of-combat MCTS exists — see `Algorithm`'s docstring)."""
    device = config.device
    obs, info = env.reset(seed=seed)
    agent_id = list(obs.keys())[0]

    game_steps: List[RolloutStep] = []
    battle_subepisodes: Dict[str, List[RolloutStep]] = {}
    n_battles = 0
    n = 0
    terminated = truncated = False
    while n < config.max_episode_steps:
        o = obs[agent_id]
        is_battle_agent = agent_id.startswith("battle_")
        net = battle_net if is_battle_agent else game_net
        obs_vec = np.asarray(o["observations"], dtype=np.float32)
        mask = np.asarray(o["action_mask"], dtype=bool)
        if not mask.any():
            break
        log_prob = None
        mcts_policy = None
        if is_battle_agent and battle_mcts_config is not None:
            action = _select_battle_action_mcts(battle_net, env, mask, battle_mcts_config,
                                                batch_size=config.mcts_batch_size)
        elif not is_battle_agent and game_mcts_config is not None:
            action = _select_game_action_mcts(game_net, env, mask, game_mcts_config,
                                              batch_size=config.mcts_batch_size)
        elif is_battle_agent and algorithm == "alphazero" and not deterministic:
            from stsrl.mcts.alpha_zero_mcts import MCTSConfig
            az_config = MCTSConfig(num_simulations=config.alphazero_train_sims)
            action, mcts_policy = _select_battle_action_mcts_with_policy(
                battle_net, env, mask, az_config, batch_size=config.mcts_batch_size,
                temperature=config.alphazero_temperature)
        elif algorithm in ("ppo", "alphazero") and not deterministic:
            action, log_prob = _select_action_with_log_prob(net, obs_vec, mask, device)
        else:
            action = _select_action(net, obs_vec, mask, device, deterministic)

        obs, rewards, terminateds, truncateds, info = env.step({agent_id: action})
        r = float(rewards.get(agent_id, 0.0))
        step = RolloutStep(obs=obs_vec, mask=mask, action=action, reward=r,
                           log_prob=log_prob, mcts_policy=mcts_policy)
        if agent_id.startswith("battle_"):
            if agent_id not in battle_subepisodes:
                n_battles += 1
            battle_subepisodes.setdefault(agent_id, []).append(step)
        else:
            game_steps.append(step)

        n += 1
        terminated = bool(terminateds.get("__all__", False))
        truncated = bool(truncateds.get("__all__", False))
        if terminated or truncated:
            break
        agent_id = list(obs.keys())[0]

    victory = env.gc.outcome == sts.GameOutcome.PLAYER_VICTORY
    summary = HierarchicalEpisodeSummary(
        game_ret=float(sum(s.reward for s in game_steps)),
        battle_ret=float(sum(s.reward for sub in battle_subepisodes.values() for s in sub)),
        final_score=int(env.gc.get_final_score()), floor=int(env.gc.floor_num),
        victory=bool(victory), n_battles=n_battles, length=n,
    )
    return game_steps, list(battle_subepisodes.values()), summary


def evaluate_game_level(game_net, battle_net, seeds: List[int], config: HierarchicalTrainConfig,
                        battle_mcts_config=None, game_mcts_config=None) -> Dict[str, float]:
    """End-to-end full-game rollouts on held-out seeds — the game-level compass
    metric. Game agent is greedy by default (pass ``game_mcts_config`` to drive
    it with real out-of-combat MCTS search instead — see
    `stsrl.mcts.game_mcts.GameMCTS`). Battle actions are greedy by default
    (cheap, used for the periodic in-training read); pass ``battle_mcts_config``
    to drive battles with real MCTS search instead — that's the actual
    deployed configuration and the number that matters for a final verdict,
    not just a training-progress signal."""
    env = HierarchicalStsEnvironment(ascension_level=config.ascension)
    scores, floors, wins = [], [], []
    for s in seeds:
        _, _, summ = collect_episode(env, game_net, battle_net, config, seed=s, deterministic=True,
                                     battle_mcts_config=battle_mcts_config, game_mcts_config=game_mcts_config)
        scores.append(summ.final_score)
        floors.append(summ.floor)
        wins.append(summ.victory)
    return {
        "n_games": len(seeds), "victory_rate": float(np.mean(wins)),
        "mean_final_score": float(np.mean(scores)), "mean_floor": float(np.mean(floors)),
    }


def evaluate_battle_level(battle_net, config: HierarchicalTrainConfig,
                          include_mcts: bool = False,
                          mcts_battle_count: Optional[int] = None,
                          mcts_sims: Optional[int] = None) -> Dict[str, Dict[str, float]]:
    """Win-rate / HP-preserved on held-out battles — the battle-level compass
    metric, tracked independently so battle-net regressions under `joint`
    can't hide behind an improving game-level score.

    Greedy (raw network) is cheap and run every eval, over the full
    ``eval_battle_count`` held-out set. MCTS is what's actually deployed live
    (see `play_live_alpha_zero.py`, which searches at 7500 sims) and reliably
    beats greedy (self-play's own eval showed this consistently) — but it's
    expensive, so it's opt-in (``include_mcts``) and defaults to a smaller
    ``mcts_battle_count``/``mcts_sims`` (routine, cheap tier — meant to catch
    a qualitative arm difference, not measure live strength). Pass larger
    values (via `verify_checkpoint`) for a one-off expensive confirmation."""
    all_battles = load_prerecorded_battle(num_battles=None)[-config.eval_battle_count:]
    out = {"greedy": evaluate_policy(make_network_policy(battle_net, deterministic=True),
                                     all_battles, label="battle_net_greedy")}
    if include_mcts:
        from stsrl.imitation.evaluation import make_mcts_policy
        from stsrl.mcts.alpha_zero_mcts import MCTSConfig
        n = mcts_battle_count if mcts_battle_count is not None else config.final_mcts_eval_battles
        sims = mcts_sims if mcts_sims is not None else config.eval_battle_mcts_sims
        mcts_battles = all_battles[-n:]
        policy = make_mcts_policy(battle_net, MCTSConfig(num_simulations=sims),
                                  batch_size=config.mcts_batch_size)
        out["mcts"] = evaluate_policy(policy, mcts_battles, label="battle_net_mcts")
    return out


_BC_PAIRS_CACHE: Dict[str, "np.ndarray"] = {}


def load_battle_bc_arrays(log_path: str):
    """Load (states, masks, actions) from the prerecorded scrum-teacher battle
    log for the auxiliary BC-to-teacher regularization term below. Cached by
    path — this is loaded once per training run, not per training step."""
    if log_path in _BC_PAIRS_CACHE:
        return _BC_PAIRS_CACHE[log_path]
    from stsrl.imitation.behavioral_cloning import build_state_action_pairs
    from stsrl.imitation.trajectories import load_records
    records = load_records(Path(log_path))
    pairs = build_state_action_pairs(records)
    states = np.stack([p.state for p in pairs]).astype(np.float32)
    masks = np.stack([p.mask for p in pairs]).astype(bool)
    actions = np.array([p.action for p in pairs], dtype=np.int64)
    logger.info(f"Loaded {len(pairs)} BC state-action pairs from {log_path} for battle_bc_weight regularization")
    result = (states, masks, actions)
    _BC_PAIRS_CACHE[log_path] = result
    return result


def train_on_batch_ppo(net, optimizer, steps: List[RolloutStep], returns: np.ndarray,
                       config: HierarchicalTrainConfig, device: str,
                       bc_data=None) -> Dict[str, float]:
    """Clipped-surrogate PPO update. The advantage is computed once, from the
    net *before* any of this call's updates (matching REINFORCE's baseline
    subtraction, just without recomputing it every epoch — standard PPO with
    a fixed, not-GAE, advantage estimate), then reused across
    ``config.ppo_epochs`` passes over shuffled minibatches — the data-reuse
    and ratio-clipping are what actually distinguish this from REINFORCE.

    ``bc_data``, if given, is ``(states, masks, actions)`` arrays from the
    scrum teacher (see ``load_battle_bc_arrays``); a same-sized minibatch is
    sampled each step and its cross-entropy toward the teacher's action is
    added at weight ``config.battle_bc_weight`` — a direct-imitation
    alternative to the (empirically harmful, see power_card_low_hp_penalty/
    potion_use_penalty docs) scalar reward-penalty approach.

    Returns metrics from the final minibatch of the final epoch."""
    obs_all = torch.tensor(np.stack([s.obs for s in steps]), dtype=torch.float32, device=device)
    masks_all = torch.tensor(np.stack([s.mask for s in steps]), dtype=torch.bool, device=device)
    actions_all = torch.tensor([s.action for s in steps], dtype=torch.long, device=device)
    old_log_probs_all = torch.tensor([s.log_prob for s in steps], dtype=torch.float32, device=device)
    returns_all = torch.tensor(returns, dtype=torch.float32, device=device)

    bc_states = bc_masks = bc_actions = None
    if bc_data is not None and config.battle_bc_weight > 0:
        bc_states_np, bc_masks_np, bc_actions_np = bc_data
        bc_states = torch.tensor(bc_states_np, dtype=torch.float32, device=device)
        bc_masks = torch.tensor(bc_masks_np, dtype=torch.bool, device=device)
        bc_actions = torch.tensor(bc_actions_np, dtype=torch.long, device=device)

    net.eval()
    with torch.no_grad():
        _, baseline_values = net(obs_all)
    advantages_all = returns_all - baseline_values
    advantages_all = (advantages_all - advantages_all.mean()) / (advantages_all.std() + 1e-8)

    n = len(steps)
    indices = np.arange(n)
    metrics = {}
    # Stay in eval() (dropout off) for the update passes too: `old_log_probs`
    # was captured in eval() mode at collection time (see
    # `_select_action_with_log_prob`), so `new_log_probs` must come from the
    # same deterministic forward for the ratio to reflect actual parameter
    # movement rather than independent dropout-mask draws. eval() mode is
    # still fully differentiable — this only disables the dropout layers,
    # gradients still flow and `optimizer.step()` still updates every
    # parameter normally.
    net.eval()
    for _ in range(config.ppo_epochs):
        np.random.shuffle(indices)
        for start in range(0, n, config.ppo_minibatch_size):
            mb = torch.as_tensor(indices[start:start + config.ppo_minibatch_size],
                                 dtype=torch.long, device=device)
            obs, masks, actions = obs_all[mb], masks_all[mb], actions_all[mb]
            old_log_probs, ret, advantages = old_log_probs_all[mb], returns_all[mb], advantages_all[mb]

            logits, values = net(obs)
            log_probs = masked_log_softmax(logits, masks)
            new_log_probs = log_probs.gather(1, actions.unsqueeze(1)).squeeze(1)
            ratio = torch.exp(new_log_probs - old_log_probs)
            clipped_ratio = torch.clamp(ratio, 1.0 - config.ppo_clip_eps, 1.0 + config.ppo_clip_eps)
            policy_loss = -torch.min(ratio * advantages, clipped_ratio * advantages).mean()
            value_loss = F.mse_loss(values, ret)
            probs = log_probs.exp()
            entropy = -(probs * log_probs.masked_fill(~masks, 0.0)).sum(dim=-1).mean()

            loss = policy_loss + config.value_loss_weight * value_loss - config.entropy_coef * entropy

            bc_loss_val = 0.0
            if bc_states is not None:
                bc_idx = torch.as_tensor(
                    np.random.randint(0, bc_states.shape[0], size=mb.shape[0]),
                    dtype=torch.long, device=device)
                bc_logits, _ = net(bc_states[bc_idx])
                bc_log_probs = masked_log_softmax(bc_logits, bc_masks[bc_idx])
                bc_loss = F.nll_loss(bc_log_probs, bc_actions[bc_idx])
                loss = loss + config.battle_bc_weight * bc_loss
                bc_loss_val = float(bc_loss.detach().item())

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), config.grad_clip)
            optimizer.step()
            metrics = {
                "policy_loss": float(policy_loss.detach().item()),
                "value_loss": float(value_loss.detach().item()),
                "entropy": float(entropy.detach().item()),
                "total_loss": float(loss.detach().item()),
            }
            if bc_states is not None:
                metrics["bc_loss"] = bc_loss_val
    return metrics


def train_battle_alphazero_batch(net, optimizer, steps: List[RolloutStep], value_targets: np.ndarray,
                                 config: HierarchicalTrainConfig, device: str) -> Dict[str, float]:
    """AlphaZero-style supervised distillation: cross-entropy of the network's
    policy head onto the MCTS visit-count distribution recorded at collection
    time (`_select_battle_action_mcts_with_policy`), plus MSE onto the real
    per-battle outcome value target — not a REINFORCE advantage-weighted
    log-prob. The network is trained to reproduce what search already found,
    which is the actual AlphaZero training objective."""
    obs = torch.tensor(np.stack([s.obs for s in steps]), dtype=torch.float32, device=device)
    masks = torch.tensor(np.stack([s.mask for s in steps]), dtype=torch.bool, device=device)
    target_policies = torch.tensor(np.stack([s.mcts_policy for s in steps]), dtype=torch.float32, device=device)
    values_target = torch.tensor(value_targets, dtype=torch.float32, device=device)

    net.train()
    logits, values = net(obs)
    log_probs = masked_log_softmax(logits, masks)
    policy_loss = -(target_policies * log_probs).sum(dim=-1).mean()
    value_loss = F.mse_loss(values, values_target)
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


def run_hierarchical_training(arm: Arm, config: HierarchicalTrainConfig, num_iterations: int,
                              experiment_path: Path, run_name: Optional[str] = None) -> Dict:
    run_name = run_name or arm
    experiment_path = Path(experiment_path)
    experiment_path.mkdir(parents=True, exist_ok=True)
    device = config.device

    torch.manual_seed(config.seed)
    np.random.seed(config.seed)

    num_game_actions = StsEncodings.encodingInstance.game_action_space_size
    game_net, game_net_cfg, num_game_actions = load_game_net(config, num_actions=num_game_actions)
    battle_net, battle_net_cfg = load_battle_net(config)

    game_opt = torch.optim.Adam(game_net.parameters(), lr=config.game_learning_rate, weight_decay=config.weight_decay)
    battle_opt = torch.optim.Adam(battle_net.parameters(), lr=config.battle_learning_rate, weight_decay=config.weight_decay)

    battle_bc_data = None
    if arm == "joint" and config.algorithm == "ppo" and config.battle_bc_weight > 0:
        battle_bc_data = load_battle_bc_arrays(config.battle_bc_log_path)

    env = HierarchicalStsEnvironment(ascension_level=config.ascension, hp_delta_weight=config.hp_delta_weight,
                                      shop_visit_weight=config.shop_visit_weight,
                                      power_card_low_hp_penalty=config.power_card_low_hp_penalty,
                                      power_card_low_hp_threshold=config.power_card_low_hp_threshold,
                                      potion_use_penalty=config.potion_use_penalty,
                                      potion_use_hp_threshold=config.potion_use_hp_threshold)
    tb = SummaryWriter(log_dir=str(experiment_path / "tensorboard" / run_name))

    rng = np.random.RandomState(config.seed)
    eval_seeds = [int(s) for s in rng.randint(0, 2**31 - 1, size=config.eval_num_games)]

    ceiling = None
    if config.eval_ceiling:
        game_cfg_for_ceiling = GameTrainConfig(eval_ceiling_sims=config.eval_ceiling_sims,
                                               ascension=config.ascension)
        ceiling = evaluate_ceiling(eval_seeds, game_cfg_for_ceiling)
        if ceiling:
            logger.info(f"[{run_name}] ceiling (C++, {config.eval_ceiling_sims} sims): "
                        f"win={ceiling['victory_rate']:.3f} score={ceiling['mean_final_score']:.1f} "
                        f"floor={ceiling['mean_floor']:.1f}")

    best_eval_score = -1e18
    history = []
    for it in range(num_iterations):
        game_batch: List[RolloutStep] = []
        game_returns_batch: List[np.ndarray] = []
        battle_batch: List[RolloutStep] = []
        battle_returns_batch: List[np.ndarray] = []
        battle_value_targets_batch: List[np.ndarray] = []
        summaries = []

        for ep in range(config.episodes_per_iteration):
            seed = config.seed * 100_000 + it * 1000 + ep
            game_steps, battle_subeps, summ = collect_episode(env, game_net, battle_net, config, seed=seed,
                                                               algorithm=config.algorithm)
            summaries.append(summ)
            if game_steps:
                game_batch.extend(game_steps)
                game_returns_batch.append(_discounted_returns([s.reward for s in game_steps], config.game_gamma))
            for sub in battle_subeps:
                if not sub:
                    continue
                battle_batch.extend(sub)
                if config.algorithm == "alphazero" and arm == "joint":
                    # AlphaZero target: the real terminal outcome (already
                    # HP-preserved/-1-on-loss, per `StsEnvironment.step`'s
                    # battle-end reward), broadcast to every step of this
                    # sub-episode — not a discounted return-to-go.
                    terminal_value = float(np.clip(sub[-1].reward, -1.0, 1.0))
                    battle_value_targets_batch.append(np.full(len(sub), terminal_value, dtype=np.float32))
                else:
                    battle_returns_batch.append(_discounted_returns([s.reward for s in sub], config.battle_gamma))

        metrics = {}
        if game_batch:
            game_returns = np.concatenate(game_returns_batch)
            if config.algorithm in ("ppo", "alphazero"):
                metrics["game"] = train_on_batch_ppo(game_net, game_opt, game_batch, game_returns, config, device)
            else:
                metrics["game"] = train_on_batch(game_net, game_opt, game_batch, game_returns, config, device)
        if arm == "joint" and battle_batch:
            if config.algorithm == "alphazero":
                battle_value_targets = np.concatenate(battle_value_targets_batch)
                metrics["battle"] = train_battle_alphazero_batch(battle_net, battle_opt, battle_batch,
                                                                  battle_value_targets, config, device)
            elif config.algorithm == "ppo":
                battle_returns = np.concatenate(battle_returns_batch)
                metrics["battle"] = train_on_batch_ppo(battle_net, battle_opt, battle_batch, battle_returns,
                                                       config, device, bc_data=battle_bc_data)
            else:
                battle_returns = np.concatenate(battle_returns_batch)
                metrics["battle"] = train_on_batch(battle_net, battle_opt, battle_batch, battle_returns,
                                                   config, device)

        mean_score = float(np.mean([s.final_score for s in summaries]))
        mean_floor = float(np.mean([s.floor for s in summaries]))
        win_rate = float(np.mean([s.victory for s in summaries]))
        mean_len = float(np.mean([s.length for s in summaries]))
        mean_n_battles = float(np.mean([s.n_battles for s in summaries]))
        tb.add_scalar("train/mean_final_score", mean_score, it)
        tb.add_scalar("train/mean_floor", mean_floor, it)
        tb.add_scalar("train/win_rate", win_rate, it)
        tb.add_scalar("train/mean_episode_len", mean_len, it)
        tb.add_scalar("train/mean_n_battles", mean_n_battles, it)
        for group, m in metrics.items():
            for k, v in m.items():
                tb.add_scalar(f"train/{group}_{k}", v, it)
        logger.info(f"[{run_name}] it {it}: score={mean_score:.1f} floor={mean_floor:.1f} "
                    f"win={win_rate:.2f} len={mean_len:.1f} n_battles={mean_n_battles:.1f} "
                    f"game_ploss={metrics.get('game', {}).get('policy_loss', float('nan')):.3f} "
                    f"battle_ploss={metrics.get('battle', {}).get('policy_loss', float('nan')):.3f}")

        is_last = it == num_iterations - 1
        if config.eval_interval > 0 and (it % config.eval_interval == 0 or is_last):
            ev = evaluate_game_level(game_net, battle_net, eval_seeds, config)
            bev = evaluate_battle_level(battle_net, config, include_mcts=is_last)
            bev_greedy = bev["greedy"]
            tb.add_scalar("eval/victory_rate", ev["victory_rate"], it)
            tb.add_scalar("eval/mean_final_score", ev["mean_final_score"], it)
            tb.add_scalar("eval/mean_floor", ev["mean_floor"], it)
            tb.add_scalar("eval/battle_win_rate", bev_greedy.get("win_rate", float("nan")), it)
            tb.add_scalar("eval/battle_hp_preserved", bev_greedy.get("mean_hp_preserved", float("nan")), it)
            log_line = (f"[{run_name}] eval @ it {it}: game win={ev['victory_rate']:.3f} "
                       f"score={ev['mean_final_score']:.1f} floor={ev['mean_floor']:.1f} | "
                       f"battle(greedy) win={bev_greedy.get('win_rate', float('nan')):.3f} "
                       f"hp={bev_greedy.get('mean_hp_preserved', float('nan')):.3f}")
            if "mcts" in bev:
                bev_mcts = bev["mcts"]
                tb.add_scalar("eval/battle_mcts_win_rate", bev_mcts.get("win_rate", float("nan")), it)
                tb.add_scalar("eval/battle_mcts_hp_preserved", bev_mcts.get("mean_hp_preserved", float("nan")), it)
                log_line += (f" | battle(mcts) win={bev_mcts.get('win_rate', float('nan')):.3f} "
                            f"hp={bev_mcts.get('mean_hp_preserved', float('nan')):.3f}")
            logger.info(log_line)
            history.append({"iteration": it, "game": ev, "battle": bev})
            if ev["mean_final_score"] > best_eval_score:
                best_eval_score = ev["mean_final_score"]
                torch.save({"iteration": it, "model_state_dict": game_net.state_dict(),
                           "num_actions": num_game_actions, "net_config": game_net_cfg, "eval": ev},
                          experiment_path / f"checkpoint_best_game_{run_name}.pt")
                if arm == "joint":
                    torch.save({"iteration": it, "model_state_dict": battle_net.state_dict(),
                               "num_actions": battle_net.num_actions, "net_config": battle_net_cfg,
                               "eval": bev_greedy},
                              experiment_path / f"checkpoint_best_battle_{run_name}.pt")

    from stsrl.mcts.alpha_zero_mcts import MCTSConfig
    final_game_eval_greedy = evaluate_game_level(game_net, battle_net, eval_seeds, config)
    # Routine/cheap MCTS pass: small game+battle counts, low sims, batched
    # inference — this is what every comparison run affords. It's meant to
    # pick a likely-better arm, not to certify live strength; run
    # `verify_checkpoint()` separately on the winner for that.
    final_game_eval_mcts = evaluate_game_level(
        game_net, battle_net, eval_seeds[:config.final_mcts_eval_games], config,
        battle_mcts_config=MCTSConfig(num_simulations=config.eval_battle_mcts_sims))
    final_battle_eval = evaluate_battle_level(battle_net, config, include_mcts=True)
    logger.info(f"[{run_name}] FINAL end-to-end eval (routine, cheap tier: "
                f"{config.final_mcts_eval_games} games / {config.final_mcts_eval_battles} battles "
                f"@ {config.eval_battle_mcts_sims} sims): "
                f"win={final_game_eval_mcts['victory_rate']:.3f} "
                f"score={final_game_eval_mcts['mean_final_score']:.1f} "
                f"floor={final_game_eval_mcts['mean_floor']:.1f} "
                f"(greedy-battle read: win={final_game_eval_greedy['victory_rate']:.3f} "
                f"score={final_game_eval_greedy['mean_final_score']:.1f})")
    summary = {
        "run_name": run_name, "arm": arm, "train_config": config.to_dict(),
        "final_game_eval": final_game_eval_mcts, "final_game_eval_greedy_battle": final_game_eval_greedy,
        "final_battle_eval": final_battle_eval,
        "best_eval_mean_score": best_eval_score, "ceiling": ceiling, "eval_history": history,
    }
    with open(experiment_path / f"summary_{run_name}.json", "w") as f:
        import json
        json.dump(summary, f, indent=2, default=str)
    tb.close()
    return summary


def verify_checkpoint(game_checkpoint: str, battle_checkpoint: str, config: HierarchicalTrainConfig,
                      num_games: int = 6, num_battles: int = 20, mcts_sims: int = 150,
                      seed: int = 0) -> Dict:
    """One-off end-to-end verification at a larger sample size / sim budget
    than the cheap routine pass embedded in `run_hierarchical_training`
    (whose ``eval_battle_mcts_sims``/``final_mcts_eval_games``/
    ``final_mcts_eval_battles`` are cut down so every arm in a comparison can
    afford an MCTS pass at all). Meant to be run **once**, standalone, on
    whichever arm's saved checkpoints won the cheap comparison — not per-arm
    per-iteration. With `search_batched` this is ~7 min/arm at the defaults
    (measured: ~42.5s/game at 200 sims, ~1.6s/battle at 200 sims), not the
    hours the original unbatched full-sample pass took."""
    verify_config = dataclasses.replace(config, game_checkpoint=game_checkpoint,
                                        battle_checkpoint=battle_checkpoint)
    game_net, _, _ = load_game_net(verify_config, num_actions=StsEncodings.encodingInstance.game_action_space_size)
    battle_net, _ = load_battle_net(verify_config)

    rng = np.random.RandomState(seed)
    seeds = [int(s) for s in rng.randint(0, 2**31 - 1, size=num_games)]

    from stsrl.mcts.alpha_zero_mcts import MCTSConfig
    game_eval = evaluate_game_level(
        game_net, battle_net, seeds, verify_config,
        battle_mcts_config=MCTSConfig(num_simulations=mcts_sims))
    battle_eval = evaluate_battle_level(
        battle_net, verify_config, include_mcts=True,
        mcts_battle_count=num_battles, mcts_sims=mcts_sims)
    logger.info(f"VERIFY (full tier: {num_games} games / {num_battles} battles @ {mcts_sims} sims): "
                f"game win={game_eval['victory_rate']:.3f} score={game_eval['mean_final_score']:.1f} "
                f"floor={game_eval['mean_floor']:.1f} | battle(mcts) "
                f"win={battle_eval['mcts']['win_rate']:.3f} hp={battle_eval['mcts']['mean_hp_preserved']:.3f}")
    return {"game_checkpoint": game_checkpoint, "battle_checkpoint": battle_checkpoint,
           "num_games": num_games, "num_battles": num_battles, "mcts_sims": mcts_sims,
           "game_eval": game_eval, "battle_eval": battle_eval}
