"""Investigation script #2: what does the network split for full-game play
actually have to accommodate?

The full-game training question has two coupled sub-questions:

  (1) **Network split** — one net or several? Game (out-of-combat) and battle
      states have *different observation encodings and different action
      semantics*. This script reports those dimensions and their overlap so the
      split is decided on facts, not assumption. It also confirms the already
      trained battle net (`BattlePolicyValueNetwork`) can be reused unchanged as
      the battle "worker" / per-battle value oracle.

  (2) **Plumbing readiness** — the RLlib `HierarchicalStsEnvironment` is the
      intended vehicle for a manager(game)/worker(battle) policy. This script
      smoke-tests it (and the simpler `StsSkipbattleEnvironment`) end-to-end and
      reports whatever breaks, so we know the actual state of the infra before
      designing training on top of it.

This script trains nothing and is safe to run alongside a training job.

Usage:
    conda run -n stsrl python stsrl/scripts/investigate_architecture.py \
        --battle-checkpoint experiments/self_play/run1/checkpoint_last_self_play_v1.pt
"""
import argparse
import logging
import traceback
from pathlib import Path

import numpy as np

import stsrl.slaythespire as sts
from stsrl.game_encoding import StsEncodings
from stsrl.environments.constants import PLAYER_CLASS

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)


def report_dims():
    E = StsEncodings
    game_obs = len(E.nniInstance.getObservationMaximums())
    battle_obs = len(E.nniInstance.getBattleObservationMaximums())
    game_act = E.encodingInstance.game_action_space_size
    battle_act = E.encodingInstance.battle_action_space_size

    print("\n" + "=" * 70)
    print("OBSERVATION / ACTION DIMENSIONS")
    print("=" * 70)
    print(f"  game   observation dim : {game_obs}")
    print(f"  battle observation dim : {battle_obs}")
    print(f"  game   action space    : {game_act}")
    print(f"  battle action space    : {battle_act}")
    print("\nImplications:")
    print(f"  - Observation encoders CANNOT be shared as-is: game obs ({game_obs}) and")
    print(f"    battle obs ({battle_obs}) are different-width vectors with different")
    print("    semantics (map/deck/relics/economy vs. hand/monsters/energy/block).")
    print(f"  - The action heads differ too ({game_act} game actions vs {battle_act} battle).")
    print("    A single shared head would waste ~half its outputs in each mode.")
    print("  => The natural split is TWO nets (or two encoder+head stacks over an")
    print("     optionally shared trunk): a GAME policy/value on the game obs, and")
    print("     the EXISTING battle policy/value (already trained) as the worker.")
    print("=" * 70)
    return dict(game_obs=game_obs, battle_obs=battle_obs, game_act=game_act, battle_act=battle_act)


def check_battle_net_reusable(checkpoint: Path, device: str = "cpu"):
    print("\n" + "=" * 70)
    print("BATTLE NET REUSE (can the trained battle net be the worker / cost oracle?)")
    print("=" * 70)
    if checkpoint is None or not Path(checkpoint).exists():
        print(f"  (skipped: checkpoint {checkpoint} not found)")
        return
    try:
        import torch
        from stsrl.imitation.training import (TrainingConfig, build_network,
                                              load_checkpoint, load_trained_network)
        ckpt = load_checkpoint(checkpoint, device)
        # Two checkpoint formats exist: BC checkpoints store the net hyperparams
        # under "config"; self-play checkpoints store them under "net_config".
        # (Finding: load_trained_network only handles the BC format, so a
        # self-play checkpoint like run1's cannot be loaded through it directly.)
        if "config" in ckpt:
            net = load_trained_network(checkpoint, device=device)
        elif "net_config" in ckpt:
            net_config = TrainingConfig(**ckpt["net_config"])
            net = build_network(net_config, num_actions=ckpt["num_actions"], device=device)
            net.load_state_dict(ckpt["model_state_dict"])
            print("  (loaded self-play-format checkpoint via net_config)")
        else:
            print(f"  unrecognized checkpoint format; keys={sorted(ckpt.keys())}")
            return
        net.eval()

        # Encode a real battle-start state and get the net's value estimate.
        gc = sts.GameContext(PLAYER_CLASS, 42, 0)
        # advance to the first battle
        guard = 0
        while gc.screen_state != sts.ScreenState.BATTLE and gc.outcome == sts.GameOutcome.UNDECIDED and guard < 200:
            actions = gc.get_available_actions()
            if not actions:
                break
            gc.execute(actions[0])
            guard += 1
        if gc.screen_state != sts.ScreenState.BATTLE:
            print("  (could not reach a battle to test on)")
            return
        bc = sts.BattleContext()
        bc.init(gc)
        obs = StsEncodings.encode_battle(gc, bc) / StsEncodings.nniInstance.getBattleObservationMaximums()
        mask = np.array(bc.get_valid_actions_mask(), dtype=bool)
        state = torch.tensor(obs, dtype=torch.float32).unsqueeze(0)
        with torch.no_grad():
            logits, value = net(state)
        n_legal = int(mask.sum())
        print(f"  loaded net OK: num_actions={net.num_actions}, obs_dim={state.shape[1]}")
        print(f"  battle-start value estimate = {float(value.item()):+.3f}  "
              f"(tanh-bounded [-1,1]; ~hp-preserved proxy)")
        print(f"  policy logits shape={tuple(logits.shape)}, legal actions here={n_legal}")
        print("  => The battle net runs unchanged on a live BattleContext, so it can")
        print("     serve as the worker policy AND as a per-battle value oracle that a")
        print("     game-level policy plans against (bootstrapping across the horizon).")
    except Exception:
        print("  FAILED to load/run battle net:")
        print(traceback.format_exc())
    print("=" * 70)


def smoke_skipbattle(steps: int = 40):
    print("\n" + "=" * 70)
    print("StsSkipbattleEnvironment smoke (out-of-combat-only decision stream)")
    print("=" * 70)
    try:
        from stsrl.environments.sts_env import StsSkipbattleEnvironment
        env = StsSkipbattleEnvironment()
        env.set_battle_predictor(None)  # unused; battles resolved by C++ agent
        obs, info = env.reset(seed=7)
        done = 0
        n = 0
        total_reward = 0.0
        for _ in range(steps):
            legal = info.get("legal_actions", [])
            if not legal:
                break
            a = legal[0]
            obs, reward, terminated, truncated, info = env.step(a)
            total_reward += reward
            n += 1
            if terminated or truncated:
                done = 1
                break
        print(f"  ran {n} out-of-combat steps OK; terminated={bool(done)}; "
              f"summed reward={total_reward:.3f}")
        print("  => usable today as the environment for an out-of-combat-only policy")
        print("     (battles auto-resolved by the C++ heuristic).")
    except Exception:
        print("  FAILED:")
        print(traceback.format_exc())
    print("=" * 70)


def smoke_hierarchical(steps: int = 40):
    print("\n" + "=" * 70)
    print("HierarchicalStsEnvironment smoke (RLlib MultiAgentEnv, manager+worker)")
    print("=" * 70)
    try:
        from stsrl.environments.hierarchical_env import HierarchicalStsEnvironment
        env = HierarchicalStsEnvironment()
        obs, info = env.reset(seed=7)
        n = 0
        agent_ids_seen = set()
        for _ in range(steps):
            if not obs:
                print(f"  step {n}: empty obs dict returned (agent switch/edge case)")
                break
            agent_id = list(obs.keys())[0]
            agent_ids_seen.add(agent_id)
            mask = obs[agent_id]["action_mask"]
            legal = np.flatnonzero(np.asarray(mask))
            if len(legal) == 0:
                print(f"  step {n}: no legal actions in mask for {agent_id}")
                break
            action = {agent_id: int(legal[0])}
            obs, rewards, terminateds, truncateds, info = env.step(action)
            n += 1
            if terminateds.get("__all__") or truncateds.get("__all__"):
                break
        print(f"  ran {n} steps OK; agent ids seen: {sorted(agent_ids_seen)[:6]}"
              f"{' ...' if len(agent_ids_seen) > 6 else ''}")
        print("  => hierarchical plumbing at least steps; review reward assignment")
        print("     (per-agent credit) before training — see script output above.")
    except Exception:
        print("  FAILED (this is the state of the hierarchical infra today):")
        print(traceback.format_exc())
    print("=" * 70)


def build_arg_parser():
    p = argparse.ArgumentParser(description="Full-game network-split / infra investigation")
    p.add_argument("--battle-checkpoint", type=Path,
                   default=Path("experiments/self_play/run1/checkpoint_last_self_play_v1.pt"))
    p.add_argument("--skip-hierarchical", action="store_true",
                   help="Skip the RLlib hierarchical env smoke (needs ray installed).")
    return p


def main():
    args = build_arg_parser().parse_args()
    report_dims()
    check_battle_net_reusable(args.battle_checkpoint)
    smoke_skipbattle()
    if not args.skip_hierarchical:
        smoke_hierarchical()


if __name__ == "__main__":
    main()
