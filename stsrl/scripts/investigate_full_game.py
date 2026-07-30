"""Investigation script #1: profile the *structure* of a full STS run.

Goal (see the full-game training investigation): before committing to any
architecture or credit-assignment scheme for out-of-combat play, measure what
the problem actually looks like. Concretely, per run:

- **Horizon**: how many out-of-combat decisions vs. battles per game? This is
  the credit-assignment distance between an out-of-combat choice (a card pick, a
  path choice) and the terminal reward.
- **Decision mix**: histogram of out-of-combat decision *types*
  (`GameActionType`: map/reward/campfire/shop/event/...), and how many are
  *real* choices (>1 legal action) vs. *forced* (1 legal action, no learning
  signal).
- **Reward landscape**: `get_final_score()` is only surfaced at game end. We log
  the *score-so-far* at each out-of-combat decision and the final score, then
  report how predictive mid-game features (floor, HP, gold, score-so-far) are of
  the final score — i.e. whether a bootstrapped/shaped value could carry signal
  back, or whether it is effectively a single sparse terminal reward across a
  very long horizon.
- **Battle cost**: HP lost per battle and turns per battle, to see how much the
  (already-trained) battle value net could serve as a per-battle "cost oracle"
  the game policy plans around.

Battles are resolved by the C++ heuristic (`sts.BattleAgent`, the same teacher
self-play/BC use). Out-of-combat choices use a configurable baseline policy
(`--out-of-combat`), since we have no trained game policy yet. This is a
*structure* probe, not a strength benchmark: random pathing is a deliberately
neutral baseline for measuring horizon/decision-mix; it is not how a good agent
would play.

Usage:
    conda run -n stsrl python stsrl/scripts/investigate_full_game.py \
        --num-games 30 --battle-sims 500 --out-of-combat random \
        --out experiments/investigation/full_game_profile.json
"""
import argparse
import json
import logging
import random
import time
from collections import Counter
from pathlib import Path

import numpy as np

import stsrl.slaythespire as sts
from stsrl.environments.constants import PLAYER_CLASS

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)

ACTION_TYPE_NAMES = {
    0: "INVALID", 1: "DISCARD_POTION", 2: "DRINK_POTION", 3: "EVENT_CHOICE",
    4: "REWARD_CHOICE", 5: "BOSS_RELIC_CHOICE", 6: "CARD_SELECT", 7: "MAP_CHOICE",
    8: "TREASURE_OPEN", 9: "TREASURE_SKIP", 10: "CAMPFIRE_CHOICE", 11: "SHOP_CHOICE",
    12: "SKIP",
}


def _action_type_name(action, gc) -> str:
    try:
        t = action.action_type(gc)
        return ACTION_TYPE_NAMES.get(int(t), str(t))
    except Exception:
        return "UNKNOWN"


def _resolve_battle(gc, battle_sims: int, max_battle_steps: int = 500):
    """Play the current battle to termination with the C++ heuristic teacher.
    Returns (hp_before, hp_after, turns, won)."""
    bc = sts.BattleContext()
    bc.init(gc)
    hp_before = bc.player.hp
    steps = 0
    while bc.outcome == sts.BattleOutcome.UNDECIDED and steps < max_battle_steps:
        searcher = sts.BattleAgent(bc)
        searcher.search(battle_sims)
        if searcher.best_action_sequence:
            bc.execute(searcher.best_action_sequence[0])
        else:
            avail = bc.get_available_actions()
            if not avail:
                break
            bc.execute(avail[0])
        steps += 1
    turns = bc.turn
    won = bc.outcome != sts.BattleOutcome.PLAYER_LOSS
    hp_after = bc.player.hp
    bc.exit_battle(gc)
    return hp_before, hp_after, turns, won


def _pick_out_of_combat(gc, actions, policy: str, rng: random.Random):
    """Baseline out-of-combat action selection (no trained game policy exists)."""
    if policy == "random" or len(actions) == 1:
        return rng.choice(actions)
    if policy == "greedy":
        # A crude "grab value / heal" heuristic to get *deeper* runs than random,
        # purely so the profiler also samples late-game structure. Prefer taking
        # rewards / resting over skipping.
        def score(a):
            t = int(a.action_type(gc))
            if t == 9 or t == 12:  # TREASURE_SKIP / SKIP
                return -1
            return 1
        best = max(score(a) for a in actions)
        return rng.choice([a for a in actions if score(a) == best])
    return rng.choice(actions)


def profile_game(seed: int, battle_sims: int, policy: str, rng: random.Random,
                 max_floors: int = 60):
    gc = sts.GameContext(PLAYER_CLASS, seed, 0)

    decisions = []       # per out-of-combat decision records
    battles = []         # per battle records
    forced = 0
    real = 0
    guard = 0
    max_guard = 5000
    while gc.outcome == sts.GameOutcome.UNDECIDED and gc.floor_num < max_floors and guard < max_guard:
        guard += 1
        if gc.screen_state == sts.ScreenState.BATTLE:
            hp_before, hp_after, turns, won = _resolve_battle(gc, battle_sims)
            battles.append({
                "floor": int(gc.floor_num), "act": int(gc.act),
                "hp_before": int(hp_before), "hp_after": int(hp_after),
                "hp_lost": int(hp_before - hp_after), "turns": int(turns), "won": bool(won),
            })
            if not won:
                break
            continue

        actions = gc.get_available_actions()
        if not actions:
            break
        chosen = _pick_out_of_combat(gc, actions, policy, rng)
        n = len(actions)
        if n > 1:
            real += 1
        else:
            forced += 1
        decisions.append({
            "floor": int(gc.floor_num), "act": int(gc.act),
            "screen": str(gc.screen_state).split(".")[-1],
            "action_type": _action_type_name(chosen, gc),
            "num_legal": n,
            "cur_hp": int(gc.cur_hp), "max_hp": int(gc.max_hp), "gold": int(gc.gold),
            "score_so_far": int(gc.get_final_score()),
        })
        gc.execute(chosen)

    final_score = int(gc.get_final_score())
    outcome = str(gc.outcome).split(".")[-1]
    return {
        "seed": seed,
        "outcome": outcome,
        "victory": outcome == "PLAYER_VICTORY",
        "final_floor": int(gc.floor_num),
        "final_act": int(gc.act),
        "final_hp": int(gc.cur_hp),
        "final_score": final_score,
        "n_out_of_combat_decisions": len(decisions),
        "n_real_decisions": real,
        "n_forced_decisions": forced,
        "n_battles": len(battles),
        "decision_type_counts": dict(Counter(d["action_type"] for d in decisions)),
        "real_decision_type_counts": dict(Counter(d["action_type"] for d in decisions if d["num_legal"] > 1)),
        "battles": battles,
        "decisions": decisions,
    }


def summarize(games):
    def col(key):
        return np.array([g[key] for g in games], dtype=float)

    n = len(games)
    print("\n" + "=" * 70)
    print(f"FULL-GAME STRUCTURE PROFILE  (n={n} games)")
    print("=" * 70)

    def stat(label, arr):
        print(f"  {label:<34} mean={arr.mean():7.2f}  median={np.median(arr):7.1f}  "
              f"min={arr.min():6.0f}  max={arr.max():6.0f}")

    print(f"\nOutcome: victory_rate={col('victory').mean():.3f}  "
          f"(reached-end games / total)")
    stat("final floor", col("final_floor"))
    stat("final act", col("final_act"))
    stat("final score", col("final_score"))
    stat("battles per game", col("n_battles"))
    stat("out-of-combat decisions/game", col("n_out_of_combat_decisions"))
    stat("  of which REAL (>1 legal)", col("n_real_decisions"))
    stat("  of which FORCED (1 legal)", col("n_forced_decisions"))

    total_decisions = int(col("n_out_of_combat_decisions").sum())
    total_real = int(col("n_real_decisions").sum())
    print(f"\nForced-decision fraction: {1 - total_real / max(total_decisions,1):.2%} "
          f"(states with no actual choice — zero policy learning signal)")

    # ---- Credit-assignment horizon ----
    # Total decision points (battles + real out-of-combat choices) between the
    # start and the single terminal score reward.
    horizon = col("n_battles") + col("n_real_decisions")
    stat("credit horizon (battles+real dec)", horizon)

    # ---- Decision-type mix across all games ----
    agg = Counter()
    agg_real = Counter()
    for g in games:
        agg.update(g["decision_type_counts"])
        agg_real.update(g["real_decision_type_counts"])
    print("\nOut-of-combat decision-type mix (all decisions | real choices only):")
    for t in sorted(agg, key=lambda k: -agg[k]):
        print(f"  {t:<18} total={agg[t]:5d}   real={agg_real.get(t,0):5d}")

    # ---- Battle cost ----
    all_battles = [b for g in games for b in g["battles"]]
    if all_battles:
        hp_lost = np.array([b["hp_lost"] for b in all_battles], dtype=float)
        turns = np.array([b["turns"] for b in all_battles], dtype=float)
        loss_rate = np.mean([not b["won"] for b in all_battles])
        print(f"\nBattle cost (n={len(all_battles)} battles):")
        print(f"  hp_lost   mean={hp_lost.mean():.2f}  median={np.median(hp_lost):.1f}  max={hp_lost.max():.0f}")
        print(f"  turns     mean={turns.mean():.2f}  median={np.median(turns):.1f}  max={turns.max():.0f}")
        print(f"  battle loss rate (this is where runs end): {loss_rate:.3f}")

    # ---- Reward-signal predictiveness (credit-assignment feasibility) ----
    # How well do mid-game features predict the final score? High correlation
    # => a bootstrapped/shaped value can carry signal back across the horizon;
    # low => the terminal score is effectively an isolated sparse reward.
    rows = []
    for g in games:
        for d in g["decisions"]:
            rows.append((d["floor"], d["cur_hp"], d["gold"], d["score_so_far"], g["final_score"]))
    if rows:
        arr = np.array(rows, dtype=float)
        final = arr[:, -1]
        print("\nCorrelation of mid-game feature with FINAL score "
              "(across all out-of-combat decision states):")
        for i, name in enumerate(["floor", "cur_hp", "gold", "score_so_far"]):
            feat = arr[:, i]
            if feat.std() > 0 and final.std() > 0:
                r = float(np.corrcoef(feat, final)[0, 1])
            else:
                r = float("nan")
            print(f"  corr(final_score, {name:<13}) = {r:+.3f}")
    print("=" * 70 + "\n")


def build_arg_parser():
    p = argparse.ArgumentParser(description="Profile full STS run structure (investigation)")
    p.add_argument("--num-games", type=int, default=30)
    p.add_argument("--battle-sims", type=int, default=500,
                   help="C++ BattleAgent simulations per battle action (teacher strength)")
    p.add_argument("--out-of-combat", choices=["random", "greedy"], default="random",
                   help="Baseline out-of-combat policy (no trained game policy exists yet). "
                        "'random' is a neutral structure probe; 'greedy' grabs rewards/rest to reach deeper floors.")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, default=Path("experiments/investigation/full_game_profile.json"))
    return p


def main():
    args = build_arg_parser().parse_args()
    rng = random.Random(args.seed)
    seed_rng = np.random.default_rng(args.seed)

    games = []
    t0 = time.time()
    for i in range(args.num_games):
        seed = int(seed_rng.integers(0, 2**31 - 1))
        try:
            g = profile_game(seed, args.battle_sims, args.out_of_combat, rng)
            games.append(g)
        except Exception as e:  # noqa: BLE001
            logger.warning(f"Game {i} (seed={seed}) failed: {e}")
        if (i + 1) % 5 == 0:
            elapsed = time.time() - t0
            logger.info(f"[{i+1}/{args.num_games}] {elapsed:.0f}s elapsed "
                        f"({(i+1)/elapsed:.2f} games/s)")

    if not games:
        logger.error("No games completed.")
        return

    summarize(games)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump({"config": vars(args), "games": games}, f, indent=2, default=str)
    logger.info(f"Wrote {len(games)} game profiles to {args.out}")


if __name__ == "__main__":
    main()
