"""Shared parsing + trajectory grouping for recorded battle logs.

Two log formats exist in ``resources/``:

- **Imitation logs** (``resources/imitation/battle_logs_A0.log``): one JSON object
  per line, ``{"state": <comm-mod state>, "action_idx": <int>, ...}``. These are
  the behavioral-cloning state/action pairs.
- **Battle-start logs** (``resources/record_battles/battle_logs_A0.log``): the raw
  CommunicationMod state per line, no action.

Both expose ``seed`` and ``floor`` at the top level and ``combat_state.turn``
inside. This module normalizes both into ``Record`` objects and groups a stream
of records into per-battle **trajectories**, so downstream code (the evaluation
harness and the BC value-target builder) shares one definition of "a battle".
"""
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)


@dataclass
class Record:
    """One recorded step: the comm-mod state plus optional executed action."""
    state: Dict          # raw CommunicationMod state dict
    action_idx: Optional[int]
    seed: Optional[int]
    floor: Optional[int]
    turn: Optional[int]
    current_hp: Optional[int]
    state_json: str      # json.dumps(state), what init_from_json consumes

    @property
    def is_combat(self) -> bool:
        return "combat_state" in self.state


def _to_record(entry: Dict) -> Optional[Record]:
    """Normalize one parsed JSON line (either log format) into a Record."""
    if "state" in entry and isinstance(entry["state"], dict):
        state = entry["state"]
        action_idx = entry.get("action_idx")
    elif "combat_state" in entry or "seed" in entry:
        state = entry
        action_idx = entry.get("action_idx")
    else:
        return None

    combat = state.get("combat_state") or {}
    return Record(
        state=state,
        action_idx=action_idx,
        seed=state.get("seed"),
        floor=state.get("floor"),
        turn=combat.get("turn"),
        current_hp=state.get("current_hp"),
        state_json=json.dumps(state),
    )


def load_records(log_file: Path) -> List[Record]:
    """Parse a log file (either format) into a flat, ordered list of Records."""
    records: List[Record] = []
    with open(log_file, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                entry = json.loads(line)
            except json.JSONDecodeError as e:
                logger.debug("Skipping unparseable line: %s", e)
                continue
            items = entry if isinstance(entry, list) else [entry]
            for item in items:
                rec = _to_record(item)
                if rec is not None:
                    records.append(rec)
    logger.info("Loaded %d records from %s", len(records), log_file)
    return records


def group_trajectories(records: List[Record]) -> List[List[Record]]:
    """Split an ordered record stream into per-battle trajectories.

    A new trajectory begins when the seed changes, the floor changes, or the
    turn counter resets to a lower value than the previous record — the three
    signals that a fresh battle has started. Only combat records are grouped;
    non-combat records are dropped.
    """
    trajectories: List[List[Record]] = []
    current: List[Record] = []
    prev: Optional[Record] = None

    for rec in records:
        if not rec.is_combat or rec.turn is None:
            continue
        new_battle = (
            prev is None
            or rec.seed != prev.seed
            or rec.floor != prev.floor
            or rec.turn < prev.turn
        )
        if new_battle and current:
            trajectories.append(current)
            current = []
        current.append(rec)
        prev = rec

    if current:
        trajectories.append(current)

    logger.info("Grouped %d records into %d battle trajectories",
                len(records), len(trajectories))
    return trajectories


def trajectory_value(trajectory: List[Record]) -> float:
    """Terminal battle value assigned to every state in the trajectory.

    Matches the canonical battle terminal reward in
    ``StsBattleEnvironment.compute_step_reward`` (battle_env.py): ``-1`` if the
    player died, otherwise HP preserved (``final_hp / starting_hp``). The
    max-HP bonus term there is zero within a single battle, so it is omitted.

    Continuous HP-preserved is used (not binary win/loss) because the scrum
    teacher wins nearly every battle, making a binary target near-constant and
    useless; "how much HP did this battle cost" is the informative signal.
    """
    start_hp = trajectory[0].current_hp
    final_hp = trajectory[-1].current_hp
    if not start_hp or start_hp <= 0:
        return 0.0
    if final_hp is None or final_hp <= 0:
        return -1.0
    return min(1.0, final_hp / start_hp)


def discounted_return_to_go(trajectory: List[Record], gamma: float = 0.98) -> List[float]:
    """Per-state value targets: the trajectory outcome discounted by distance
    to the end of the battle, one value per record (same order as input).

    A single constant ``trajectory_value()`` assigned to every state gives a
    battle with N recorded states only **one** independent value label no
    matter how many states it contains — with ~100 seeds that's only ~100
    distinct labels, and a network with `BattleEmbeddingModule`'s exact-identity
    card/relic encoding can trivially memorize "which battle is this" and
    reproduce that label instead of learning a generalizable value function
    (this is what caused the immediate value-loss overfitting: train value_loss
    collapsing 10x while val value_loss got worse from epoch 0 onward).

    Discounting by steps-to-go turns each trajectory into N genuinely distinct
    targets that also encode temporal position, forcing the network to learn
    "how close is this battle to being decided" rather than "which exact
    battle is this": target(t) = z * gamma^(T-t), so the terminal state's
    target is exactly z and earlier states are pulled toward 0 in proportion
    to how far they are from the outcome.
    """
    z = trajectory_value(trajectory)
    n = len(trajectory)
    return [z * (gamma ** (n - 1 - i)) for i in range(n)]
