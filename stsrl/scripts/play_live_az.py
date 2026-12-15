"""Play the real game (CommunicationMod) with a trained AlphaZero run.

    python stsrl/scripts/play_live_az.py --run runs/az/a0_v1 --budget 256 --num-games 1

Set this as the CommunicationMod `command` (config.properties), e.g.
    C:/Users/simo9/.conda/envs/stsrl/python.exe C:/Users/simo9/projects/stsrl/stsrl/scripts/play_live_az.py
        --run C:/Users/simo9/projects/stsrl/runs/az/a0_v1 --budget 256 --num-games 1

Logs: logs/live_az/play_live_az.log (text), decisions_*.jsonl (every decision, divergences, fallbacks) and
fallback_states_*.jsonl (raw states the mirror could not represent, usable as test fixtures).
"""

import argparse
import logging
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.realpath(__file__)), "..", ".."))

from spirecomm.spire.character import PlayerClass  # noqa: E402

from stsrl.az.config import RunDir  # noqa: E402
from stsrl.az.live_agent import AzLiveAgent  # noqa: E402
from stsrl.az.live_search import LiveSearcher  # noqa: E402
from stsrl.controller.game_manager import GameCoordinator  # noqa: E402

root = os.path.join(os.path.dirname(os.path.realpath(__file__)), "..", "..")
log_dir = os.path.join(root, "logs", "live_az")
os.makedirs(log_dir, exist_ok=True)
logging.basicConfig(filename=os.path.join(log_dir, "play_live_az.log"), level=logging.INFO, filemode="w",
                    format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)


def main():
    p = argparse.ArgumentParser()
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--run", help="run directory; uses <run>/weights/latest.pt")
    g.add_argument("--weights", help="weights file")
    p.add_argument("--budget", type=int, default=256, help="simulations per decision")
    p.add_argument("--ascension", type=int, default=0)
    p.add_argument("--num-games", type=int, default=1, help="0 = loop forever")
    p.add_argument("--device", default=None)
    p.add_argument("--no-ooc", action="store_true",
                   help="only search combat; map/rest/shop/rewards go to the heuristic SimpleAgent")
    args = p.parse_args()

    weights = args.weights or str(RunDir(args.run).weights / "latest.pt")
    searcher = LiveSearcher(weights, budget=args.budget, device=args.device)
    agent = AzLiveAgent(searcher, log_dir=log_dir, search_ooc=not args.no_ooc)

    coordinator = GameCoordinator()
    coordinator.signal_ready()
    coordinator.register_command_error_callback(agent.handle_error)
    coordinator.register_state_change_callback(agent.get_next_action_in_game)

    played = 0
    while args.num_games == 0 or played < args.num_games:
        try:
            coordinator.play_one_game(PlayerClass.IRONCLAD, ascension_level=args.ascension)
        except Exception as e:
            logger.exception(e, exc_info=True)
        played += 1
        logger.info(f"Finished game {played}; fallbacks so far: {agent.fallbacks}")


if __name__ == "__main__":
    main()
