"""Play a live Slay the Spire game (via CommunicationMod) with a trained
AlphaZero policy. Mirrors record_battles.py's GameCoordinator wiring, but
drives AlphaZeroMCTSAgent instead of the heuristic scrum agent.

Accepts either a self-play checkpoint (stsrl.trainer.self_play_trainer,
net_config under "net_config") or a BC checkpoint (stsrl.imitation.training,
net_config under "config") — auto-detected from the checkpoint's keys.

Usage:
    python -m stsrl.scripts.play_live_alpha_zero \
        --checkpoint experiments/self_play/run1/checkpoint_last_self_play_v1.pt \
        --num-simulations 500 --temperature 0.0
"""
import argparse
import logging
import os

from spirecomm.spire.character import PlayerClass

from stsrl.agents.alpha_zero_agent import AlphaZeroMCTSAgent, AlphaZeroSamplingAgent
from stsrl.controller.game_manager import GameCoordinator
from stsrl.imitation.training import TrainingConfig, build_network, load_checkpoint

dir_path = os.path.dirname(os.path.realpath(__file__))
logger = logging.getLogger(__name__)
logging.basicConfig(
    filename=os.path.join(dir_path, "../../logs", "play_live_alpha_zero.log"),
    level=logging.INFO, filemode="w",
)


def load_policy_network(checkpoint_path: str, device: str):
    """Load a BattlePolicyValueNetwork from either a self-play checkpoint
    (net_config key "net_config") or a BC checkpoint (net_config key
    "config") — the two training loops save under different keys."""
    ckpt = load_checkpoint(checkpoint_path, device)
    if "net_config" in ckpt:
        net_config = TrainingConfig(**ckpt["net_config"])
        source = "self-play"
    elif "config" in ckpt:
        net_config = TrainingConfig(**ckpt["config"])
        source = "BC"
    else:
        raise ValueError(f"Checkpoint {checkpoint_path} has neither 'net_config' nor 'config' key")

    net = build_network(net_config, num_actions=ckpt["num_actions"], device=device)
    net.load_state_dict(ckpt["model_state_dict"])
    net.eval()
    iteration_or_epoch = ckpt.get("iteration", ckpt.get("epoch", "?"))
    logger.info(f"Loaded {source} checkpoint from {checkpoint_path} (iteration/epoch={iteration_or_epoch})")
    return net


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        prog="PlayLiveAlphaZero",
        description="Runs a GameCoordinator that plays a live STS game with a trained AlphaZero policy.",
    )
    parser.add_argument("--checkpoint", required=True, type=str,
                        help="Path to a self-play or BC checkpoint (.pt)")
    parser.add_argument("--ascension", type=int, default=0)
    parser.add_argument("--num-simulations", type=int, default=500)
    parser.add_argument("--c-puct", type=float, default=1.25)
    parser.add_argument("--temperature", type=float, default=0.0,
                        help="0.0 = always the most-visited action (greedy, recommended for "
                             "watching the trained policy's actual best play). >0 samples "
                             "proportional to visit counts instead.")
    parser.add_argument("--no-batched-search", action="store_true")
    parser.add_argument("--mcts-batch-size", type=int, default=32)
    parser.add_argument("--hp-leaf-weight", type=float, default=0.0,
                        help="Deploy-time HP-aware leaf-value blend (0=off). Should match the "
                             "value validated via stratified_battle_eval / used during self-play "
                             "collection for this checkpoint, or live play won't reproduce those "
                             "measured win/HP numbers.")
    parser.add_argument("--leaf-rollout-sims", type=int, default=0,
                        help="cpp rollout budget to resolve non-terminal leaves before scoring "
                             "(0=off). Should match training/eval settings for this checkpoint.")
    parser.add_argument("--forced-playout-c", type=float, default=0.0,
                        help="Forced playouts + policy-target pruning at the search root (Wu 2019 "
                             "SS3.3; 0=off). Should match training/eval settings for this checkpoint.")
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--num-games", type=int, default=0,
                        help="Number of games to play in a row before stopping. Default 0 = loop "
                             "forever, starting a fresh game automatically whenever one ends.")
    parser.add_argument("--manual-out-of-combat", action="store_true",
                        help="Only automate battles. Map/shop/rewards/rest/event screens are left "
                             "to you — the agent sends CommunicationMod's no-op 'state' command "
                             "instead of acting, so you can play those screens by hand.")
    args = parser.parse_args()

    net = load_policy_network(args.checkpoint, device=args.device)

    agent_cls = AlphaZeroMCTSAgent if args.temperature <= 0.0 else AlphaZeroSamplingAgent
    agent = agent_cls(
        network=net,
        num_simulations=args.num_simulations,
        c_puct=args.c_puct,
        temperature=args.temperature,
        use_batched_search=not args.no_batched_search,
        mcts_batch_size=args.mcts_batch_size,
        manual_out_of_combat=args.manual_out_of_combat,
        hp_leaf_weight=args.hp_leaf_weight,
        leaf_rollout_sims=args.leaf_rollout_sims,
        forced_playout_c=args.forced_playout_c,
    )

    coordinator = GameCoordinator()
    coordinator.signal_ready()
    coordinator.register_command_error_callback(agent.handle_error)
    coordinator.register_state_change_callback(agent.get_next_action_in_game)

    games_played = 0
    while args.num_games == 0 or games_played < args.num_games:
        try:
            coordinator.play_one_game(PlayerClass.IRONCLAD, ascension_level=args.ascension)
        except Exception as e:
            logger.exception(e, exc_info=True)
        games_played += 1
        logger.info(f"Finished game {games_played}" + (f"/{args.num_games}" if args.num_games else ""))
