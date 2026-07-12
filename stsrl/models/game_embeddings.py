"""Torch models for encoding a game state into a dense embedding"""
# TODO we should export the vector dimensions from the cpp library and use those here instead of hardcoded number for bettere mantainability
import torch
import torch.nn
from ray.rllib.core.models.base import Encoder, ENCODER_OUT
from ray.rllib.core.models.configs import ModelConfig
from ray.rllib.core.models.torch.base import TorchModel


class BattleEmbeddingModule(torch.nn.Module):
    def __init__(self, player_embedding_shape=4,
                 player_info_embedding_shape=2,
                 card_embedding_shape=32,
                 status_embedding_shape=16,
                 monster_embedding_shape=16,
                 relics_embedding_shape=16,
                 potions_embedding_shape=8,
                 ) -> None:
        super().__init__()
        self.player_embedding = torch.nn.Linear(9, player_embedding_shape, bias=False)
        self.player_info_embedding = torch.nn.Linear(8, player_info_embedding_shape, bias=False)
        self.status_embedding = torch.nn.Linear(3+86, status_embedding_shape, bias=False)
        self.card_embedding = torch.nn.Linear(370*2, card_embedding_shape, bias=False)
        self.relics_embedding = torch.nn.Linear(180, relics_embedding_shape, bias=False)
        self.potions_embedding = torch.nn.Linear(43, potions_embedding_shape, bias=False)
        self.monster_embedding = torch.nn.Linear(101, monster_embedding_shape, bias=False)
        self.embedding_models = torch.nn.ModuleList([
            self.player_embedding,
            self.player_info_embedding,
            self.status_embedding,
            self.card_embedding,
            self.card_embedding,
            self.card_embedding,
            self.card_embedding,
            self.card_embedding,
            self.card_embedding,
            self.card_embedding,
            self.card_embedding,
            self.card_embedding,
            self.card_embedding,
            self.card_embedding,
            self.card_embedding,
            self.card_embedding,
            self.potions_embedding,
            self.relics_embedding,
            self.monster_embedding,
            self.monster_embedding,
            self.monster_embedding,
            self.monster_embedding,
            self.monster_embedding,
        ])

        self.embedding_size = player_embedding_shape + player_info_embedding_shape + status_embedding_shape + card_embedding_shape * 13 + potions_embedding_shape + relics_embedding_shape + 5 * monster_embedding_shape

    def forward(self, battle: torch.Tensor):
        inputs = battle.split_with_sizes(
            [9, 8, 3+86, 370*2, 370*2, 370*2, 370*2, 370*2, 370*2, 370*2, 370*2, 370*2, 370*2, 370*2, 370*2, 370*2, 43, 180, 101, 101, 101, 101, 101], dim=-1)
        return torch.cat([self.embedding_models[i](inputs[i]) for i in range(len(inputs))], dim=-1)


# Split sizes matching NNInterface::encodeBattle (bindings-util.cpp): player,
# player_info, status, 13 card-sized segments (10 positional hand slots + draw/
# discard/exhaust pile count-bags), potions, relics, 5 monster slots.
BATTLE_SPLIT_SIZES = [9, 8, 3 + 86] + [370 * 2] * 13 + [43, 180] + [101] * 5
# Index ranges of the 13 card segments and 5 monster segments within that split.
_CARD_SEGMENT_RANGE = (3, 3 + 13)
_MONSTER_SEGMENT_RANGE = (3 + 13 + 2, 3 + 13 + 2 + 5)


class AttentionBattleEncoder(torch.nn.Module):
    """Token/attention encoder over the same `encodeBattle` observation.

    `BattleEmbeddingModule` concatenates independent, bias-free linear maps of
    each segment (hand slots, piles, monsters) with no interaction between
    them before the first nonlinearity — it cannot represent combos between
    specific hand cards or which card best answers a given monster's intent.
    This encoder instead treats the 10 hand slots + 3 pile bags (13 card
    tokens) and 5 monster slots as a token sequence, plus one pooled "global"
    token for scalar player/status/potion/relic features, and runs a shallow
    Transformer encoder over them so the network can attend across cards and
    monsters directly. Exposes the same `embedding_size` + forward contract as
    `BattleEmbeddingModule` so it drops into `BattlePolicyValueNetwork`
    unchanged (see the encoder A/B experiment in `run_encoder_ab_experiment.py`).
    """

    def __init__(self, token_dim: int = 64, num_heads: int = 4, num_layers: int = 2,
                dim_feedforward: int = 128, dropout: float = 0.1):
        super().__init__()
        self.token_dim = token_dim
        self.embedding_size = token_dim

        card_in = 370 * 2
        monster_in = 101
        global_in = 9 + 8 + (3 + 86) + 43 + 180  # player + player_info + status + potions + relics

        self.card_token = torch.nn.Linear(card_in, token_dim, bias=False)
        self.monster_token = torch.nn.Linear(monster_in, token_dim, bias=False)
        self.global_token = torch.nn.Sequential(
            torch.nn.Linear(global_in, token_dim),
            torch.nn.ReLU(),
        )

        num_card_segments = _CARD_SEGMENT_RANGE[1] - _CARD_SEGMENT_RANGE[0]
        num_monster_segments = _MONSTER_SEGMENT_RANGE[1] - _MONSTER_SEGMENT_RANGE[0]
        # +1 for the global token at position 0.
        self.position_embedding = torch.nn.Embedding(1 + num_card_segments + num_monster_segments, token_dim)

        encoder_layer = torch.nn.TransformerEncoderLayer(
            d_model=token_dim, nhead=num_heads, dim_feedforward=dim_feedforward,
            dropout=dropout, batch_first=True,
        )
        self.transformer = torch.nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

    def forward(self, battle: torch.Tensor) -> torch.Tensor:
        inputs = battle.split_with_sizes(BATTLE_SPLIT_SIZES, dim=-1)

        player, player_info, status = inputs[0], inputs[1], inputs[2]
        card_segments = inputs[_CARD_SEGMENT_RANGE[0]:_CARD_SEGMENT_RANGE[1]]
        potions, relics = inputs[_CARD_SEGMENT_RANGE[1]], inputs[_CARD_SEGMENT_RANGE[1] + 1]
        monster_segments = inputs[_MONSTER_SEGMENT_RANGE[0]:_MONSTER_SEGMENT_RANGE[1]]

        global_features = torch.cat([player, player_info, status, potions, relics], dim=-1)
        global_tok = self.global_token(global_features).unsqueeze(1)  # (batch, 1, token_dim)

        card_toks = torch.stack([self.card_token(seg) for seg in card_segments], dim=1)  # (batch, 13, token_dim)
        monster_toks = torch.stack([self.monster_token(seg) for seg in monster_segments], dim=1)  # (batch, 5, token_dim)

        tokens = torch.cat([global_tok, card_toks, monster_toks], dim=1)  # (batch, 19, token_dim)
        positions = torch.arange(tokens.shape[1], device=tokens.device)
        tokens = tokens + self.position_embedding(positions).unsqueeze(0)

        encoded = self.transformer(tokens)
        return encoded[:, 0, :]  # pooled output: the attended global/CLS token


class GameEmbeddingModule(torch.nn.Module):
    def __init__(self, player_embedding_shape=4,
                 boss_embedding_shape=2,
                 card_embedding_shape=32,
                 map_embedding_shape=32,
                 screen_embedding_shape=4,
                 event_embedding_shape=16,
                 relics_embedding_shape=16,
                 potions_embedding_shape=8,
                 prices_embedding_shape=4,
                 ) -> None:
        super().__init__()
        self.player_embedding = torch.nn.Linear(4, player_embedding_shape, bias=False)
        self.boss_embedding = torch.nn.Linear(10, boss_embedding_shape, bias=False)
        self.card_embedding = torch.nn.Linear(370*2, card_embedding_shape, bias=False)
        self.map_embedding = torch.nn.Linear(805, map_embedding_shape, bias=False)
        self.screen_embedding = torch.nn.Linear(9, screen_embedding_shape, bias=False)
        self.event_embedding = torch.nn.Linear(56, event_embedding_shape, bias=False)
        self.relics_embedding = torch.nn.Linear(180, relics_embedding_shape, bias=False)
        self.potions_embedding = torch.nn.Linear(43, potions_embedding_shape, bias=False)
        self.prices_embedding = torch.nn.Linear(15, prices_embedding_shape, bias=False)
        self.embedding_models = torch.nn.ModuleList([
            self.player_embedding,
            self.boss_embedding,
            self.card_embedding,
            self.potions_embedding,
            self.relics_embedding,
            self.map_embedding,
            self.screen_embedding,
            self.event_embedding,
            self.relics_embedding,
            self.card_embedding,
            self.card_embedding,
            self.card_embedding,
            self.card_embedding,
            self.card_embedding,
            self.potions_embedding,
            self.prices_embedding,
        ])
        self.embedding_size = player_embedding_shape + boss_embedding_shape + card_embedding_shape * 6 + 2*potions_embedding_shape + 2*relics_embedding_shape + map_embedding_shape + prices_embedding_shape + event_embedding_shape + screen_embedding_shape

    def forward(self, game: torch.Tensor):
        inputs = game.split_with_sizes(
            [4, 10, 370 * 2, 43, 180, 805, 9, 56, 180, 370 * 2, 370 * 2, 370 * 2, 370 * 2, 370 * 2, 43, 15], dim=-1)
        return torch.cat([self.embedding_models[i](inputs[i]) for i in range(len(inputs))], dim=-1)


class StsEmbeddingModuleEncoderConfig(ModelConfig):
    output_dims = (256,)
    freeze = False

    def __init__(self, encode_battle=False, output_dim=256, num_layers=1):
        super().__init__()
        self.encode_battle = encode_battle
        self.output_dims = (output_dim,)
        self.num_layers = num_layers

    def build(self, framework):
        assert framework == "torch", "Unsupported framework `{}`!".format(framework)
        return StsEmbeddingModuleEncoder(self)


class StsEmbeddingModuleEncoder(TorchModel, Encoder):
    def __init__(self, config: StsEmbeddingModuleEncoderConfig):
        TorchModel.__init__(self, config)
        Encoder.__init__(self, config)
        if config.encode_battle:
            embedding = BattleEmbeddingModule()
        else:
            embedding = GameEmbeddingModule()
        self.net = torch.nn.Sequential(
            embedding,
            torch.nn.ReLU(),
        )
        self.net.append(
            torch.nn.Linear(embedding.embedding_size, config.output_dims[0]))
        self.net.append(
            torch.nn.ReLU())
        for l in range(1, config.num_layers):
            self.net.append(
                torch.nn.Linear(config.output_dims[0], config.output_dims[0]))
            self.net.append(
                torch.nn.ReLU())

    def _forward(self, input_dict: dict, **kwargs) -> dict:
        return {ENCODER_OUT: (self.net(input_dict["obs"]))}