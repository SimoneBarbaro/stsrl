"""Unified policy+value network for Slay the Spire battles.

This is the single network class shared by both behavioral cloning
(`stsrl.imitation.behavioral_cloning`) and MCTS guidance
(`stsrl.mcts.alpha_zero_mcts.AlphaZeroMCTS`). Because both consume the *same*
class, a BC-trained checkpoint warm-starts MCTS via a plain ``load_state_dict``.

Design decisions (see the imitation-learning plan):
- ``forward`` returns raw **policy logits** and a scalar **value**. The legal
  action mask and the softmax are applied *externally* (masked cross-entropy in
  BC, masked softmax over legal actions in MCTS). Keeping the mask out of the
  module is what lets the same weights serve both consumers.
- The value head is ``tanh``-bounded to match the value-target range (roughly
  ``[-1, 1]``: ``-1`` on a loss, ``hp_preserved`` otherwise).
- The encoder is **pluggable** so the encoder A/B experiment can swap the
  feature extractor (``BattleEmbeddingModule`` vs. an attention encoder) without
  touching BC or MCTS. Any encoder must expose an integer ``embedding_size``
  attribute and map ``(batch, obs_dim) -> (batch, embedding_size)``.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from stsrl.models.game_embeddings import BattleEmbeddingModule


def masked_log_softmax(logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Log-softmax over legal actions only.

    Args:
        logits: ``(batch, num_actions)`` raw policy logits.
        mask: ``(batch, num_actions)`` boolean/0-1 tensor, True/1 where legal.

    Returns:
        ``(batch, num_actions)`` log-probabilities; illegal entries are ``-inf``.
    """
    mask = mask.to(dtype=torch.bool)
    neg_inf = torch.finfo(logits.dtype).min
    masked_logits = logits.masked_fill(~mask, neg_inf)
    return F.log_softmax(masked_logits, dim=-1)


def masked_softmax(logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Softmax over legal actions only; illegal entries are exactly 0."""
    return masked_log_softmax(logits, mask).exp()


class BattlePolicyValueNetwork(nn.Module):
    """Shared trunk with policy-logit and value heads.

    Args:
        num_actions: Size of the (global) battle action space.
        encoder: Optional feature extractor exposing ``embedding_size`` and a
            ``(batch, obs_dim) -> (batch, embedding_size)`` forward. Defaults to
            ``BattleEmbeddingModule`` (the simple-encoder A/B arm).
        hidden_size: Trunk / head width.
        num_trunk_layers: Number of shared trunk blocks.
        dropout: Dropout probability in trunk and heads.
        device: Device string; the module and inputs are moved here.
    """

    def __init__(
        self,
        num_actions: int,
        encoder: nn.Module = None,
        hidden_size: int = 256,
        num_trunk_layers: int = 2,
        dropout: float = 0.1,
        device: str = "cpu",
    ):
        super().__init__()
        self.num_actions = num_actions
        self._device = device

        self.encoder = encoder if encoder is not None else BattleEmbeddingModule()
        embedding_size = self.encoder.embedding_size

        trunk_layers = []
        in_features = embedding_size
        for _ in range(num_trunk_layers):
            trunk_layers.append(nn.Linear(in_features, hidden_size))
            trunk_layers.append(nn.LayerNorm(hidden_size))
            trunk_layers.append(nn.ReLU())
            trunk_layers.append(nn.Dropout(dropout))
            in_features = hidden_size
        self.trunk = nn.Sequential(*trunk_layers)

        self.policy_head = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, num_actions),
        )
        self.value_head = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, 1),
            nn.Tanh(),
        )

        self.to(device)

    @property
    def device(self) -> torch.device:
        return torch.device(self._device)

    def forward(self, state: torch.Tensor):
        """Return ``(logits, value)``.

        Args:
            state: ``(batch, obs_dim)`` normalized battle observation.

        Returns:
            logits: ``(batch, num_actions)`` raw policy logits (no softmax).
            value: ``(batch,)`` scalar value estimate in ``[-1, 1]``.
        """
        state = state.to(self._device)
        features = self.encoder(state)
        hidden = self.trunk(features)
        logits = self.policy_head(hidden)
        value = self.value_head(hidden).squeeze(-1)
        return logits, value

    @torch.no_grad()
    def act(self, state: torch.Tensor, mask: torch.Tensor, deterministic: bool = True) -> int:
        """Pick a single legal action for one state (used by eval / live play).

        Args:
            state: ``(obs_dim,)`` or ``(1, obs_dim)`` observation.
            mask: matching legal-action mask.
            deterministic: argmax over legal actions if True, else sample.
        """
        if state.dim() == 1:
            state = state.unsqueeze(0)
        if mask.dim() == 1:
            mask = mask.unsqueeze(0)
        logits, _ = self.forward(state)
        probs = masked_softmax(logits, mask.to(logits.device))
        if deterministic:
            return int(probs.argmax(dim=-1)[0].item())
        return int(torch.multinomial(probs, 1)[0].item())
