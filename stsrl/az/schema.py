"""Tensor-layout contract between the C++ tokenizer/engine and the PyTorch model.

The C++ side is the source of truth for vocabulary sizes. Once the engine bindings
exist, `Schema.from_engine()` reads them from the compiled module, so Python never
hard-codes enum sizes. The defaults below match the shapes the tokenizer is
designed for, and are used by the tests and before the engine is built.

Batch layout (B = batch, T = max tokens, A = max actions):
  tok_type  int64 [B, T]     token type id; 0 = padding
  tok_cat   int64 [B, T, C]  categorical ids into one shared vocabulary; 0 = none/padding
  tok_num   float [B, T, F]  numeric features (already scaled to roughly [0, 1])
  act_kind  int64 [B, A]     action kind id; 0 = padding (no action)
  act_src   int64 [B, A]     index into the T tokens of the action's source, -1 = none
  act_tgt   int64 [B, A]     index into the T tokens of the action's target, -1 = none
  act_feat  float [B, A, G]  per-action numeric features
  head_id   int64 [B]        0 = manager (out of combat), 1 = worker (combat)
  floor     int64 [B]        current floor (1-based), used by the utility function

Token 0 of every state is the RUN token, by convention. The model uses it for the
summary vector.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

MANAGER = 0
WORKER = 1


@dataclass(frozen=True)
class Schema:
    n_token_types: int = 16       # includes padding type 0
    cat_vocab: int = 2048         # shared categorical vocab, includes 0 = none
    n_cat: int = 4                # categorical slots per token
    n_num: int = 32               # numeric features per token
    n_action_kinds: int = 32      # includes padding kind 0
    n_act_feat: int = 8           # numeric features per action
    num_floors: int = 51          # death-floor classes 1..num_floors, plus one WIN class
    hp_bins: int = 256            # current-floor end HP classification, HP capped at hp_bins-1

    @property
    def n_outcome(self) -> int:
        return self.num_floors + 1  # last class = WIN

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Schema":
        return cls(**d)

    @classmethod
    def from_engine(cls) -> "Schema":
        """Read vocab sizes from the compiled engine (available once the az bindings exist)."""
        from stsrl import slaythespire as sts  # noqa: WPS433 (runtime import on purpose)

        az = getattr(sts, "az", None)
        if az is None or not hasattr(az, "schema"):
            raise RuntimeError("slaythespire.az.schema() not available; rebuild the C++ module")
        return cls.from_dict(dict(az.schema()))
