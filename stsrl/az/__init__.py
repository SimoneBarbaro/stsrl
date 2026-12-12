"""AlphaZero rebuild: Gumbel MCTS (C++ engine) + token transformer + run-level utility.

See the rebuild plan for the overall design. Python modules here:
  schema   - tensor layout contract shared with the C++ tokenizer
  model    - shared-trunk transformer with manager/worker policy heads and utility heads
  utility  - run-level utility from value heads, and target construction helpers
"""
