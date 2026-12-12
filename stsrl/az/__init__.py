"""AlphaZero rebuild: Gumbel MCTS (C++ engine) + token transformer + run-level utility.

See the rebuild plan for the overall design. Python modules here:
  schema   - tensor layout contract shared with the C++ tokenizer
  model    - shared-trunk transformer with manager/worker policy heads and utility heads
  utility  - run-level utility from value heads, and target construction helpers
"""

import os

# The stsrl conda env ships two OpenMP runtimes (torch's and MKL's libiomp5md.dll). A process that
# uses both torch CPU ops and multithreaded numpy/MKL aborts with "OMP: Error #15". numpy here has
# no need for MKL threads, so use sequential MKL (must be set before numpy/MKL loads; the run
# launcher also sets it in the child environment).
os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")
