"""Runs the C++ engine-core tests (sts_lightspeed/apps/az-tests.cpp) and checks the Python bindings.

The C++ tests cover clone independence across act transitions, replay determinism, 24-thread vs
single-thread equality, determinization (no draw-order or RNG clairvoyance), chance detection, and
the floor bound.
"""

import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
EXE = REPO / "sts_lightspeed" / "build" / "az-tests.exe"


@pytest.mark.skipif(not EXE.exists(), reason="az-tests not built (run ninja in sts_lightspeed/build)")
def test_cpp_engine_core():
    proc = subprocess.run([str(EXE)], capture_output=True, text=True, timeout=600)
    failures = [line for line in proc.stdout.splitlines() if line.startswith("FAIL")]
    assert proc.returncode == 0, "C++ az-tests failed:\n" + "\n".join(failures) + "\n" + proc.stdout[-2000:]


FUZZ = REPO / "sts_lightspeed" / "build" / "az-fuzz.exe"


@pytest.mark.skipif(not FUZZ.exists(), reason="az-fuzz not built")
def test_cpp_search_transition_fuzz():
    """Random states + determinize + random canonical actions + forced steps: never an invalid action,
    never a battle left waiting for input after it was already decided."""
    proc = subprocess.run([str(FUZZ), "5000"], capture_output=True, text=True, timeout=900)
    assert proc.returncode == 0, proc.stdout[-3000:]


def test_python_bindings_run_state_and_determinize():
    sts = pytest.importorskip("stsrl.slaythespire")
    az = sts.az
    s = az.RunState.new_run(1234, 0)
    assert not s.is_terminal() and s.floor == 0
    c = s.copy()
    az.determinize(c, 7)
    assert c.floor == s.floor and c.cur_hp == s.cur_hp
    assert az.NUM_FLOORS == 55
