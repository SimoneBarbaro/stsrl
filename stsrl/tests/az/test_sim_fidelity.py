"""Runs the C++ simulator fidelity tests (shop restock prices, Designer event,
out-of-combat potion actions, gold rewards, Singing Bowl).

The executable is built by CMake (target ``sim-fidelity-tests``): run ``ninja`` in
``sts_lightspeed/build``.
"""
import subprocess
import sys
from pathlib import Path

import pytest

BUILD_DIR = Path(__file__).resolve().parents[3] / "sts_lightspeed" / "build"


def _find_exe() -> Path:
    for name in ("sim-fidelity-tests.exe", "sim-fidelity-tests"):
        p = BUILD_DIR / name
        if p.exists():
            return p
    return None


def test_sim_fidelity_cpp():
    exe = _find_exe()
    if exe is None:
        pytest.skip(f"sim-fidelity-tests not built in {BUILD_DIR} (run ninja there)")
    result = subprocess.run([str(exe)], capture_output=True, text=True, timeout=300)
    sys.stdout.write(result.stdout)
    failed = [line for line in result.stdout.splitlines() if line.startswith("FAIL")]
    assert result.returncode == 0, "sim-fidelity-tests failed:\n" + "\n".join(failed) + result.stderr
    assert "ALL PASSED" in result.stdout
