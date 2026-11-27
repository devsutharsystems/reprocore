import json
import os
import subprocess
import sys
from pathlib import Path


def test_synthetic_smoke_module_without_pythonpath():
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    result = subprocess.run(
        [sys.executable, "-m", "reprocore.smoke_fixed_subspace"],
        cwd=Path(__file__).resolve().parents[1],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(result.stdout) == {
        "device": "cpu",
        "optimizer_state_bytes": 52,
        "status": "ok",
        "updates": 1,
    }
