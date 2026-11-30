"""The agent quickstart must run cleanly (CI runs it as a subprocess)."""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_agent_quickstart_runs():
    script = ROOT / "examples" / "agent_quickstart.py"
    assert len(script.read_text().splitlines()) <= 15
    out = subprocess.run([sys.executable, str(script)], capture_output=True, text=True, timeout=300)
    assert out.returncode == 0, out.stderr
    assert "verdict:" in out.stdout
