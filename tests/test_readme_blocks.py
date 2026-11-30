"""Every ```python block in README.md must run (blocks share one namespace, in order)."""
import re
from pathlib import Path

import pytest

README = Path(__file__).resolve().parents[1] / "README.md"
BLOCKS = re.findall(r"```python\n(.*?)```", README.read_text(encoding="utf-8"), flags=re.S)


def test_readme_has_python_blocks():
    assert len(BLOCKS) >= 3


def test_readme_blocks_run():
    pytest.importorskip("numba")  # the quickstart uses the fast sign-flip kernel
    ns = {}
    for i, code in enumerate(BLOCKS):
        try:
            exec(compile(code, f"README.md[block {i}]", "exec"), ns)
        except Exception as e:  # pragma: no cover - failure path
            raise AssertionError(f"README python block {i} failed: {e!r}\n{code}") from e
