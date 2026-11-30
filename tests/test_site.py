"""Static checks on the Pages site in docs/."""
import re
from pathlib import Path

import pytest

DOCS = Path(__file__).resolve().parents[1] / "docs"
PAGES = sorted(DOCS.glob("*.html"))
REF = re.compile(r'\b(?:href|src)="([^"]+)"')


def test_pages_exist():
    names = {p.name for p in PAGES}
    for n in ("index", "results", "judging", "benchmarks", "api", "provenance", "cite",
              "quickstart", "example", "how-it-works"):
        assert f"{n}.html" in names


@pytest.mark.parametrize("page", PAGES, ids=lambda p: p.name)
def test_no_template_tokens(page):
    assert "{{" not in page.read_text(encoding="utf-8")


@pytest.mark.parametrize("page", PAGES, ids=lambda p: p.name)
def test_local_links_resolve(page):
    for ref in REF.findall(page.read_text(encoding="utf-8")):
        if re.match(r"^([a-z][a-z0-9+.-]*:|//|#)", ref, re.I):
            continue
        target = ref.split("#")[0].split("?")[0]
        assert target and (DOCS / target).exists(), f"{page.name}: {ref}"
