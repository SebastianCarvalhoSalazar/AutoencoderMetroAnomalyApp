"""Los recursos visuales del README existen, pesan poco y están todos enlazados (docs/REVISION_E2E.md, plan de recursos)."""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ASSETS = ROOT / "docs" / "assets" / "readme"
README = (ROOT / "README.md").read_text(encoding="utf-8")


def _linked():
    return set(re.findall(r'(?:\]\(|src=")(docs/assets/readme/[^)"\s]+)', README))


def test_every_linked_image_exists_and_is_small():
    links = _linked()
    assert len(links) >= 10
    for rel in links:
        f = ROOT / rel
        assert f.exists(), rel
        assert f.stat().st_size < 2_000_000, rel


def test_assets_total_size_and_no_orphans():
    files = {f"docs/assets/readme/{f.name}" for f in ASSETS.iterdir() if f.is_file()}
    assert sum((ROOT / f).stat().st_size for f in files) < 10_000_000
    assert files == _linked(), files ^ _linked()


def test_images_have_alt_text():
    for alt in re.findall(r"!\[([^\]]*)\]\(docs/assets/readme/", README):
        assert len(alt.strip()) >= 10
    for tag in re.findall(r'<img [^>]*docs/assets/readme/[^>]*>', README):
        assert re.search(r'alt="[^"]{10,}"', tag), tag
