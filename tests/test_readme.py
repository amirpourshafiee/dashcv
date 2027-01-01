"""PyPI shows README.md as the project page, and relative links are broken there."""
import pathlib
import re

ROOT = pathlib.Path(__file__).resolve().parents[1]


def test_every_readme_link_is_absolute_and_points_at_a_file_that_exists():
    links = re.findall(r"\]\(([^)\s]+)\)|(?:src|href)=\"([^\"]+)\"", (ROOT / "README.md").read_text(encoding="utf8"))
    links = [a or b for a, b in links]
    assert links and all(link.startswith(("https://", "#")) for link in links), [l for l in links if not l.startswith(("https://", "#"))]
    for link in links:
        here = re.match(r"https://(?:github\.com/amirpourshafiee/dashcv/(?:blob|tree)/main|raw\.githubusercontent\.com/amirpourshafiee/dashcv/main)/([^#?]+)", link)
        assert not here or (ROOT / here[1]).exists(), link
