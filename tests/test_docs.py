"""Links between the documents lead somewhere, and the results page agrees with the files it comes from."""
import gzip
import json
import pathlib
import re

ROOT = pathlib.Path(__file__).resolve().parents[1]
PAGES = [ROOT / "README.md", *(ROOT / "docs").glob("*.md"), *(ROOT / "experiments").rglob("*.md"), *(ROOT / "apps").glob("*/README.md")]


def test_links_between_documents_exist():
    broken = [(str(p.relative_to(ROOT)), t) for p in PAGES for t in re.findall(r"\]\(([^)#\s]+)[^)]*\)", p.read_text(encoding="utf8")) if "://" not in t and not (p.parent / t).exists()]
    assert not broken


def test_the_writeup_has_the_measured_numbers():
    page = (ROOT / "docs/writeup.md").read_text(encoding="utf8")
    rows = [json.loads(x) for x in (ROOT / "benchmark/release/unseen.jsonl").read_text().splitlines()]

    def mean(setting, name):
        return 100 * sum(r["score"] for r in rows if r["setting"] == setting and r["set"] == name) / sum(r["setting"] == setting and r["set"] == name for r in rows)

    for label, setting in ((r"\*\*DASH\*\*, grow and saddles, 16384", "everything"), (r"\*\*DASH\*\*, embedded", "embedded"), (r"\*\*DASH\*\*", "default")):
        cells = [c.strip() for c in re.search(rf"^\| {label} \|(.*)\|$", page.split("### Hard benchmarks")[1], re.M)[1].split("|")][:2]
        assert [float(c) for c in cells] == [round(mean(setting, "HardMatch"), 1), round(mean(setting, "WxBS"), 1)], setting
    for run, rows in {"loma": {"DASH one look, processor": "DASH, one look, all cores"}, "chip": {'LoMa "nano", Core ML': "LoMa nano, Core ML", 'LoMa "micro", Core ML': "LoMa micro, Core ML", r"XFeat \+ LighterGlue 1024, Core ML": "XFeat + LighterGlue 1024, Core ML"}}.items():
        ms = {m["name"]: round(m["ms"]) for m in json.load(gzip.open(ROOT / f"apps/speedtest/results/iphone16-{run}-2026-12-28.json.gz"))["methods"]}
        for row, name in rows.items():
            assert re.search(rf"^\| {row} \| (\d+) ms", page, re.M)[1] == str(ms[name]), name


def test_the_embedded_result_is_the_measured_one():
    report = (ROOT / "experiments/embedded/results/report.txt").read_text(encoding="utf8")
    page, times = (ROOT / "experiments/embedded/README.md").read_text(encoding="utf8"), json.loads((ROOT / "experiments/embedded/results/times.json").read_text())
    for row, name in {r"\*\*DASH, embedded\*\*": "DASH, embedded", "DASH, `views`": "DASH, views", "SIFT": "SIFT", "ORB": "ORB", "LoMa pico": "LoMa-B64, pico", "LoMa nano": "LoMa-B64, nano", "LoMa micro": "LoMa-B64, micro"}.items():
        want = re.findall(rf"^\s*{re.escape(name)}\s+AUC@5\s+([\d.]+)", report, re.M) + [str(round(sum(times[name]) / len(times[name])))]
        cells = [c.strip(" *") for c in re.search(rf"^\| {row} \|(.*)\|$", page[page.index("## Result"):], re.M)[1].split("|")]
        assert [cells[0], cells[1], cells[2].split()[0]] == want, name
