"""The device test's scoring by its rule, and that the package holds what the program opens."""
import gzip
import importlib.util
import json
import pathlib
import re

import numpy as np
import pytest

APP = pathlib.Path(__file__).resolve().parents[1] / "apps/devicetest"
spec = importlib.util.spec_from_file_location("devicetest_report", APP / "report.py"); report = importlib.util.module_from_spec(spec); spec.loader.exec_module(report)
EXPECTED = json.loads((APP / "expected.json").read_text())


def result(tmp_path, change=None, **times):
    """A made-up result: 100 ms for DASH, 300 for LoMa, 150 for the others, with the desktop's match counts."""
    g = np.random.default_rng(1); f = tmp_path / "r.jsonl"; rows = [dict(device="made up", system="", library="", cores=[0], threads=1, pairs=20, heat=0, power="")]
    for round in (0, 1):
        for m, n in EXPECTED.items():
            t = times.get(m, 100 if m == report.OURS else 300 if m.startswith("LoMa") else 150)
            rows.append(dict(method=m, round=round, ms=(t * g.uniform(.95, 1.05, 20)).tolist(), matches=n, memory_mb=50, mhz=[1000] * 20))
    if change: change(rows)
    f.write_text("".join(json.dumps(r) + "\n" for r in rows)); return report.judge(*report.read(f), EXPECTED)


def test_both_sentences_may_be_said(tmp_path):
    r = result(tmp_path); assert r["K"] is True and r["L"] is True and not r["problems"]


@pytest.mark.parametrize("ms, may", [(230, True), (200, False), (150, False)])  # exactly twice is not enough: the lower end of the interval must reach 2
def test_twice_the_time_needs_the_whole_interval(tmp_path, ms, may): assert result(tmp_path, **{"LoMa nano": ms})["K"] is may


def test_a_faster_sift_forbids_the_second_sentence_only(tmp_path): r = result(tmp_path, SIFT=80); assert r["K"] is True and r["L"] is False


def test_a_less_accurate_rival_may_be_faster(tmp_path): assert result(tmp_path, **{"ORB 1000": 20})["K"] is True


def test_out_of_memory_is_reported_and_does_not_end_the_judgement(tmp_path):
    def change(rows):
        for r in rows:
            if r.get("method") == "LoMa micro": [r.pop(k) for k in ("ms", "matches", "mhz")]; r["error"] = "stopped by the system"
    r = result(tmp_path, change); assert r["failed"] == {"LoMa micro": "stopped by the system"} and r["K"] is True


@pytest.mark.parametrize("change, why", [
    (lambda rows: [r.update(ms=[1.3 * v for v in r["ms"]]) for r in rows if r.get("round") == 1 and r["method"] == report.OURS], "hot or busy"),
    (lambda rows: [r.update(matches=[int(.8 * v) for v in r["matches"]]) for r in rows if r.get("method") == "LoMa nano"], "of the desktop's matches"),
    (lambda rows: [rows.remove(r) for r in list(rows) if r.get("method") == "LoMa nano" and r["round"] == 1], "not run in full"),
    (lambda rows: [rows.remove(r) for r in list(rows) if r.get("method") == report.OURS and r["round"] == 1], "no two full rounds")])
def test_a_result_that_does_not_count_judges_nothing(tmp_path, change, why):
    r = result(tmp_path, change); assert any(why in p for p in r["problems"]) and r["K"] is None and r["L"] is None


def test_a_cut_off_file_can_be_read(tmp_path):
    f = tmp_path / "r.jsonl"; f.write_text('{"device":"x","pairs":2}\n{"method":"SIFT","round":0,"ms":[1,2]}\n{"method":"SIFT","rou'); assert len(report.read(f)[1]["SIFT"]) == 1


def test_the_package_holds_every_network_and_method():
    code, pack = (APP / "devicetest.cpp").read_text(), (APP / "pack.py").read_text(); packed = set(re.findall(r'"(\w+)"', re.search(r"MODELS = \((.*?)\)", pack)[1]))
    assert set(re.findall(r'"/(\w+)\.onnx"', code)) == packed
    methods = re.findall(r'"([^"]+)"', re.search(r"METHODS = \{(.*?)\};", code)[1]); assert set(methods) == set(EXPECTED) and set(report.AS_ACCURATE) < set(methods) and all(f'm == "{m}"' in code for m in methods)


def test_the_judged_rivals_are_those_at_least_as_accurate_as_dash():
    page = (APP.parents[1] / "experiments/embedded/README.md").read_text(encoding="utf8"); table = page[page.index("## Result"):page.index("## Changed")]
    score = {m[0]: (float(m[1]), float(m[2])) for m in re.findall(r"^\| ([^|*]+?) \| ([\d.]+) \| ([\d.]+) \|", table, re.M)}; ours = [float(x) for x in re.search(r"\| \*\*A, now the mode\*\* \| \*\*([\d.]+)\*\* \| \*\*([\d.]+)\*\*", page).groups()]
    assert {m for m, s in score.items() if s[0] >= ours[0] and s[1] >= ours[1] and not m.startswith("DASH")} == set(report.AS_ACCURATE)


@pytest.mark.parametrize("data, heading", [("pixel4-2026-12-30", "### Pixel 4"), ("arm-server-2026-12-30", "### ARM server")])
def test_a_device_result_is_written_down_as_it_was_measured(tmp_path, data, heading):
    f = tmp_path / "r.jsonl"; f.write_bytes(gzip.open(APP / f"results/{data}.jsonl.gz").read()); r = report.judge(*report.read(f), EXPECTED)
    page = (APP / "README.md").read_text(encoding="utf8").split(heading)[1].split("\n##")[0]
    assert r["K"] is True and r["L"] is True and not r["problems"]
    for row, m in {r"\*\*DASH, embedded\*\*": report.OURS, "the same, true turn of the camera given": report.OURS + ", rotation given", "DASH, one look": "DASH, one look", "ORB, 1000 points": "ORB 1000", "ORB, 8192 points": "ORB 8192", "SIFT": "SIFT", "XFeat quick": "XFeat quick",
                   r"XFeat \+ LighterGlue 1024": "XFeat + LighterGlue 1024", r"XFeat \+ LighterGlue 2048": "XFeat + LighterGlue 2048", "LoMa pico": "LoMa pico", "LoMa nano": "LoMa nano", "LoMa micro": "LoMa micro"}.items():
        cells = [c.strip(" *") for c in re.search(rf"^\| {row} \|(.*)\|$", page, re.M)[1].split("|")]; assert cells[0] == f"{r['ms'][m].mean():.0f} ms" and cells[2] == f"{r['memory'][m]:.0f} MB", m
        assert m == report.OURS or cells[1].split()[0] == f"{r['ratios'][m][0]:.1f}", m
