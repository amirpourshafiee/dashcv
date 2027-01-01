"""The phone app cannot be built here. This checks what would only fail on the phone: files it opens but does not carry."""
import pathlib, re
APP = pathlib.Path(__file__).resolve().parents[1] / "apps/speedtest"


def test_every_model_that_the_app_opens_is_packed():
    swift, runner, pack = ((APP / f).read_text() for f in ("App/Matchers.swift", "App/Runner.swift", "tools/pack.py"))
    packed = set(re.findall(r'"(\w+)"', re.search(r"for f in \((.*?)\)", pack)[1]))
    fixed = re.findall(r"XFeat\(\.lighterglue, points: (\d+), threads: 0, coreML: true\)", runner)
    assert fixed and {"xfeat", "nearest", "lighterglue"} | {f"lighterglue_{n}" for n in fixed} <= packed
    assert all(f'"{n}"' in swift or f'"{n}_' in swift for n in ("xfeat", "nearest", "lighterglue"))


def test_the_judged_method_is_the_one_in_the_app():
    assert "embedded: true, everything: false" in (APP / "App/Runner.swift").read_text() and "**DASH, views** (judged)" in (APP / "README.md").read_text()


def test_the_iphone_result_is_written_down_as_it_was_measured():
    import gzip, json
    r = json.load(gzip.open(APP / "results/iphone16-2026-12-28.json.gz")); ms = {m["name"]: m["ms"] for m in r["methods"]}
    dash = min(v for k, v in ms.items() if k.startswith("DASH, views")); glue = min(v for k, v in ms.items() if "LighterGlue" in k); quick = min(v for k, v in ms.items() if k.startswith("XFeat quick"))
    assert len(ms) == 17 and not any(m.get("error") for m in r["methods"]) and (round(dash), round(glue), round(quick)) == (81, 128, 111)
    assert dash > glue / 2 and dash <= quick and "**The rule fails" in (APP / "README.md").read_text()  # one condition failed, one met


def test_the_second_phone_test_is_written_down_as_it_was_scored():
    import json
    import numpy as np
    here = APP.parents[1] / "experiments/phone2"; rows = [json.loads(l) for l in open(here / "results/scores.jsonl")]

    def auc5(method, group):
        E = np.array([r["errors"] for r in rows if r["method"] == method and r["set"] == group]); assert len(E) == {"phone": 152, "hall": 116}[group]
        return max(100 * np.clip(1 - E[:, i] / 5, 0, None).mean() for i in range(4))  # the area under the curve without its trapezoids
    one, views, quick, glue = ({g: auc5(m, g) for g in ("phone", "hall")} for m in ("DASH, one look", "DASH, views", "XFeat quick", "XFeat + LighterGlue 1024"))
    assert all(one[g] >= glue[g] - 3 for g in one) and one["hall"] < quick["hall"]        # A: condition 2 holds, condition 3 fails
    assert views["phone"] > glue["phone"] + 8 and views["hall"] < glue["hall"]            # B fails in the hall
    assert "**A fails and B fails" in (here / "README.md").read_text()


def test_the_comparison_with_slim_loma_is_written_down_as_it_was_scored():
    import json
    import numpy as np
    here = APP.parents[1] / "experiments/phone2"; rows = [json.loads(l) for l in open(here / "results/scores.jsonl")]; ms = json.load(open(here / "results/times.json"))
    for group, n in (("phone", 152), ("hall", 116)):
        score = {}
        for m in ("DASH, views", "LoMa-B64, micro", "LoMa-B, full"):
            E = np.array([r["errors"] for r in rows if r["method"] == m and r["set"] == group]); assert len(E) == n
            score[m] = max(100 * np.clip(1 - E[:, i] / 5, 0, None).mean() for i in range(4))
        assert score["DASH, views"] < score["LoMa-B64, micro"] < score["LoMa-B, full"] and ms[group]["LoMa-B64, micro"] < 10 * ms[group]["DASH, views"]
    assert "**C fails." in (here / "README.md").read_text()


def test_loma_runs_in_the_app_with_the_settings_that_were_scored():
    score, swift, pack = ((APP.parents[1] / f).read_text() for f in ("experiments/phone2/score.py", "apps/speedtest/App/Matchers.swift", "apps/speedtest/tools/pack.py"))
    scored = {n: tuple(map(int, v)) for n, *v in re.findall(r'"LoMa-B64, (\w+)": \("LoMaB64", (\d+), (\d+), (\d+), (\d+)\)', score)}
    app = {n: tuple(map(int, v)) for n, *v in re.findall(r'LomaSetting\(name: "(\w+)", points: (\d+), layers: (\d+), find: (\d+), describe: (\d+)\)', swift)}
    assert len(app) == 5 and all(scored[n] == v for n, v in app.items()) and all(f"loma_match_{v[1]}" in pack for v in app.values())


def test_the_iphone_result_next_to_loma_is_written_down_as_it_was_measured():
    import gzip, json
    r = json.load(gzip.open(APP / "results/iphone16-loma-2026-12-28.json.gz")); ms = {m["name"]: m["ms"] for m in r["methods"]}; best = lambda name: min(v for k, v in ms.items() if k.startswith(name + ","))
    assert len(ms) == 24 and not any(m.get("error") for m in r["methods"])
    assert (round(best("DASH, views")), round(best("LoMa nano")), round(best("LoMa micro"))) == (92, 139, 324)
    assert best("DASH, views") > best("LoMa nano") / 2 and "**E fails" in (APP.parents[1] / "experiments/phone2/README.md").read_text()


def test_the_app_judges_dash_on_the_chip_in_two_rounds_of_opposite_order():
    r = (APP / "App/Runner.swift").read_text()
    assert '("DASH, embedded, graphics chip", { let d = try Dash(threads: 0, embedded: true, everything: false, chip: true)' in r and "for round in 0..<2" in r and "round == 0 ? open : open.reversed()" in r


def test_the_fair_iphone_result_is_written_down_as_it_was_measured():
    import gzip, json
    r = json.load(gzip.open(APP / "results/iphone16-chip-2026-12-28.json.gz")); ms = {m["name"]: m["ms"] for m in r["methods"]}
    assert len(ms) == 8 and not any(m.get("error") for m in r["methods"]) and r["heatAfter"] == "normal"
    assert all(abs(ms[k] - v) < 1 for k, v in {"DASH, views, graphics chip": 95.5, "DASH, views, all cores": 92.7, "LoMa nano, Core ML": 113.4}.items())
    assert ms["DASH, views, graphics chip"] > ms["LoMa nano, Core ML"] / 2 and "**F fails" in (APP.parents[1] / "experiments/phone2/README.md").read_text()
