"""python report.py RESULT.jsonl [--expected expected.json]     Judges a device's result by the rule in README.md."""
import json, pathlib, sys
import numpy as np
HERE = pathlib.Path(__file__).parent; OURS = "DASH, embedded"
AS_ACCURATE = ("LoMa nano", "LoMa micro")  # at least as high as DASH embedded on both sets of experiments/embedded


def read(path):
    """The first line, and for each method its rounds in order. A test that was cut short may end in half a line."""
    head, rounds = {}, {}
    for line in open(path, encoding="utf8"):
        try: r = json.loads(line)
        except json.JSONDecodeError: continue
        if "device" in r: head = r
        elif "method" in r: rounds.setdefault(r["method"], []).append(r)
        elif "end" in r: head["end"] = r
    return head, {m: sorted(r, key=lambda q: q["round"]) for m, r in rounds.items()}


def ratio(a, b, draws=5000):
    """How many times as long b takes as a: the ratio of the means over the pairs, with its 95% interval."""
    a, b = np.asarray(a), np.asarray(b); k = np.random.default_rng(0).integers(len(a), size=(draws, len(a))); r = b[k].mean(1) / a[k].mean(1)
    return b.mean() / a.mean(), *np.percentile(r, (2.5, 97.5))


def judge(head, rounds, expected):
    """Everything the report prints, as a dictionary."""
    failed = {m: next(r["error"] for r in v if "error" in r) for m, v in rounds.items() if any("error" in r for r in v)}
    good = {m: v for m, v in rounds.items() if m not in failed and len(v) == 2 and all(len(r["ms"]) == head["pairs"] for r in v)}
    ms = {m: np.mean([r["ms"] for r in v], 0) for m, v in good.items()}
    counts = {m: sum(v[0]["matches"]) / sum(expected[m]) for m, v in good.items() if len(expected.get(m, [])) == head["pairs"]}
    out = dict(failed=failed, ms=ms, counts=counts, memory={m: max(r["memory_mb"] for r in v) for m, v in good.items()}, problems=[], K=None, L=None, ratios={})
    if OURS not in good: out["problems"].append("DASH embedded has no two full rounds"); return out
    out["problems"] += [f"{m} finds {100 * c:.0f}% of the desktop's matches" for m, c in counts.items() if abs(c - 1) > .05] + [f"no desktop count for {m}" for m in good if m not in counts]
    a, b = (np.mean(r["ms"]) for r in good[OURS]); out["drift"] = b / a - 1
    if abs(out["drift"]) > .15: out["problems"].append(f"the second round of DASH took {100 * out['drift']:+.0f}%: hot or busy, run it again")
    out["ratios"] = {m: ratio(ms[OURS], t) for m, t in ms.items() if m != OURS}
    missing = [m for m in AS_ACCURATE if m not in good and m not in failed]
    if missing: out["problems"].append("not run in full: " + ", ".join(missing))
    if not out["problems"]:
        out["K"] = all(out["ratios"][m][1] >= 2 for m in AS_ACCURATE if m in good)
        out["L"] = bool(out["ratios"]["SIFT"][1] > 1) if "SIFT" in good else None
    return out


def main(path, expected=HERE / "expected.json"):
    head, rounds = read(path); r = judge(head, rounds, json.load(open(expected)))
    print(f"{head['device'] or 'unnamed device'} | {head['system']} | {head['library']}\ncores {head['cores']}, {head['threads']} threads, {head['pairs']} pairs | heat {head['heat']} to {head.get('end', {}).get('heat')} | power {head['power'] or 'not told'} to {head.get('end', {}).get('power') or 'not told'}\n")
    for m, v in rounds.items():
        if m in r["failed"]: print(f"  {m:32} {r['failed'][m]}"); continue
        if m not in r["ms"]: print(f"  {m:32} not finished"); continue
        q = r["ratios"].get(m); print(f"  {m:32} {r['ms'][m].mean():9.1f} ms   {r['memory'][m]:5.0f} MB   matches {100 * r['counts'].get(m, float('nan')):4.0f}%   clock {np.mean([x['mhz'] for x in v]):5.0f} MHz" + (f"   {q[0]:5.2f} times DASH embedded [{q[1]:.2f}, {q[2]:.2f}]" if q else ""))
    if "drift" in r: print(f"\nSecond round of DASH embedded against the first: {100 * r['drift']:+.1f}%")
    for p in r["problems"]: print("Does not count:", p)
    say = {True: "may be said", False: "may NOT be said", None: "not judged"}
    print("K, no matcher at least as accurate under twice the time:", say[r["K"]], "|", "did not run: " + ", ".join(m for m in AS_ACCURATE if m in r["failed"]) if any(m in r["failed"] for m in AS_ACCURATE) else "", "\nL, faster than SIFT and more accurate:", say[r["L"]])
    return r


if __name__ == "__main__": main(sys.argv[1], *([sys.argv[3]] if "--expected" in sys.argv else []))
