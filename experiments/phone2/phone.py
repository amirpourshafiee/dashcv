"""PHONE2=folder python phone.py RESULTS.json[.gz]     The app's file: times, and the accuracy of the matches that the phone found, by the score of this experiment."""
import sys, json, gzip, numpy as np, score as S
r = json.load((gzip.open if sys.argv[1].endswith("gz") else open)(sys.argv[1])); print({k: v for k, v in r.items() if k != "methods"}); g = np.random.default_rng(0); P = [p for p in S.P if p["set"] == "phone"]
base = np.array([p["ms"] for p in min((m for m in r["methods"] if m["name"].startswith("DASH, views")), key=lambda m: m["ms"])["pairs"]])
rounds = lambda m: "   rounds " + ", ".join(f"{v:.0f}" for v in np.median([p["rounds"] for p in m["pairs"]], 0)) if "rounds" in m["pairs"][0] else ""
for m in r["methods"]:
    t = np.array([p["ms"] for p in m["pairs"]])
    if m.get("error") or not len(t): print(m["name"], "FAILED", m.get("error")); continue
    E = np.array([S.errors(P[p["pair"]], *np.array(p["points"], float).reshape(-1, 2, 2).transpose(1, 0, 2)) for p in m["pairs"]]); b = [np.median(t[k]) / np.median(base[k]) for k in (g.integers(len(t), size=len(t)) for _ in range(2000))]
    print(f"{m['name']:36} {np.median(t):7.1f} ms   {np.median(t) / np.median(base):5.2f} times DASH, views [{np.percentile(b, 2.5):.2f}, {np.percentile(b, 97.5):.2f}]   first 5, last 5 pairs {t[:5].mean():.0f}, {t[-5:].mean():.0f}   AUC@5 {S.best(E):5.1f}{rounds(m)}   opened in {m['openMs'] / 1000:.1f} s")
