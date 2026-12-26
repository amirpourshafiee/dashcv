"""python benchmark/scores.py   Prints the accuracy table of the README from the pose error of every photo pair (eth3d_errors.json).

Each pair has three errors in degrees, one for each random order of the matches; the score is the mean over the three."""
import json
from pathlib import Path

import numpy as np


def auc(errors, limit=5.0):
    """Area under the curve of the share of pairs with an error below x, for x from 0 to `limit`, in percent."""
    e = np.sort(np.asarray(errors, float))
    k = np.searchsorted(e, limit)
    share = np.r_[0, np.arange(1, len(e) + 1) / len(e)][: k + 1]
    return 100 * getattr(np, "trapezoid", getattr(np, "trapz", None))(np.r_[share, share[-1]], np.r_[0, e[:k], limit]) / limit


def table(path=Path(__file__).with_name("eth3d_errors.json"), limit=5.0):
    data = json.loads(Path(path).read_text())["errors"]
    return {name: float(np.mean([auc(x, limit) for x in np.array(e).T])) for name, e in data.items()}


if __name__ == "__main__":
    t = [table(limit=x) for x in (5.0, 10.0, 20.0)]
    print(f"{'AUC at':30s}{'5':>7s}{'10':>7s}{'20 degrees':>12s}")
    for name in sorted(t[0], key=t[0].get, reverse=True):
        print(f"{name:30s}{t[0][name]:7.1f}{t[1][name]:7.1f}{t[2][name]:12.1f}")
