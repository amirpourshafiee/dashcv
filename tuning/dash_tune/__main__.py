"""python -m dash_tune --images photos/ --reference sparse/0 [--max-ms 100] [--out report]"""
import argparse
import json
import pathlib
import sys


def main(argv=None):
    p = argparse.ArgumentParser(prog="dash_tune", description="Finds DASH settings for your photos")
    p.add_argument("--images", required=True)
    p.add_argument("--reference", required=True, help="COLMAP model with trusted camera poses of the same photos")
    p.add_argument("--pairs", type=int, default=200, help="most pairs in each half")
    p.add_argument("--max-ms", type=float, help="time limit for matching one pair, on this machine")
    p.add_argument("--max-size", type=int, default=1600)
    p.add_argument("--threads", type=int, default=0)
    p.add_argument("--out", default="dash_tuning", help="writes OUT.md and OUT.json")
    a = p.parse_args(argv)
    try:
        from . import core  # needs pycolmap, which the plain install does not bring
    except ImportError:
        print("dash_tune: needs pycolmap: pip install 'dashcv[colmap]'", file=sys.stderr)
        return 1
    try:
        r = core.tune(a.images, a.reference, a.pairs, a.max_ms, a.max_size, a.threads)
    except (OSError, ValueError) as e:
        print(f"dash_tune: {e}", file=sys.stderr)
        return 1
    pathlib.Path(a.out + ".md").write_text(core.report(r))
    pathlib.Path(a.out + ".json").write_text(json.dumps(r, indent=1))
    print(f"\n{r['verdict']}\nSettings: {r['recommended']}\nReport: {a.out}.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
