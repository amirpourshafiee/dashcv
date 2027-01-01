"""python -m dash_colmap --database db.db --images photos/ [--pairs exhaustive|sequential|FILE] [--map OUT]"""
import argparse
import functools
import pathlib
import sys

from . import core


def main(argv=None):
    p = argparse.ArgumentParser(prog="dash_colmap", description="DASH features and matches for COLMAP")
    p.add_argument("--database", required=True, help="COLMAP database: made if it does not exist")
    p.add_argument("--images", required=True, help="folder of photos")
    p.add_argument("--pairs", default="exhaustive", help="exhaustive, sequential (video, flight lines), or a text file with two photo names per line")
    p.add_argument("--overlap", type=int, default=10, help="for sequential: how many following photos (default 10)")
    p.add_argument("--rotation", choices=["upright", "any"], default="upright", help="any: photos may be turned relative to each other, as in crossing flight lines (somewhat slower)")
    p.add_argument("--no-compass", action="store_true", help="with --rotation any: do not use the direction that drones note in their photos")
    p.add_argument("--thin", type=int, default=0, metavar="POINTS", help="hand over only the best matches, about this many points per photo, for faster mapping (try 1000). 0: all")
    p.add_argument("--max-size", type=int, default=1600, help="longer side of the photos while matching; 0: full size")
    p.add_argument("--max-keypoints", type=int, default=8192)
    p.add_argument("--fast", action="store_true", help="approximate matching")
    p.add_argument("--threads", type=int, default=0, help="0: all cores")
    p.add_argument("--single-camera", action="store_true", help="all photos come from one camera with one zoom setting")
    p.add_argument("--camera-model", default="SIMPLE_RADIAL")
    p.add_argument("--overwrite", action="store_true", help="replace keypoints and matches that the database holds")
    p.add_argument("--map", metavar="FOLDER", help="also run COLMAP's incremental mapping and write the models here")
    a = p.parse_args(argv)
    pairs = {"exhaustive": None, "sequential": functools.partial(core.sequential_pairs, overlap=a.overlap)}.get(a.pairs, functools.partial(core.read_pairs, a.pairs))

    def progress(done, total, what):
        print(f"\r{what}: {done}/{total}", end="\n" if done == total else "", file=sys.stderr, flush=True)

    try:
        r = core.run(a.database, a.images, pairs, rotation=a.rotation, max_size=a.max_size, camera_model=a.camera_model, single_camera=a.single_camera, overwrite=a.overwrite, progress=progress, max_keypoints=a.max_keypoints, fast=int(a.fast), threads=a.threads, compass=not a.no_compass, thin=a.thin)
    except (OSError, ValueError, RuntimeError) as e:
        print(f"dash_colmap: {e}", file=sys.stderr)
        return 1
    print(", ".join(f"{k.replace('_', ' ')} {v}" for k, v in r.items()))
    if a.map:
        import pycolmap

        out = pathlib.Path(a.map)
        out.mkdir(parents=True, exist_ok=True)
        models = pycolmap.incremental_mapping(a.database, a.images, out)
        for i, m in models.items():
            print(f"model {i}: {m.num_reg_images()} of {r['photos']} photos, {m.num_points3D()} points, error {m.compute_mean_reprojection_error():.2f} px")
        return 0 if models else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
