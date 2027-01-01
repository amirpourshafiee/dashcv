"""python run_fairer_extra.py [disk]    Not part of the rule in fairer.md, added after its result. DASH with 16384 points, and OpenMVG's points written to memory instead of disk."""
import sys; disk = sys.argv[1:] == ["disk"]; sys.argv = [sys.argv[0], "none"]
from run_fairer import *
for i in range(2):
    for size in () if disk else SIZE:
        r, f, M = dash_run(size, 16384); what = f"DASH {size}, 16384"; log(kind="time", what=what, extra=True, **r)
        if i == 0:
            k = 5472 / size; K = {n: np.concatenate([(x.xy + .5) * k, x.keypoints["scale"][:, None] * k, 0 * x.xy[:, :1]], 1).astype(np.float32) for n, x in f.items()}; q = fill(W / f"fair-{what}.db", K, M); log(kind="matches", what=what, extra=True, points=round(np.mean([len(x) for x in K.values()])), pairs=q[0], matches=q[1])
        del f, M
    m = pathlib.Path("/dev/shm/m-fair"); shutil.rmtree(m, ignore_errors=True); m.mkdir(); d = SIZE[1600]; sh("SfMInit_ImageListing", "-i", d, "-o", m, "-f", FOCAL * 1600 / 5472); import resource; u = resource.getrusage(resource.RUSAGE_CHILDREN); t = sh("ComputeFeatures", "-i", m / "sfm_data.json", "-o", m, "-m", "SIFT", "-n", 2); v = resource.getrusage(resource.RUSAGE_CHILDREN)
    log(kind="disk", what="OpenMVG 1600, finding points, files in memory", extra=True, seconds=round(t, 1), processor_seconds=round(v.ru_utime - u.ru_utime, 1), system_seconds=round(v.ru_stime - u.ru_stime, 1)); shutil.rmtree(m)
