"""The experiment in experiments/colmap_accurate: the arithmetic is right, even though it did not help on a real flight."""
import pathlib
import sys

import numpy as np
import pytest

pytest.importorskip("scipy")
sys.path.insert(0, str(pathlib.Path(__file__).parents[1] / "experiments" / "colmap_accurate"))
import combine


def test_join_gives_shared_points_one_number():
    k = {"a": np.array([[10.0, 10], [50, 50]]), "b": np.array([[20.0, 20]]), "c": np.array([[30.0, 30]])}
    m = {("a", "b"): (np.array([[0, 0], [1, -1]]), np.array([[10.0, 10], [50, 50]]), np.array([[20.0, 20], [70, 70]])),
         ("b", "c"): (np.array([[-1, 0], [-1, -1]]), np.array([[70.2, 70.1], [20.3, 20.2]]), np.array([[30.0, 30], [90, 90]]))}
    out, j = combine.join(k, list(m), m)
    assert len(out["b"]) == 2 and len(out["c"]) == 2 and len(out["a"]) == 2
    assert j["a", "b"][1].tolist() == [0, 1] and j["b", "c"][0].tolist() == [1, 0]  # the new point is shared; a point on a keypoint becomes that keypoint


def test_adjust_finds_the_true_places():
    rng = np.random.default_rng(0)
    world, names = rng.uniform(50, 950, (400, 2)), "abcde"
    maps = {p: (np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]]) * s, rng.uniform(0, 100, 2)) for p, t, s in zip(names, (0, 0.3, 1.5, 3.0, -0.7), (1, 0.8, 1.2, 1, 0.9))}
    true = {p: world @ A.T + t for p, (A, t) in maps.items()}
    seen = {p: x + rng.normal(0, 0.4, x.shape) for p, x in true.items()}
    joined, n = {}, np.arange(400)
    for i, p in enumerate(names):
        for q in names[i + 1 :]:
            A = maps[q][0] @ np.linalg.inv(maps[p][0])
            y = true[q] + (seen[p] - true[p]) @ A.T + rng.normal(0, 0.03, world.shape)  # what growing measures: where q shows p's own keypoint
            y[:8] += 5  # a few wrong ones
            joined[p, q] = (n, n, seen[p], y)
    new, _ = combine.adjust(seen, joined)

    def disagreement(k):  # between photos: a shift shared by all of them is harmless
        back = np.array([(k[p] - t) @ np.linalg.inv(A).T for p, (A, t) in maps.items()])[:, 8:]
        return np.sqrt(((back - back.mean(0)) ** 2).mean())

    assert disagreement(new) < 0.2 * disagreement(seen)
