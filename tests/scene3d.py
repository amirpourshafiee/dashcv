"""A made-up 3D scene with exact camera poses: a textured floor and two walls, seen by cameras that move past them. No photo files to license."""
import numpy as np

W, H, F = 640, 480, 560.0
# point on the plane, its two unit axes, its half sizes
PLANES = [((0, 1.5, 6), (1, 0, 0), (0, 0, 1), (9, 7)), ((0, -1, 11), (1, 0, 0), (0, 1, 0), (9, 4)), ((-4, -1, 7), (0.35, 0, 0.9367), (0, 1, 0), (4, 3))]
PX = 90.0  # texture pixels per unit


def texture(w, h, rng):
    t = np.full((h, w), 128.0)
    for _ in range(int(w * h / 260)):
        x, y, a, th = rng.uniform(0, w), rng.uniform(0, h), 2 + 40 * rng.random() ** 4, rng.uniform(0, np.pi)
        b = a * rng.uniform(0.35, 1)
        x0, x1, y0, y1 = int(max(0, x - a - 2)), int(min(w, x + a + 3)), int(max(0, y - a - 2)), int(min(h, y + a + 3))
        v, u = np.mgrid[y0:y1, x0:x1]
        p, q = (u - x) * np.cos(th) + (v - y) * np.sin(th), (v - y) * np.cos(th) - (u - x) * np.sin(th)
        m = np.clip((1 - np.sqrt((p / a) ** 2 + (q / b) ** 2)) * b + 0.5, 0, 1)
        t[y0:y1, x0:x1] += m * (rng.uniform(20, 235) - t[y0:y1, x0:x1])
    return t


def pose(c, yaw, roll=0.0):
    cy, sy, cr, sr = np.cos(yaw), np.sin(yaw), np.cos(roll), np.sin(roll)
    R = np.array([[cr, -sr, 0], [sr, cr, 0], [0, 0, 1]]) @ np.array([[cy, 0, -sy], [0, 1, 0], [sy, 0, cy]])
    return R, -R @ np.asarray(c, float)


def render(R, t, tex, rng):
    v, u = np.mgrid[0:H, 0:W]
    d = np.stack([(u + 0.5 - W / 2) / F, (v + 0.5 - H / 2) / F, np.ones_like(u, float)], -1) @ R  # rays in the world
    c = -R.T @ t
    near, out = np.full((H, W), np.inf), np.full((H, W), 40.0)
    for (p, a, b, s), T in zip(PLANES, tex):
        p, a, b = (np.asarray(x, float) for x in (p, a, b))
        n = np.cross(a, b)
        with np.errstate(divide="ignore", invalid="ignore"):
            z = ((p - c) @ n) / (d @ n)
        q = c + d * z[..., None] - p
        x, y = q @ a, q @ b
        ok = (z > 0.1) & (z < near) & (abs(x) < s[0] - 0.05) & (abs(y) < s[1] - 0.05)
        x, y = (x[ok] + s[0]) * PX, (y[ok] + s[1]) * PX
        i, j = x.astype(int), y.astype(int)
        f, g = x - i, y - j
        out[ok] = (T[j, i] * (1 - f) + T[j, i + 1] * f) * (1 - g) + (T[j + 1, i] * (1 - f) + T[j + 1, i + 1] * f) * g
        near[ok] = z[ok]
    return np.clip(out + rng.normal(0, 2, out.shape) + 0.5, 0, 255).astype(np.uint8)


def build(folder, n=8, step=0.45, roll=None, seed=0):
    """Writes n photos into folder and returns the exact model of them as a pycolmap.Reconstruction."""
    import pycolmap  # here, so that the binding tests can use texture() without it

    rng = np.random.default_rng(seed)
    tex = [texture(int(2 * s[0] * PX) + 2, int(2 * s[1] * PX) + 2, rng) for _, _, _, s in PLANES]
    P = np.concatenate([np.asarray(p) + rng.uniform(-s[0], s[0], (900, 1)) * np.asarray(a) + rng.uniform(-s[1], s[1], (900, 1)) * np.asarray(b) for p, a, b, s in PLANES])
    ref = pycolmap.Reconstruction()
    cam = pycolmap.Camera(model="PINHOLE", width=W, height=H, params=[F, F, W / 2, H / 2], camera_id=1)
    ref.add_camera_with_trivial_rig(cam)
    seen = {}
    for i in range(n):
        x = (i - (n - 1) / 2) * step
        R, t = pose((x, 0.3 * np.sin(i), 0.4 * np.cos(1.7 * i)), -0.06 * x + 0.05 * np.sin(2.3 * i), roll[i] if roll else 0.0)
        name = f"photo_{i:03d}.png"
        pycolmap.Bitmap.from_array(render(R, t, tex, rng)).write(folder / name)
        q = P @ R.T + t
        uv = q[:, :2] / q[:, 2:] * F + [W / 2, H / 2]
        k = np.nonzero((q[:, 2] > 0.1) & (uv > 0).all(1) & (uv < [W, H]).all(1) & (rng.random(len(P)) < 0.5))[0]  # a real detector misses about half
        for j, m in enumerate(k):
            seen.setdefault(m, []).append((i + 1, j))
        im = pycolmap.Image(name=name, camera_id=1, image_id=i + 1, points2D=pycolmap.Point2DList([pycolmap.Point2D(uv[m]) for m in k]))
        ref.add_image_with_trivial_frame(im, pycolmap.Rigid3d(pycolmap.Rotation3d(R), t))
    for m, obs in seen.items():
        if len(obs) > 1:
            track = pycolmap.Track()
            for a, b in obs:
                track.add_element(a, b)
            ref.add_point3D(P[m], track)
    return ref
