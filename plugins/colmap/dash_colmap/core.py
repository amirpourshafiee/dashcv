"""Fills a COLMAP database with DASH keypoints and matches, and has COLMAP verify them. Mapping then goes on as usual, in the program or in Python."""
import collections
import itertools
import os
import pathlib
import tempfile
from concurrent.futures import ThreadPoolExecutor

import numpy as np
try:
    import pycolmap
except ImportError:
    raise SystemExit("the COLMAP plugin needs pycolmap: pip install 'dashcv[colmap]'")

try:
    from PIL import Image
except ImportError:
    Image = None

import dashcv

from . import headings, importing, tracks


def exhaustive_pairs(names):
    return list(itertools.combinations(sorted(names), 2))


def sequential_pairs(names, overlap=10, quadratic=True):
    """Each photo with the next `overlap` ones in name order and, with quadratic, those 2, 4, 8, ... further on, as COLMAP's sequential matcher does."""
    names = sorted(names)
    steps = sorted({*range(1, overlap + 1), *([2**i for i in range(overlap)] if quadratic else [])})
    return [(names[i], names[i + s]) for i in range(len(names)) for s in steps if i + s < len(names)]


def read_pairs(path, names):
    """Lines of two photo names, separated by a space. Names may hold spaces themselves."""
    known, out = set(names), []
    for n, line in enumerate(pathlib.Path(path).read_text().splitlines(), 1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        hits = [(line[:i], line[i + 1:]) for i, c in enumerate(line) if c == " " and line[:i] in known and line[i + 1:] in known]
        if len(hits) != 1:
            raise ValueError(f"{path}, line {n}: expected two photo names from the database, got {line!r}")
        if hits[0][0] != hits[0][1]:
            out.append(hits[0])
    return out


def read_gray(path, max_size):
    """The photo as COLMAP reads it (no turning by its EXIF note), and how much smaller than the original it is on each axis."""
    quick = _read_jpeg(path, max_size)
    if quick is not None:
        return quick
    b = pycolmap.Bitmap.read(path, as_rgb=False)
    if b is None:
        raise ValueError(f"cannot read {path}")
    w, h = b.width, b.height
    if max_size and max(w, h) > max_size:
        s = max_size / max(w, h)
        a = shrink(np.asarray(b.to_array()).reshape(h, w), max(1, round(w * s)), max(1, round(h * s)))
    else:
        a = np.asarray(b.to_array()).reshape(h, w).astype(np.uint8)
    return a, (w / a.shape[1], h / a.shape[0])


def _read_jpeg(path, max_size):
    """A large JPEG at 1600 pixels or so, about five times faster than reading all of it: its decoder can leave out what a half or quarter size does not
    need. Grey is the JPEG's own brightness, which weighs colours a little differently from COLMAP. That does not change how well photos match. (MPO: a JPEG
    with a preview behind it, as drones write.) None: not a JPEG, not large enough, or Pillow is missing."""
    if Image is None or not max_size or pathlib.Path(path).suffix.lower() not in (".jpg", ".jpeg"):
        return None
    try:
        with Image.open(path) as im:
            w, h = im.size
            if im.format not in ("JPEG", "MPO") or im.mode not in ("RGB", "L") or max(w, h) < 2 * max_size or w % 2 or h % 2:
                return None
            s = max_size / max(w, h)
            size = max(1, round(w * s)), max(1, round(h * s))
            half = 2 if max(w, h) < 4 * max_size or w % 4 or h % 4 else 4
            im.draft("L", (w // half, h // half))
            if im.mode != "L" or im.size != (w // half, h // half):
                return None
            a = shrink(np.asarray(im), *size)
    except OSError:
        return None  # COLMAP's reader says what is wrong
    return a, (w / a.shape[1], h / a.shape[0])


def shrink(a, w, h):
    """The photo at a smaller size, with COLMAP's filter (a triangle as wide as two new pixels), five times faster because photos of more than twice the
    size are halved first. The filter matters: a sharper one gives 5% fewer matches."""
    while a.shape[0] >= 2 * h and a.shape[1] >= 2 * w and not a.shape[0] % 2 and not a.shape[1] % 2:
        a = (a[::2, ::2].astype(np.float32) + a[1::2, ::2] + a[::2, 1::2] + a[1::2, 1::2]) / 4
    for size in (h, w):  # rows, then columns
        n = len(a)
        f = n / size
        centre = (np.arange(size) + 0.5) * f - 0.5
        i = np.ceil(centre - f).astype(int)[:, None] + np.arange(int(2 * f) + 1)
        weight = np.maximum(0, 1 - np.abs(i - centre[:, None]) / f)
        weight = (weight / weight.sum(1, keepdims=True)).astype(np.float32)
        i = np.clip(i, 0, n - 1)
        out = np.zeros((size, a.shape[1]), np.float32)
        for k in range(i.shape[1]):
            out += a[i[:, k]] * weight[:, k, None]
        a = out.T
    return (a + 0.5).clip(0, 255).astype(np.uint8)


def to_colmap(xy, scale):
    """COLMAP puts the centre of the first pixel at (0.5, 0.5), DASH at (0, 0)."""
    return ((xy + 0.5) * np.asarray(scale)).astype(np.float32)


class _Photos:
    """photos[name] -> gray photo. Keeps the ones used last, up to `room` bytes: at 1600 pixels about 1200 photos."""

    def __init__(self, folder, max_size, room=2 << 30):
        self.folder, self.max_size, self.room = pathlib.Path(folder), max_size, room
        self.have, self.scale, self.bytes = collections.OrderedDict(), {}, 0

    def __getitem__(self, name):
        if name not in self.have:
            self.have[name], self.scale[name] = read_gray(self.folder / name, self.max_size)
            self.bytes += self.have[name].nbytes
            while self.bytes > self.room and len(self.have) > 2:
                self.bytes -= self.have.popitem(last=False)[1].nbytes
        self.have.move_to_end(name)
        return self.have[name]

    def ahead(self, names, threads):
        """Reads photos on several cores before they are needed, as many as there is room for."""
        if not names:
            return
        n = max(1, self.room // max(1, self[names[0]].nbytes) - 1)
        with ThreadPoolExecutor(threads or os.cpu_count() or 1) as pool:
            for name, (a, scale) in zip(names[1:n], pool.map(lambda x: read_gray(self.folder / x, self.max_size), names[1:n])):
                if name not in self.have:
                    self.have[name], self.scale[name] = a, scale
                    self.bytes += a.nbytes


def run(database, images, pairs=None, *, rotation="upright", max_size=1600, camera_model="SIMPLE_RADIAL", single_camera=False, min_matches=15, overwrite=False, verify=True, progress=None, compass=True, thin=0, **config):
    """Imports the photos if the database has none, then writes keypoints, matches and verified geometry.

    pairs: a function from photo names to pairs, a list of pairs, or None for all pairs.
    rotation: "upright", or "any" when photos may be turned relative to each other: each photo is described once at its own
    heading, and pairs for which that does not work are matched directly (headings.py).
    compass: with "any", start from the directions that drones note in their photos, if they are there and agree with the photos.
    thin: hand over only the best matches, about this many points per photo (tracks.py). Mapping is then faster. 0 hands over all.
    config: settings of dashcv.Matcher. Returns counts."""
    if rotation not in ("upright", "any"):
        raise ValueError('rotation must be "upright" or "any"')
    if config.get("grow"):
        raise ValueError("grow cannot be used with COLMAP: its points belong to one pair of photos, and COLMAP needs points that several pairs share. Joining them did not make a real flight more exact, see experiments/colmap_accurate")
    say = progress or (lambda done, total, what: None)
    database, images = pathlib.Path(database), pathlib.Path(images)
    if not images.is_dir():
        raise FileNotFoundError(f"no folder {images}")
    matcher = dashcv.Matcher(**config)  # settings are checked before anything is written
    db = pycolmap.Database.open(database)
    try:
        empty = db.num_images() == 0
        if not empty and (db.num_keypoints() or db.num_matches()):
            if not overwrite:
                raise RuntimeError("the database already holds keypoints or matches; pass overwrite=True (--overwrite) to replace them")
            db.clear_two_view_geometries()
            db.clear_matches()
            db.clear_descriptors()
            db.clear_keypoints()
    finally:
        db.close()
    if empty:
        reader = pycolmap.ImageReaderOptions()
        reader.camera_model = camera_model
        mode = pycolmap.CameraMode.SINGLE if single_camera else pycolmap.CameraMode.AUTO
        if not importing.quick(database, images, mode, reader):
            pycolmap.import_images(database, images, mode, options=reader)
    db = pycolmap.Database.open(database)
    kept = []
    try:
        ids = {i.name: i.image_id for i in db.read_all_images()}
        if len(ids) < 2:
            raise RuntimeError(f"needs at least two readable photos in {images}, found {len(ids)}")
        todo = exhaustive_pairs(ids) if pairs is None else pairs(list(ids)) if callable(pairs) else list(pairs)
        unknown = {n for p in todo for n in p} - set(ids)
        if unknown:
            raise ValueError(f"not in the database: {sorted(unknown)[:5]}")
        todo = list({frozenset(p): tuple(p) for p in todo if p[0] != p[1]}.values())  # one order of each pair
        names = sorted(ids)
        photos = _Photos(images, max_size)
        photos.ahead(names, config.get("threads"))
        count, points, found = {}, {}, {}

        def keypoints(name, f):
            scale = photos.scale[name]
            points[name] = f.xy
            db.write_keypoints(ids[name], np.concatenate([to_colmap(f.xy, scale), (f.keypoints["scale"] * np.mean(scale))[:, None], np.zeros((len(f), 1))], 1).astype(np.float32).reshape(-1, 4))

        def matches(p, m):
            if len(m) >= min_matches:
                db.write_matches(ids[p[0]], ids[p[1]], m.astype(np.uint32))
                kept.append(p)

        if rotation == "upright":
            feats = {}
            for i, name in enumerate(names):
                feats[name] = matcher.extract(photos[name])
                keypoints(name, feats[name])
                say(i + 1, len(names), "photos")
            for i, p in enumerate(todo):
                found[p] = matcher.match_features(feats[p[0]], feats[p[1]])[0]
                say(i + 1, len(todo), "pairs")
        else:
            n = itertools.count(1)
            known = headings.from_photos(images, names) if compass else {}
            feats, found, count = headings.match_all(matcher, photos, names, todo, lambda: say(next(n), len(todo), "pairs"), known)
            for name, f in feats.items():
                keypoints(name, f)
        if thin:
            found = tracks.thin(points, {p: m for p, m in found.items() if len(m) >= min_matches}, {n: photos[n].shape for n in names}, thin)
        for p in todo:
            if p in found:
                matches(p, found[p])
    finally:
        db.close()
    if verify and kept:
        fd, path = tempfile.mkstemp(suffix=".txt")
        try:
            with os.fdopen(fd, "w") as f:
                f.writelines(f"{a} {b}\n" for a, b in kept)
            pycolmap.verify_matches(database, path)
        finally:
            os.unlink(path)
    db = pycolmap.Database.open(database)
    try:
        return dict(photos=len(ids), keypoints=db.num_keypoints(), pairs=len(todo), matched_pairs=len(kept), matches=db.num_matches(), verified_pairs=db.num_verified_image_pairs(), verified_matches=db.num_inlier_matches(), **({"direct_matches": count.get("direct", 0), "compass": bool(count.get("compass"))} if rotation == "any" else {}))
    finally:
        db.close()
