"""DASH: finds the same points in two photos, on a CPU, without a neural network.

    points_a, points_b = dashcv.match(gray_a, gray_b)   # 8-bit gray arrays; any rotation

    matcher = dashcv.Matcher(preset="embedded")          # for processors without a graphics or neural chip
    a, b, matches, info = matcher.match(gray_a, gray_b)
    info["points"]                                      # matched places, two n x 2 arrays
    a.xy[matches[:, 0]], b.xy[matches[:, 1]]            # the same by keypoint number; not with grow, where a number can be -1

The C++ library is looked for in $DASHSDK_LIBRARY, then beside this file, then where the system keeps libraries, then in this repository's build folders."""
import ctypes as C
import ctypes.util
import os
import pathlib
import sys

import numpy as np

__all__ = ["match", "Matcher", "DashPairMatcher", "Features", "Index", "Error", "version", "build_info"]
__version__ = "1.0.0"


class _Config(C.Structure):
    _fields_ = [("struct_size", C.c_uint32), ("max_keypoints", C.c_int32), ("threshold", C.c_float), ("ratio", C.c_float), ("votes", C.c_int32),
                ("consistent", C.c_int32), ("fast", C.c_int32), ("saddles", C.c_int32), ("threads", C.c_int32), ("reserved", C.c_int32), ("grow", C.c_int32), ("gpu", C.c_int32), ("adaptive", C.c_int32)]


class _Image(C.Structure):
    _fields_ = [("data", C.c_void_p), ("width", C.c_int32), ("height", C.c_int32), ("stride", C.c_int32)]


KEYPOINT = np.dtype([("x", "f4"), ("y", "f4"), ("scale", "f4"), ("angle", "f4"), ("response", "f4"), ("kind", "i4")])
MATCH = np.dtype([("a", "i4"), ("b", "i4"), ("ratio", "f4")])
PLACE = np.dtype([("photo", "i4"), ("votes", "i4")])
POINTS = np.dtype([("a", "2f4"), ("b", "2f4"), ("ratio", "f4"), ("origin", "i4")])


class Error(RuntimeError):
    def __init__(self, status):
        super().__init__(_lib.dashsdk_status_text(status).decode())
        self.status = status


def _load():
    name = {"win32": "dashsdk.dll", "darwin": "libdashsdk.dylib"}.get(sys.platform, "libdashsdk.so")
    here = pathlib.Path(__file__).resolve().parent
    if os.environ.get("DASHSDK_LIBRARY"):
        return C.CDLL(os.environ["DASHSDK_LIBRARY"])
    for p in [here / name, *sorted((here.parents[1] / "build").glob(f"*/{name}"), key=lambda p: (p.parent.name not in ("native", "windows-x64"), p))]:
        if p.exists():
            try:
                return C.CDLL(str(p))
            except OSError:  # built for another system
                pass
    found = ctypes.util.find_library("dashsdk")
    if found:
        return C.CDLL(found)
    raise ImportError(f"{name} not found: build it (cmake --preset native && cmake --build build/native) or set DASHSDK_LIBRARY to its path")


_lib = _load()
_P, _PP = C.c_void_p, C.POINTER(C.c_void_p)
for _n, _r, _a in [("version", C.c_char_p, []), ("build_info", C.c_char_p, []), ("status_text", C.c_char_p, [C.c_int]), ("config_init", C.c_int, [C.POINTER(_Config), C.c_size_t]), ("config_embedded", C.c_int, [C.POINTER(_Config)]),
                   ("context_new", C.c_int, [C.POINTER(_Config), _PP]), ("context_new_with_model", C.c_int, [C.POINTER(_Config), C.c_char_p, C.c_size_t, _PP]), ("context_free", None, [_P]),
                   ("extract", C.c_int, [_P, C.POINTER(_Image), C.c_float, _PP]), ("match_features", C.c_int, [_P, _P, _P, _PP]),
                   ("extract_any_rotation", C.c_int, [_P, C.POINTER(_Image), _PP]), ("index_new", C.c_int, [_PP]), ("index_free", None, [_P]), ("index_count", C.c_size_t, [_P]),
                   ("index_add", C.c_int, [_P, _P, C.c_int32, C.POINTER(C.c_int32)]), ("index_find", C.c_int, [_P, _P, C.c_int32, C.c_int32, _P, C.c_size_t, C.POINTER(C.c_size_t)]),
                   ("match_images", C.c_int, [_P, C.POINTER(_Image), C.POINTER(_Image), C.POINTER(C.c_float), _PP, _PP, _PP]),
                   ("features_count", C.c_size_t, [_P]), ("features_keypoints", _P, [_P]), ("features_descriptors", _P, [_P]), ("features_descriptor_size", C.c_size_t, [_P]), ("features_free", None, [_P]),
                   ("matches_count", C.c_size_t, [_P]), ("matches_data", _P, [_P]), ("matches_points", _P, [_P]), ("matches_rotation", C.c_float, [_P]), ("matches_rotation_support", C.c_float, [_P]), ("matches_free", None, [_P])]:
    _f = getattr(_lib, "dashsdk_" + _n)
    _f.restype, _f.argtypes = _r, _a


def version():
    return _lib.dashsdk_version().decode()


def build_info():
    return _lib.dashsdk_build_info().decode()


def _check(status):
    if status:
        raise Error(status)


def _copy(pointer, n, dtype):
    return np.frombuffer(C.string_at(pointer, n * np.dtype(dtype).itemsize), dtype).copy() if n else np.zeros(0, dtype)


def _image(a):
    a = np.asarray(a)
    if a.ndim != 2 or a.dtype != np.uint8:
        raise ValueError("needs a 2-D array of 8-bit gray values")
    a = np.ascontiguousarray(a)
    return a, _Image(a.ctypes.data, a.shape[1], a.shape[0], 0)  # the caller keeps `a` alive


class Features:
    """Keypoints and descriptors of one photo. keypoints: structured array (KEYPOINT); xy: n x 2; descriptors: n x 128 signed bytes."""

    def __init__(self, pointer):
        self._p = pointer
        n, d = _lib.dashsdk_features_count(pointer), _lib.dashsdk_features_descriptor_size(pointer)
        self.keypoints = _copy(_lib.dashsdk_features_keypoints(pointer), n, KEYPOINT)
        self.descriptors = _copy(_lib.dashsdk_features_descriptors(pointer), n * d, np.int8).reshape(n, d)

    @property
    def xy(self):
        return np.stack([self.keypoints["x"], self.keypoints["y"]], 1)

    def __len__(self):
        return len(self.keypoints)

    def __del__(self):
        if getattr(self, "_p", None):
            _lib.dashsdk_features_free(self._p)
            self._p = None


def _matches(p):
    try:
        m = _copy(_lib.dashsdk_matches_data(p), _lib.dashsdk_matches_count(p), MATCH)
        q = _copy(_lib.dashsdk_matches_points(p), len(m), POINTS)
        return np.stack([m["a"], m["b"]], 1), dict(points=(q["a"].copy(), q["b"].copy()), origin=q["origin"].copy(), ratios=m["ratio"].copy(), rotation=_lib.dashsdk_matches_rotation(p), support=_lib.dashsdk_matches_rotation_support(p))
    finally:
        _lib.dashsdk_matches_free(p)


class Matcher:
    """One dashsdk_context: for one thread at a time. preset="embedded": for processors without a graphics or neural chip.
    Other keywords are the fields of dashsdk_config and override the preset; model: bytes or path of a model file."""

    def __init__(self, model=None, preset=None, **config):
        c, self._p = _Config(), None
        _check(_lib.dashsdk_config_init(c, C.sizeof(c)))
        if preset == "embedded":
            _check(_lib.dashsdk_config_embedded(c))
        elif preset is not None:
            raise ValueError(f"no such preset: {preset!r} (there is only 'embedded')")
        for k, v in config.items():
            if k == "struct_size" or not hasattr(c, k):
                raise TypeError(f"no such setting: {k}")
            setattr(c, k, v)
        out = _P()
        if model is None:
            _check(_lib.dashsdk_context_new(c, C.byref(out)))
        else:
            data = model if isinstance(model, bytes) else pathlib.Path(model).read_bytes()
            _check(_lib.dashsdk_context_new_with_model(c, data, len(data), C.byref(out)))
        self._p = out.value

    def extract(self, image, rotation=0.0):
        a, im = _image(image)
        out = _P()
        _check(_lib.dashsdk_extract(self._p, im, rotation, C.byref(out)))
        return Features(out.value)

    def extract_any_rotation(self, image):
        """Every keypoint at an angle of its own, for an Index of photos turned by unknown amounts."""
        a, im = _image(image)
        out = _P()
        _check(_lib.dashsdk_extract_any_rotation(self._p, im, C.byref(out)))
        return Features(out.value)

    def match_features(self, a, b):
        """-> (n x 2 keypoint numbers, info)"""
        out = _P()
        _check(_lib.dashsdk_match_features(self._p, a._p, b._p, C.byref(out)))
        return _matches(out.value)

    def match(self, image_a, image_b, rotation=None):
        """-> (Features, Features, n x 2 keypoint numbers, info). rotation=None finds it."""
        (a, x), (b, y) = _image(image_a), _image(image_b)
        m, f, g = _P(), _P(), _P()
        _check(_lib.dashsdk_match_images(self._p, x, y, None if rotation is None else C.byref(C.c_float(rotation)), C.byref(m), C.byref(f), C.byref(g)))
        return Features(f.value), Features(g.value), *_matches(m.value)

    def __del__(self):
        if getattr(self, "_p", None):
            _lib.dashsdk_context_free(self._p)
            self._p = None


class Index:
    """Many photos, to find those that show the same place. Photos are only ever added; asking rebuilds nothing."""

    def __init__(self):
        out, self._p = _P(), None
        _check(_lib.dashsdk_index_new(C.byref(out)))
        self._p = out.value

    def add(self, features, most=250):
        """Adds the strongest features of a photo and returns its number, from 0."""
        n = C.c_int32()
        _check(_lib.dashsdk_index_add(self._p, features._p, most, C.byref(n)))
        return n.value

    def find(self, features, most=5, voters=250, before=-1):
        """-> [(photo, votes), ...], most votes first. before: only photos with a lower number. Confirm a place by matching the photos."""
        out, n = np.zeros(most, PLACE), C.c_size_t()
        _check(_lib.dashsdk_index_find(self._p, features._p, voters, before, out.ctypes.data, most, C.byref(n)))
        return [(int(p["photo"]), int(p["votes"])) for p in out[: n.value]]

    def __len__(self):
        return _lib.dashsdk_index_count(self._p)

    def __del__(self):
        if getattr(self, "_p", None):
            _lib.dashsdk_index_free(self._p)
            self._p = None


def match(image_a, image_b, rotation=None, **settings):
    """The matched places in two 8-bit gray photos -> (n x 2 points in a, n x 2 points in b). rotation=None finds it (radians).
    settings: as for Matcher. Make a Matcher of your own when you match many pairs."""
    return Matcher(**settings).match(image_a, image_b, rotation)[3]["points"]


class DashPairMatcher:
    """The interface of dashcv 0.2, kept so that code written for it still runs."""

    def __init__(self, max_keypoints=8192, ratio=0.8, votes=2048, threshold=0.004, threads=None, consistent=False, saddles=False):
        self.matcher = Matcher(max_keypoints=max_keypoints, ratio=ratio, votes=votes, threshold=threshold, threads=threads or 0, consistent=int(consistent), saddles=int(saddles))

    def match(self, img0, img1, angle=None):
        a, b, _, info = self.matcher.match(img0, img1, angle)
        return *info["points"], dict(rotation_deg=float(np.degrees(info["rotation"])), vote_share=info["support"], ratios=info["ratios"], n_keypoints=(len(a), len(b)))
