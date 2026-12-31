"""Adds photos to a COLMAP database without decoding them.

COLMAP's import decodes every photo in full, only to learn its size and the notes of the camera: a quarter of a second for 20 megapixels. When all photos come from one
camera with one setting, as in a drone flight, two photos are enough, and one more for each side of the equator, Greenwich or the sea level. COLMAP imports those itself, and the others are added after their pattern, with their own GPS
position. Anything else is left to COLMAP: other file types, several cameras or zoom settings, or notes that this file reads differently from COLMAP.
"""
import os
import pathlib

import numpy as np
import pycolmap

try:
    from PIL import Image
except ImportError:
    Image = None

PHOTO = (".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".ppm", ".pgm", ".webp", ".jp2", ".gif", ".heic", ".dng", ".raw")


def _files(folder):
    """Photos in the order in which COLMAP takes them. None if one is not a JPEG."""
    out = []
    for at, _, names in os.walk(folder):
        for n in names:
            p = pathlib.Path(at, n)
            if p.suffix.lower() in (".jpg", ".jpeg"):
                out.append(p.relative_to(folder).as_posix())
            elif p.suffix.lower() in PHOTO:
                return None
    return sorted(out)


def _notes(path):
    """-> (what must be the same in all photos, position or None, signs of the position). Raises if the notes cannot be read."""
    with Image.open(path) as im:
        if im.format not in ("JPEG", "MPO"):
            raise ValueError("not a JPEG")
        exif = im.getexif()
        lens, gps = exif.get_ifd(0x8769), exif.get_ifd(0x8825)
        # make, model, orientation; focal length, the same for 35 mm film, digital zoom, resolution of the sensor (width, height, unit)
        same = (im.size, im.mode, *(str(exif.get(k)) for k in (271, 272, 274)), *(str(lens.get(k)) for k in (0x920A, 0xA405, 0xA404, 0xA20E, 0xA20F, 0xA210)))
        side = tuple(str(gps.get(k)) for k in (1, 3, 5))  # north or south, east or west, above or below the sea
    if not {1, 2, 3, 4} <= set(gps):
        return same, None, side
    f = [np.float64(np.float32(float(x))) for k in (2, 4) for x in gps[k]]
    place = [f[0] + f[1] / 60 + f[2] / 3600, f[3] + f[4] / 60 + f[5] / 3600, np.float64(np.float32(float(gps.get(6, 0))))]
    ref = gps.get(5, b"\0")
    if gps[1] == "S":
        place[0] = -place[0]
    if gps[3] == "W":
        place[1] = -place[1]
    if ref in (1, b"\1"):
        place[2] = -place[2]
    return same, np.array(place), side


def quick(database, folder, mode, options):
    """Fills an empty database as pycolmap.import_images does. -> False, with the database still empty, if that is better left to COLMAP."""
    if Image is None or mode not in (pycolmap.CameraMode.SINGLE, pycolmap.CameraMode.AUTO):
        return False
    folder = pathlib.Path(folder)
    names = _files(folder)
    if names is None or len(names) < 3 or any("/" in n for n in names):
        return False
    try:
        notes = [_notes(folder / n) for n in names]
    except Exception:  # damaged or unusual: COLMAP knows what to do
        return False
    if len({n[0] for n in notes}) > 1 or len({n[1] is None for n in notes}) > 1:
        return False
    first = {}
    for i, n in enumerate(notes):
        first.setdefault(n[2], i)
    pick = sorted({0, 1, *first.values()})
    trial = pathlib.Path(f"{database}.trial")
    trial.unlink(missing_ok=True)
    try:
        pycolmap.Database.open(trial).close()
        pycolmap.import_images(trial, folder, mode, image_names=[names[i] for i in pick], options=options)
        two = pycolmap.Database.open(trial)
        try:
            images, cameras, rigs, frames, priors = two.read_all_images(), two.read_all_cameras(), two.read_all_rigs(), two.read_all_frames(), two.read_all_pose_priors()
        finally:
            two.close()
    finally:
        trial.unlink(missing_ok=True)
    has = notes[0][1] is not None
    if [i.name for i in images] != [names[i] for i in pick] or len(cameras) != 1 or len(rigs) != 1 or len(frames) != len(pick) or len(priors) not in ((len(pick),) if has else (0, len(pick))):
        return False
    place = [n[1] if has else np.full(3, np.nan) for n in notes]
    if priors and not (all(np.array_equal(np.ravel(p.position), x, equal_nan=True) for p, x in zip(priors, [place[i] for i in pick])) and all(np.array_equal(np.ravel(p.gravity), np.ravel(priors[0].gravity), equal_nan=True) for p in priors)):
        return False
    db = pycolmap.Database.open(database)
    try:
        camera = db.write_camera(cameras[0])
        rig = pycolmap.Rig()
        rig.add_ref_sensor(pycolmap.sensor_t(pycolmap.SensorType.CAMERA, camera))
        rig_id = db.write_rig(rig)
        for name, position in zip(names, place):
            image = pycolmap.Image(name=name, camera_id=camera)
            image.image_id = db.write_image(image)
            frame = pycolmap.Frame()
            frame.rig_id = rig_id
            frame.add_data_id(image.data_id)
            db.write_frame(frame)
            if priors:
                prior = pycolmap.PosePrior()
                prior.corr_data_id = image.data_id
                prior.position = position
                prior.position_covariance = priors[0].position_covariance
                prior.gravity = priors[0].gravity
                prior.coordinate_system = priors[0].coordinate_system
                db.write_pose_prior(prior)
    finally:
        db.close()
    return True
