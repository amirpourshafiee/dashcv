# COLMAP plugin

COLMAP loads no plugins. `dash_colmap` uses its documented way in: it writes keypoints and matches into a COLMAP database and has COLMAP verify them. Mapping then goes on as usual, in the COLMAP program or in Python.

```bash
pip install 'dashcv[colmap]'    # brings pycolmap 4.2 or newer
export DASHSDK_LIBRARY=/path/to/libdashsdk.so    # only to use a library you built yourself
python -m dash_colmap --database db.db --images photos/ --map sparse/      # all pairs, then incremental mapping
colmap mapper --database_path db.db --image_path photos/ --output_path sparse/   # or map with the program
```

| option | when |
|---|---|
| `--pairs sequential --overlap 10` | video and single flight lines |
| `--pairs pairs.txt` | your own list: two photo names per line |
| `--rotation any` | photos turned relative to each other, as in crossing flight lines. Each photo is described once at its own heading. That comes from the drone's compass (DJI, Autel, senseFly) if it is in every photo and fits a dozen pairs, otherwise from small copies of the photos |
| `--no-compass` | never use the compass |
| `--thin 500` | faster mapping: only the matches that tie the most photos together, about 500 points per photo. The 3D model gets fewer points; camera positions moved by 7 to 18 cm on three flights with metre-grade GPS |
| `--max-size 1600` | longer side while matching. Coordinates are written for the full-size photo |
| `--fast` | approximate matching |

- A database that already holds keypoints or matches is left alone unless you pass `--overwrite`.
- `grow` is refused here, because it moves points away from keypoints.
- Descriptors are not written: COLMAP would take them for SIFT. So COLMAP's own matchers, guided matching and vocabulary tree cannot run on this database; choose pairs here.
- With Pillow installed, large JPEGs are read about four times faster, and the photos of one camera with one lens setting are added to the database without decoding them. The database is the same as from COLMAP's own import, which takes over in all other cases.
- Keypoints of all photos stay in memory: about 2.5 MB per photo at 8192 keypoints.
