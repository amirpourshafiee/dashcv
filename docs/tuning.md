# Tuning for your own photos

```bash
python -m dash_tune --images photos/ --reference sparse/0 --max-ms 100 --out acme
```

**You need** photos and a COLMAP model of them whose camera poses are trusted, at least a few dozen photos. The tool splits them in two halves that share no photo, changes one setting at a time on the first half,
and compares the winner with the defaults once on the second. **It recommends new settings only if they are also better there**, or if the defaults miss the time limit.

- `acme.md` is the report, `acme.json` the same for programs: `dashsdk.Matcher(**result["recommended"])`.
- It also tries `grow`, which is slower. Set `--max-ms` if time matters.
- Run it on the machine you will use it on: the times are measured, not estimated.
- A reference model made with SIFT features favours pairs that SIFT can match. Surveyed poses, or those of a camera rig, are a fairer reference.
- Do not rerun with other options until the second half agrees. It then stops being a check.

**A model for your kind of photo** (a new projection) can be trained with the training code in `engine/` and turned into a file for `dashsdk_context_new_with_model` with `scripts/export_model.py`.
