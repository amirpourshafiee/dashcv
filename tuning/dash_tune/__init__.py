"""Finds settings for your own photos, and checks on photos it did not tune on whether they really are better than the defaults."""


def __getattr__(name):  # loaded on first use: core needs pycolmap, and `dash-tune --help` should work without it
    import importlib

    if name in ("core", "choose_pairs", "load_reference", "score", "tune"):
        core = importlib.import_module(".core", __name__)
        return core if name == "core" else getattr(core, name)
    raise AttributeError(name)
