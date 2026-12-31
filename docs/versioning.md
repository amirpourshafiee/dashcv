# What stays stable

The C interface in `dashsdk.h` is the library's only binary interface. The C++ wrapper is header-only and compiles into your program, so it works with any compiler.

- **Version numbers:** major.minor.patch. From 1.0 on, a program built against 1.x runs with any later 1.y library without rebuilding. While the major version is 0, that holds only within one minor version.
- **Allowed in a minor version (from 1.0):** new functions; new fields at the end of `dashsdk_config`. `struct_size` tells the library which fields the caller knows; the others keep their defaults.
- **Never, within a major version:** removing or changing a function, moving or resizing a field, changing the number of a status.
- **Results:** a patch version gives the same matches on the same machine, unless the change log says that a bug fix changes them. Different processors and compilers can differ slightly, because
  floating-point arithmetic does. On one machine, results do not depend on the number of threads.
- **Descriptors** may change between minor versions. Do not store them across versions; `dashsdk_version` tells which one made them.

Before a release: update the version in `include/dashsdk/dashsdk.h` , `pyproject.toml`, `python/dashcv/__init__.py`, and `CHANGELOG.md` (a test compares them), then tag `v` + version. The packages come out of the workflow run for the tag.
