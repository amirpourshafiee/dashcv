# Building

Needs CMake 3.23 or newer for the presets, Ninja, and Clang or GCC. `cmake --preset NAME && cmake --build build/NAME`, then `cpack --config build/NAME/CPackConfig.cmake` for a package.

| target | preset | needs |
|---|---|---|
| Linux, macOS | `native`, `native-static` | |
| Windows x64 | `windows-x64` | Visual Studio with "C++ Clang tools for Windows", in an x64 prompt. The DLL works from MSVC, whose own compiler cannot build it |
| Android phones | `android-arm64` | `ANDROID_NDK_ROOT`, NDK r27 or newer. Android 7.0 (API level 24) up, 16 KB pages |
| Android emulator | `android-x64` | same. The host processor needs AVX2 |
| Embedded 64-bit ARM Linux | `embedded-arm64` | `apt install g++-aarch64-linux-gnu qemu-user-static` |

**Processors:** x86-64 with AVX2 and FMA (about 2013 on), or 64-bit ARM. On an older x86 processor the library loads and `dashsdk_context_new` returns `DASHSDK_UNSUPPORTED_CPU`.
32-bit ARM and microcontrollers are not supported. Faster matching with 8-bit dot products (AVX-512 VNNI, AVX-VNNI, ARM SDOT) is picked when the program runs.

**ARM builds need no download.** `core/neon.hpp` has the instructions, `tests/neon_test.cpp` checks each one.

**Threads:** a pool that lives as long as the process. On Windows and Linux the library therefore stays loaded after `FreeLibrary` or `dlclose`.

**Memory:** about 80 bytes per pixel of the photo in each context, and 155 when matching two photos directly (measured on Linux at 12 megapixels: 0.9 and 1.8 GB). It stays reserved until the context is freed. On small boards, shrink the photos and set `threads` and `max_keypoints`.

**Emulated tests** (`ctest` in cross builds) use small photos. They show that the code is right on ARM, not how fast it is. Time it on the real board with `dashsdk selftest`.
