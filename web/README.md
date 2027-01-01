# Browser demo

DASH compiled to WebAssembly, behind the same page as `dash-view`. Photos stay in the browser.

```bash
SIMDE=/path/to/simde-0.8.2 sh web/build.sh   # needs Emscripten and a SIMDe release; writes web/site/
python3 -m http.server -d web/site 8000      # then open http://127.0.0.1:8000
```

Hosted with GitHub Pages: the contents of `web/site/` go on the `gh-pages` branch.

Differences from the native library: one thread, and vector instructions translated through SIMDe to WebAssembly SIMD. On two test photos at 640 pixels, 97 to 99% of matched places agreed with the native library to 0.1 pixel (78 to 99% at 1200, where `grow` and the embedded preset differ most), and it took 2 to 3.5 times as long as the native library on one thread.

Built with Emscripten 7.0.5 and SIMDe 0.8.2. The sample photos are from [Poly Haven](https://polyhaven.com) (CC0).
