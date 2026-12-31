"""python chip_source.py metal|emulated OUT IN...     The kernels as text for Apple's compiler, or translated to C++ (as engine/tests/metal_shim.py does) for tests without a Mac."""
import re, sys
how, out, *files = sys.argv[1:]; code = "".join(open(f, encoding="utf8").read() for f in files)
if how == "metal":
    parts = [code[i:i + 8000] for i in range(0, len(code), 8000)]; assert ')DASH"' not in code
    text = 'extern "C" { extern const char dashsdk_chip_source[]; const char dashsdk_chip_source[] =\n' + "\n".join(f'R"DASH({p})DASH"' for p in parts) + ";\n}\n"
else:
    prelude = """
#include <algorithm>
#include <cmath>
#include <cstring>
namespace {
typedef unsigned int uint; struct uint2 { uint x, y; }; struct atomic_uint { uint v; }; enum { memory_order_relaxed };
using std::max; using std::min; using std::sqrt; using std::fabs; using std::floor; using std::log2; using std::exp2; using std::exp; using std::pow; using std::cos; using std::sin; using std::atan2; using std::rint;
inline float rsqrt(float x) { return 1 / std::sqrt(x); }
inline float clamp(float x, float a, float b) { return std::min(std::max(x, a), b); }
inline uint atomic_fetch_add_explicit(atomic_uint* p, uint n, int) { uint v = p->v; p->v += n; return v; }
inline uint atomic_fetch_max_explicit(atomic_uint* p, uint n, int) { uint v = p->v; p->v = std::max(v, n); return v; }
template <class T, class U> inline T as_type(U x) { T y; std::memcpy(&y, &x, sizeof y); return y; }
#define kernel static
#define device
#define thread
#define threadgroup
#define constant const
"""
    text = re.sub(r"#include <metal_stdlib>\nusing namespace metal;", lambda m: prelude, code); text = re.sub(r"\s*\[\[\w+(\(\d+\))?\]\]", "", text); calls = ""
    for name, args in re.findall(r"kernel void (\w+)\((.*?)\) \{", text, re.S):
        args = [" ".join(x.split()) for x in args.split(",")]; group = args[-1] == "uint tid" and args.pop(); grid = args.pop()
        a = ", ".join(f"*(const float*)a[{i}]" if "&" in x else f"({re.sub(chr(92) + 'w+$', '', x)})a[{i}]" for i, x in enumerate(args))
        calls += f'  if (!std::strcmp(name, "{name}")) {{ for (uint y = 0; y < h; y++) for (uint x = 0; x < w; x++) {name}({a}, {"uint2{x, y}" if "uint2" in grid else "x"}{", 0" if group else ""}); return true; }}\n'
    text += "}\nbool emulated_kernel(const char* name, void** a, unsigned w, unsigned h) {\n" + calls + "  return false;\n}\n"
open(out, "w", encoding="utf8").write(text)
