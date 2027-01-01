#!/bin/sh
# Compiles DASH to WebAssembly and puts the demo site into web/site. Needs Emscripten (emcc) and SIMDe:
#   SIMDE=/path/to/simde-0.8.2 sh web/build.sh
set -eu
cd "$(dirname "$0")/.."
: "${SIMDE:?set SIMDE to the folder of a SIMDe release (the one that contains simde/)}"
gen=build/web
mkdir -p "$gen" web/site
python3 - "$gen/builtin_model.cpp" <<'PY'
import pathlib, sys
h = ",".join(map(str, pathlib.Path("model/dash.model").read_bytes()))
pathlib.Path(sys.argv[1]).write_text('#include <cstddef>\nextern "C" { extern const unsigned char dashsdk_builtin_model[]; extern const size_t dashsdk_builtin_model_size;\n'
    f'alignas(4) const unsigned char dashsdk_builtin_model[] = {{{h}}};\nconst size_t dashsdk_builtin_model_size = sizeof dashsdk_builtin_model; }}\n')
PY
names="-Dcore=dashsdk_core -Ddash=dashsdk_dash -Dcpu=dashsdk_cpu -Dparallel_for=dashsdk_parallel_for -Dread_model=dashsdk_read_model -Daccurate=dashsdk_accurate -Dchip=dashsdk_chip"
em++ -std=c++17 -O3 -ffast-math -msimd128 -fexceptions -DDASHSDK_STATIC $names -Iinclude -Icore -I"$SIMDE" -Wno-pass-failed \
  core/chip.cpp core/core.cpp core/dash.cpp core/match_i8.cpp core/match_fast.cpp core/parallel.cpp core/grow.cpp core/no_chip.cpp core/cpu.cpp \
  src/model.cpp src/accurate.cpp src/dashsdk.cpp "$gen/builtin_model.cpp" web/bridge.cpp \
  -o web/site/dash.js -sMODULARIZE -sEXPORT_NAME=createDash -sENVIRONMENT=web,worker,node -sALLOW_MEMORY_GROWTH -sMAXIMUM_MEMORY=2GB -sINITIAL_MEMORY=128MB -sSTACK_SIZE=2MB \
  -sEXPORTED_FUNCTIONS=_dash_run,_dash_result,_dash_version,_malloc,_free -sEXPORTED_RUNTIME_METHODS=HEAPU8,HEAPF32,UTF8ToString

python3 web/build.py
touch web/site/.nojekyll
