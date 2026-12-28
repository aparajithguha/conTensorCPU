#!/bin/sh
# Does the model report (tools/model_report.cpp) say what the engine does? Small random models with
# different layouts; for each speed-up, the report's YES or no against whether the engine switched it on.
# Needs a finished library build: BUILD_DIR as for run.sh.
set -eu
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
DIR=${LLAMA_DIR:-$ROOT/third_party/llama.cpp}
BUILD=${BUILD_DIR:-$ROOT/build/llama-test}
ARCH=""
if [ "$(uname -s)" = Darwin ]; then
  ARCH="-arch x86_64"
  export ROSETTA_ADVERTISE_AVX=1
fi
FLAGS="$ARCH -O2 -std=c++17 -Wno-deprecated-declarations -I$DIR/include -I$DIR/ggml/include -I$ROOT"
LIBS="$BUILD/src/libllama.a $BUILD/ggml/src/libggml.a $BUILD/ggml/src/libggml-cpu.a $BUILD/ggml/src/libggml-base.a"
[ "$(uname -s)" = Darwin ] || LIBS="$LIBS -lpthread -ldl -lm"
${CXX:-c++} $FLAGS "$ROOT/tests/llama/touch.cpp" $LIBS -o "$BUILD/touch"
${CXX:-c++} $FLAGS "$ROOT/tools/model_report.cpp" "$ROOT/backends/cpu/attn_decode.cpp" $LIBS -o "$BUILD/model-report"
cd "$BUILD"
export ATE_SHORTCUT_BEST=64
bad=0
for mode in f32 bf16 mxfp4 bf16-mxfp4 bf16-mxfp4-q4 bf16-mxfp4-wq8; do
  python3 "$ROOT/tests/llama/tiny_model.py" report-$mode.gguf $mode >/dev/null
  rm -f report-$mode.txt
  ./model-report report-$mode.gguf report-$mode.txt >/dev/null
  ATE_ATTN=1 ATE_PACK=1 ATE_SHORTCUT=1 ATE_MOE_BATCH=1 ./touch report-$mode.gguf 2> said.log
  ATE_ATTN=1 ATE_ATTN_BITS=8 ./touch report-$mode.gguf 2>> said.log
  for pair in "faster chat-history reading=grouped attention active" "lossless packing=packed weights active" \
              "word-table shortcut=word shortcut active" "faster prompt reading=grouped expert math active" \
              "8-bit / 4-bit attention=attention weights in 8 bits active"; do
    what=${pair%%=*}; message=${pair#*=}
    case $(grep -F "$what" report-$mode.txt | awk '{print $1}') in YES) says=yes ;; no) says=no ;; *) says=missing ;; esac
    if grep -qF "ATE: $message" said.log; then does=yes; else does=no; fi
    result=same; [ $says = $does ] || { result=DIFFERENT; bad=1; }
    printf '%-14s %-28s report %-3s engine %-3s %s\n' $mode "$what" $says $does $result
  done
done
[ $bad = 0 ] && echo "PASS" || { echo "FAIL"; exit 1; }
