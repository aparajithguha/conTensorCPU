#!/bin/sh
# Cross-builds the patched llama-bench and llama-server for Windows x64 and packages them into dist/.
# Needs mingw-w64, cmake, zip and: sh scripts/fetch_llama.sh --ui
set -eu
ROOT=$(cd "$(dirname "$0")/.." && pwd)
DIR=${LLAMA_DIR:-$ROOT/third_party/llama.cpp}
BUILD=${BUILD_DIR:-$ROOT/build/llama-win}
DIST=${DIST_DIR:-$ROOT/dist}
[ -f "$DIR/ui/apps/chat/dist/index.html" ] || { echo "chat page missing: fetch with --ui" >&2; exit 1; }
# GCC on Windows does not align the stack for AVX (GCC bug 54412).
F="-Wa,-muse-unaligned-vector-move -D_WIN32_WINNT=0x0A00"
cmake -S "$DIR" -B "$BUILD" -DCMAKE_TOOLCHAIN_FILE="$ROOT/cmake/mingw-w64.cmake" -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_FLAGS="$F" -DCMAKE_CXX_FLAGS="$F" -DCMAKE_EXE_LINKER_FLAGS=-static -DBUILD_SHARED_LIBS=OFF \
  -DGGML_NATIVE=OFF -DGGML_SSE42=ON -DGGML_AVX=ON -DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_F16C=ON -DGGML_BMI2=ON -DGGML_OPENMP=OFF \
  -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=ON -DLLAMA_BUILD_APP=OFF -DLLAMA_BUILD_UI=OFF \
  -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_OPENSSL=OFF > /dev/null
cmake --build "$BUILD" --target llama-bench llama-server -j 8
# the word-table shortcut check, against the same libraries
x86_64-w64-mingw32-g++ $F -O2 -std=c++17 -Wno-deprecated-declarations -I"$DIR/include" -I"$DIR/ggml/include" \
  "$ROOT/tools/shortcut_check.cpp" -static -Wl,--start-group $(find "$BUILD/src" "$BUILD/ggml/src" -name '*.a') -Wl,--end-group \
  -ladvapi32 -o "$BUILD/bin/shortcut-check.exe"
# the prompt-reading check (experts one word or several at a time), against the same libraries
x86_64-w64-mingw32-g++ $F -O2 -std=c++17 -Wno-deprecated-declarations -I"$DIR/include" -I"$DIR/ggml/include" \
  "$ROOT/tools/moe_check.cpp" -static -Wl,--start-group $(find "$BUILD/src" "$BUILD/ggml/src" -name '*.a') -Wl,--end-group \
  -ladvapi32 -o "$BUILD/bin/moe-check.exe"
# the one-word speed check (threads and read-ahead), against the same libraries
x86_64-w64-mingw32-g++ $F -O2 -std=c++17 -Wno-deprecated-declarations -I"$DIR/include" -I"$DIR/ggml/include" -I"$DIR/ggml/src/ggml-cpu/ate" \
  "$ROOT/tools/speed_check.cpp" -static -Wl,--start-group $(find "$BUILD/src" "$BUILD/ggml/src" -name '*.a') -Wl,--end-group \
  -ladvapi32 -o "$BUILD/bin/speed-check.exe"
# the 8-bit / 4-bit attention comparison (speed and answers), against the same libraries
x86_64-w64-mingw32-g++ $F -O2 -std=c++17 -Wno-deprecated-declarations -I"$DIR/include" -I"$DIR/ggml/include" -I"$DIR/ggml/src/ggml-cpu/ate" -I"$ROOT/tools" \
  "$ROOT/tools/quality_check.cpp" -static -Wl,--start-group $(find "$BUILD/src" "$BUILD/ggml/src" -name '*.a') -Wl,--end-group \
  -ladvapi32 -o "$BUILD/bin/quality-check.exe"
# the model report: which speed-ups apply to a model file (reads its header only)
x86_64-w64-mingw32-g++ $F -O2 -std=c++17 -Wno-deprecated-declarations -I"$DIR/include" -I"$DIR/ggml/include" -I"$ROOT" \
  "$ROOT/tools/model_report.cpp" "$ROOT/backends/cpu/attn_decode.cpp" -static -Wl,--start-group $(find "$BUILD/ggml/src" -name '*ggml-base.a') -Wl,--end-group \
  -ladvapi32 -o "$BUILD/bin/model-report.exe"
pkg=$(mktemp -d)
mkdir -p "$pkg/bench" "$pkg/chat" "$DIST"
cp "$BUILD/bin/llama-bench.exe" "$pkg/bench/ate-llama-bench.exe"
cp "$BUILD/bin/llama-server.exe" "$pkg/chat/ate-llama-server.exe"
x86_64-w64-mingw32-strip "$pkg/bench/ate-llama-bench.exe" "$pkg/chat/ate-llama-server.exe"
cp "$DIR/models/templates/openai-gpt-oss-120b.jinja" "$pkg/chat/gpt-oss.jinja"
for f in bench/run-ate-bench.bat bench/run-ate-timing.bat bench/run-ate-4k.bat bench/run-ate-english.bat bench/run-ate-shortcut.bat chat/start-chat.bat chat/start-chat-4bit.bat chat/start-chat-guess.bat chat/start-chat-english.bat chat/start-chat-shortcut.bat chat/start-chat-fast.bat; do
  awk '{printf "%s\r\n", $0}' "$ROOT/scripts/windows/$(basename $f)" > "$pkg/$f"
done
mkdir -p "$pkg/check"
cp "$BUILD/bin/shortcut-check.exe" "$pkg/check/ate-shortcut-check.exe"
x86_64-w64-mingw32-strip "$pkg/check/ate-shortcut-check.exe"
for f in run-shortcut-check.bat shortcut-prompts.txt; do
  awk '{printf "%s\r\n", $0}' "$ROOT/scripts/windows/$f" > "$pkg/check/$f"
done
mkdir -p "$pkg/prompt"
cp "$BUILD/bin/moe-check.exe" "$pkg/prompt/ate-moe-check.exe"
x86_64-w64-mingw32-strip "$pkg/prompt/ate-moe-check.exe"
for f in run-prompt-check.bat shortcut-prompts.txt; do
  awk '{printf "%s\r\n", $0}' "$ROOT/scripts/windows/$f" > "$pkg/prompt/$f"
done
mkdir -p "$pkg/speed"
cp "$BUILD/bin/speed-check.exe" "$pkg/speed/ate-speed-check.exe"
x86_64-w64-mingw32-strip "$pkg/speed/ate-speed-check.exe"
for f in run-speed-check.bat shortcut-prompts.txt; do
  awk '{printf "%s\r\n", $0}' "$ROOT/scripts/windows/$f" > "$pkg/speed/$f"
done
mkdir -p "$pkg/compare"
cp "$BUILD/bin/quality-check.exe" "$pkg/compare/ate-quality-check.exe"
x86_64-w64-mingw32-strip "$pkg/compare/ate-quality-check.exe"
awk '{printf "%s\r\n", $0}' "$ROOT/scripts/windows/run-compare.bat" > "$pkg/compare/run-compare.bat"
mkdir -p "$pkg/report"
cp "$BUILD/bin/model-report.exe" "$pkg/report/ate-model-report.exe"
x86_64-w64-mingw32-strip "$pkg/report/ate-model-report.exe"
awk '{printf "%s\r\n", $0}' "$ROOT/scripts/windows/run-report.bat" > "$pkg/report/run-report.bat"
# every package carries the licences of what is in it
for p in bench chat check prompt speed compare report; do
  sh "$ROOT/scripts/package_licences.sh" "$DIR" "$p" | awk '{sub(/\r$/, ""); printf "%s\r\n", $0}' > "$pkg/$p/LICENSES.txt"
done
for p in bench chat check prompt speed compare report; do (cd "$pkg/$p" && rm -f "$DIST/ate-$p.zip" && zip -q "$DIST/ate-$p.zip" *); done
rm -rf "$pkg"
ls -l "$DIST/ate-bench.zip" "$DIST/ate-chat.zip" "$DIST/ate-check.zip" "$DIST/ate-prompt.zip" "$DIST/ate-speed.zip" "$DIST/ate-compare.zip" "$DIST/ate-report.zip"
