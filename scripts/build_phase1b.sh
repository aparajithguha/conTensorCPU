#!/bin/sh
# Build in a private source tree. No changes to chat binaries or the llama.cpp checkout.
set -eu
cd "$(dirname "$0")/.."
ROOT=$PWD
BASE=$ROOT/build/phase1b
DIR=$BASE/source
if [ "${1:-}" != "link" ]; then
    python3 tools/phase1b/stage.py
fi
TARGET=${TARGET:-win}
BUILD=$BASE/$TARGET
CXX=c++
F=""
REV=$(git -C third_party/llama.cpp rev-parse HEAD)
PATCH=$(shasum -a 256 patches/llama.cpp-*-attn-decode.patch | cut -c1-64)
case "$TARGET" in
    win)
        CXX=x86_64-w64-mingw32-g++
        F="-Wa,-muse-unaligned-vector-move -D_WIN32_WINNT=0x0A00"
        set -- "-DCMAKE_TOOLCHAIN_FILE=$ROOT/cmake/mingw-w64.cmake" "-DCMAKE_C_FLAGS=$F" "-DCMAKE_CXX_FLAGS=$F" -DCMAKE_EXE_LINKER_FLAGS=-static
        ;;
    mac)
        F="-arch x86_64"
        set -- -DCMAKE_OSX_ARCHITECTURES=x86_64 -DCMAKE_SYSTEM_PROCESSOR=x86_64 -DGGML_METAL=OFF -DGGML_BLAS=OFF -DGGML_ACCELERATE=OFF
        ;;
    *) echo "TARGET must be win or mac"; exit 1 ;;
esac
cmake -S "$DIR" -B "$BUILD" "$@" -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF \
  -DGGML_NATIVE=OFF -DGGML_SSE42=ON -DGGML_AVX=ON -DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_F16C=ON -DGGML_BMI2=ON -DGGML_OPENMP=OFF \
  -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_APP=OFF -DLLAMA_BUILD_TOOLS=OFF \
  -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_OPENSSL=OFF > "$BASE/$TARGET-config.log"
cmake --build "$BUILD" --target llama -j 6 > "$BASE/$TARGET-build.log" 2>&1 || { tail -30 "$BASE/$TARGET-build.log"; exit 1; }
LIBS="$BUILD/src/libllama.a $BUILD/ggml/src/libggml.a $BUILD/ggml/src/libggml-cpu.a $BUILD/ggml/src/libggml-base.a"
if [ "$TARGET" = win ]; then
    LIBS="-static -Wl,--start-group $BUILD/src/libllama.a $BUILD/ggml/src/*.a -Wl,--end-group -ladvapi32 -lpsapi"
fi
$CXX $F -O3 -std=c++17 -Wall -Wextra -Wno-deprecated-declarations -I"$DIR/include" -I"$DIR/ggml/include" \
    -DATE_REV="\"$REV\"" -DATE_PATCH="\"$PATCH\"" tools/phase1b/main.cpp $LIBS -o "$BUILD/phase1b.exe"
if [ "$TARGET" = win ]; then
    x86_64-w64-mingw32-strip "$BUILD/phase1b.exe"
    python3 tools/phase1b/package.py
fi
