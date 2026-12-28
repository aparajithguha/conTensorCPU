#!/bin/sh
# Cross-builds ate-pack (the lossless packing check) for Windows x64 into dist/ate-pack.zip.
# Needs mingw-w64, cmake, zip and: sh scripts/fetch_ggml.sh
set -eu
ROOT=$(cd "$(dirname "$0")/.." && pwd)
BUILD=${BUILD_DIR:-$ROOT/build/win}
cmake -S "$ROOT" -B "$BUILD" -DCMAKE_TOOLCHAIN_FILE="$ROOT/cmake/mingw-w64.cmake" -DCMAKE_BUILD_TYPE=Release > /dev/null
cmake --build "$BUILD" --target ate-pack -j 8
pkg=$(mktemp -d)
cp "$BUILD/ate-pack.exe" "$pkg/"
x86_64-w64-mingw32-strip "$pkg/ate-pack.exe"
awk '{printf "%s\r\n", $0}' "$ROOT/scripts/windows/run-ate-pack.bat" > "$pkg/run-ate-pack.bat"
mkdir -p "$ROOT/dist"
(cd "$pkg" && rm -f "$ROOT/dist/ate-pack.zip" && zip -q "$ROOT/dist/ate-pack.zip" *)
rm -rf "$pkg"
ls -l "$ROOT/dist/ate-pack.zip"
