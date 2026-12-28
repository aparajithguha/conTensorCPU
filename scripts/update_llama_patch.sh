#!/bin/sh
# Run after editing backends/cpu/attn_decode.*: copies the kernel into llama.cpp and rewrites the patch.
# The kernel's source of truth is backends/cpu; the hook in ggml's ops.cpp is edited in llama.cpp.
set -eu
ROOT=$(cd "$(dirname "$0")/.." && pwd)
DIR=${LLAMA_DIR:-$ROOT/third_party/llama.cpp}
mkdir -p "$DIR/ggml/src/ggml-cpu/ate"
for k in attn_decode gemv_bf16 bf16_pack; do
  cp "$ROOT/backends/cpu/$k.hpp" "$DIR/ggml/src/ggml-cpu/ate/"
  sed "s#\"backends/cpu/$k.hpp\"#\"$k.hpp\"#" "$ROOT/backends/cpu/$k.cpp" > "$DIR/ggml/src/ggml-cpu/ate/$k.cpp"
done
cp "$ROOT/backends/cpu/row_filter.hpp" "$DIR/ggml/src/ggml-cpu/ate/"
cd "$DIR"
git add -N ggml/src/ggml-cpu/ate
git diff -- ggml src > "$ROOT/patches/llama.cpp-4aec11771-attn-decode.patch"
echo "patch updated"
