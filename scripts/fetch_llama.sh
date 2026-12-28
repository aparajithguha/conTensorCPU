#!/bin/sh
# Fetches llama.cpp at the tested commit into third_party/llama.cpp and applies ATE's patch.
#   sh scripts/fetch_llama.sh [--ui]
# --ui also downloads llama.cpp's prebuilt chat page (2.8 MB), needed to build the chat server.
set -eu
COMMIT=4aec11771dacb1bb4cdd03a37cfc5021bef799da
UI_URL=${LLAMA_UI_URL:-https://huggingface.co/buckets/ggml-org/llama-ui/resolve/b13660/dist.tar.gz?download=true}
UI_SHA=e3466a6277cdbb54b8a61a9bed3c6a34c5003037717832cf6858242492d7badb
ROOT=$(cd "$(dirname "$0")/.." && pwd)
DIR=${LLAMA_DIR:-$ROOT/third_party/llama.cpp}
if [ -e "$DIR" ]; then echo "$DIR already exists; remove it to fetch again" >&2; exit 1; fi
mkdir -p "$DIR" && cd "$DIR"
git init -q
git fetch -q --depth 1 "${LLAMA_REMOTE:-https://github.com/ggml-org/llama.cpp}" $COMMIT
git checkout -q FETCH_HEAD
git apply "$ROOT/patches/llama.cpp-4aec11771-attn-decode.patch"
for k in attn_decode gemv_bf16 bf16_pack; do
  sed "s#\"backends/cpu/$k.hpp\"#\"$k.hpp\"#" "$ROOT/backends/cpu/$k.cpp" | cmp -s - ggml/src/ggml-cpu/ate/$k.cpp &&
    cmp -s "$ROOT/backends/cpu/$k.hpp" ggml/src/ggml-cpu/ate/$k.hpp ||
    { echo "the patch is older than backends/cpu: run scripts/update_llama_patch.sh" >&2; exit 1; }
done
cmp -s "$ROOT/backends/cpu/row_filter.hpp" ggml/src/ggml-cpu/ate/row_filter.hpp ||
  { echo "the patch is older than backends/cpu: run scripts/update_llama_patch.sh" >&2; exit 1; }
if [ "${1:-}" = "--ui" ]; then
  tmp=$(mktemp -d)
  curl -sSfL -o "$tmp/dist.tar.gz" "$UI_URL"
  got=$( (command -v sha256sum >/dev/null && sha256sum "$tmp/dist.tar.gz" || shasum -a 256 "$tmp/dist.tar.gz") | cut -c1-64)
  [ "$got" = "$UI_SHA" ] || { echo "chat page checksum does not match" >&2; exit 1; }
  mkdir -p ui/apps/chat/dist && tar -xzf "$tmp/dist.tar.gz" -C ui/apps/chat/dist
  rm -rf "$tmp"
fi
echo "llama.cpp with ATE's patch is in $DIR"
