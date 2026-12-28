#!/bin/sh
# Writes the licence notices that go inside a built package to standard output.
#   sh scripts/package_licences.sh <llama.cpp dir> [chat]
# "chat" adds the note for the gpt-oss chat template that the chat package carries.
set -eu
ROOT=$(cd "$(dirname "$0")/.." && pwd)
DIR=$1
part() { printf '\n======== %s ========\n\n' "$1"; cat "$2"; }
echo "Licences of the software in this package."
part "conTensorCPU" "$ROOT/LICENSE"
part "llama.cpp and ggml (https://github.com/ggml-org/llama.cpp)" "$DIR/LICENSE"
for f in "$DIR"/licenses/LICENSE* "$DIR"/vendor/*/LICENSE*; do
  [ -f "$f" ] && part "bundled with llama.cpp: ${f#"$DIR"/}" "$f"
done
part "mingw-w64 runtime (compiled into the programs)" "$ROOT/licenses/mingw-w64-COPYING.txt"
if [ "${2:-}" = chat ]; then
  part "gpt-oss.jinja: the gpt-oss chat template by OpenAI, Apache License 2.0" "$ROOT/licenses/Apache-2.0.txt"
fi
