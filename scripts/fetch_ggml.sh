#!/bin/sh
# Fetch the pinned ggml source into third_party/ggml. Source code only.
set -eu
cd "$(dirname "$0")/.."
TAG=v1.3.0
COMMIT=1b7fc2e968acd728a254926a97e673ce375e0942
if [ ! -d third_party/ggml ]; then
  git clone --depth 1 --branch "$TAG" https://github.com/ggml-org/ggml third_party/ggml
fi
have=$(git -C third_party/ggml rev-parse HEAD)
[ "$have" = "$COMMIT" ] || { echo "third_party/ggml is $have, expected $COMMIT" >&2; exit 1; }
[ -z "$(git -C third_party/ggml status --porcelain)" ] || { echo "third_party/ggml has local changes" >&2; exit 1; }
echo "ggml $TAG ($COMMIT) is ready"
