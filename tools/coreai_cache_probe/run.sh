#!/bin/bash
set -euo pipefail
src=$(cd "$(dirname "$0")" && pwd)
pkg=${1:?Pass the absolute path of EmbeddingGemma2Text8192.mlpackage}
[[ $pkg == /* && -f $pkg/Data/com.apple.CoreML/model.mlmodel && -f $(dirname "$pkg")/embeddings.bf16 && -d ${pkg%.mlpackage}.mlmodelc ]] || exit 64
work=${2:?Pass a dedicated experiment directory}
mkdir -p "$work"
cd "$work"
export DEVELOPER_DIR=${DEVELOPER_DIR:-/Applications/Xcode.app/Contents/Developer}
if [[ ! -x .venv/bin/python ]]; then uv venv --python 3.12; fi
uv pip install --python .venv/bin/python coreai-core==1.0.0 coremltools==9.0 numpy==2.6.0
if [[ ! -e gemma.aimodel ]]; then
  .venv/bin/python "$src/convert.py" "$pkg" gemma.aimodel
fi
.venv/bin/python "$src/inputs.py" "$pkg"
xcrun --sdk macosx swiftc -O -parse-as-library -target arm64-apple-macos27.0 "$src/infer.swift" -o infer
xcrun --sdk macosx swiftc -O "$src/ref.swift" -o ref
xcrun --sdk macosx clang++ -std=c++20 -O2 "$src/../ane_trace/ane_trace.cpp" -framework CoreFoundation -o ane_trace
./infer "$PWD/gemma.aimodel" --load-only
./ane_trace --interval 50 --idle-ms 400 --output warm.json -- ./infer "$PWD/gemma.aimodel" --hit-only
./ane_trace --interval 50 --idle-ms 400 --output reference.json -- ./ref "${pkg%.mlpackage}.mlmodelc"
.venv/bin/python "$src/compare.py"
