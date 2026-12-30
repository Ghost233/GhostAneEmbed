#!/bin/bash
set -euo pipefail
src=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$src/../.." && pwd)
out=${1:?Specify a new work directory for the local Core AI build}
export DEVELOPER_DIR=${DEVELOPER_DIR:-/Applications/Xcode.app/Contents/Developer}
sdk=$(xcrun --sdk macosx --show-sdk-path)
[[ -d "$sdk/System/Library/Frameworks/CoreAI.framework" ]] || { echo "Core AI SDK required" >&2; exit 1; }
mkdir -p "$out"
out=$(cd "$out" && pwd)
cmake -S "$repo" -B "$out/build" -DCMAKE_BUILD_TYPE=Release -DCMAKE_OSX_ARCHITECTURES=arm64 -DBUILD_TESTING=OFF
cmake --build "$out/build" --target ghost-ane-embed -j 3
bash "$src/bundle-converter.sh" "$out/runtime"
install -m 755 "$out/build/ghost-ane-embed" "$out/runtime/ghost-ane-embed"
test "$(lipo -archs "$out/runtime/ghost-ane-embed")" = arm64
codesign --verify --strict "$out/runtime/ghost-ane-embed"
"$out/runtime/ghost-ane-embed" --version
