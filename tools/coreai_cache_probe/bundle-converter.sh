#!/bin/bash
set -euo pipefail
src=$(cd "$(dirname "$0")" && pwd)
out=${1:?Pass a new output directory for the engine support files}
mkdir -p "$out"
out=$(cd "$out" && pwd)
runtime="$out/coreai-converter"
mkdir "$runtime"
python=$(uv python find --managed-python 3.12)
base=$("$python" -I -c 'import sys; print(sys.base_prefix)')
[[ $(uname -m) == arm64 && $(uname -s) == Darwin ]]
mkdir -p "$runtime/bin" "$runtime/lib/python3.12"
cp "$base/bin/python3.12" "$runtime/bin/"
cp "$base/lib/libpython3.12.dylib" "$runtime/lib/"
/usr/bin/rsync -a --exclude site-packages --exclude __pycache__ "$base/lib/python3.12/" "$runtime/lib/python3.12/"
uv pip install --python "$python" --only-binary :all: --link-mode copy \
  --target "$runtime/lib/python3.12/site-packages" \
  coreai-core==1.0.0 coremltools==9.0 numpy==2.6.0
cp "$src/convert.py" "$runtime/"
cat > "$out/ghost-ane-coreai-convert" <<'EOF'
#!/bin/bash
set -eu
base="$(cd "$(dirname "$0")" && pwd)/coreai-converter"
exec "$base/bin/python3.12" -I -B "$base/convert.py" "$@"
EOF
chmod 755 "$out/ghost-ane-coreai-convert"
"$runtime/bin/python3.12" -I -B -c 'from coreai import authoring; from coremltools.proto import Model_pb2'
