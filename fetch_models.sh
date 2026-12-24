#!/bin/sh
# Download the Kokoro model files (about 350 MB) into models/ and verify them.
set -eu
cd "$(dirname "$0")"
mkdir -p models
cd models
base=https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0
for f in kokoro-v1.0.onnx voices-v1.0.bin; do
    [ -f "$f" ] || { curl -fL -o "$f.part" "$base/$f" && mv "$f.part" "$f"; }
done
if command -v sha256sum >/dev/null; then check="sha256sum -c"; else check="shasum -a 256 -c"; fi
$check <<'SUMS'
7d5df8ecf7d4b1878015a32686053fd0eebe2bc377234608764cc0ef3636a6c5  kokoro-v1.0.onnx
bca610b8308e8d99f32e6fe4197e7ec01679264efed0cac9140fe9c29f1fbf7d  voices-v1.0.bin
SUMS
