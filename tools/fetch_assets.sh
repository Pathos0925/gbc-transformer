#!/bin/sh
set -eu

base="https://huggingface.co/karpathy/tinyllamas/resolve/main/stories260K"

curl -L --fail -o stories260K.bin "$base/stories260K.bin?download=true"
curl -L --fail -o tok512.bin "$base/tok512.bin?download=true"

python3 - <<'PY'
from pathlib import Path
expected = {
    "stories260K.bin": 1056540,
    "tok512.bin": 6227,
}
for name, size in expected.items():
    actual = Path(name).stat().st_size
    if actual != size:
        raise SystemExit(f"{name}: expected {size} bytes, got {actual}")
    print(f"{name}: {actual} bytes")
PY
