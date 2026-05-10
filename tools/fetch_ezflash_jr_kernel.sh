#!/bin/sh
set -eu

out_dir="tools/vendor/ezflash-junior"
zip_path="$out_dir/juniorkernel20200310.zip"

mkdir -p "$out_dir"
curl -L --fail -o "$zip_path" "https://www.ezflash.cn/zip/juniorkernel20200310.zip"
unzip -o "$zip_path" ezgb.dat readme.txt Changelog.txt -d "$out_dir" >/dev/null

python3 - <<'PY'
import hashlib
from pathlib import Path

path = Path("tools/vendor/ezflash-junior/ezgb.dat")
digest = hashlib.sha1(path.read_bytes()).hexdigest()
expected = "43c76dc2b206907a68a1b3d320324d2d4438b7f3"
if digest != expected:
    raise SystemExit(f"ezgb.dat SHA1 mismatch: {digest}")
print(f"ezgb.dat: {path.stat().st_size} bytes, SHA1 {digest}")
PY
