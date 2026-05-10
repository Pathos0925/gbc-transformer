#!/usr/bin/env sh
set -eu

prompt=${1:-"Once upon a time there was a"}
steps=${2:-48}

make build/tinystories_fp32 build/tinystories_q8 >/dev/null
make quantize >/dev/null

echo "PROMPT: $prompt"
echo
echo "FP32 greedy:"
./build/tinystories_fp32 stories260K.bin tok512.bin "$prompt" "$steps" greedy
echo
echo "Q8 integer greedy:"
./build/tinystories_q8 build/stories260K.q8 tok512.bin "$prompt" "$steps"
