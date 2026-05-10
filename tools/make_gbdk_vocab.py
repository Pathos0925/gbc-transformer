#!/usr/bin/env python3
"""Generate banked GBDK vocabulary tables from tok512.bin."""

from __future__ import annotations

import argparse
import struct
from pathlib import Path


def c_bytes(values: bytes, indent: str = "    ") -> list[str]:
    lines = []
    for start in range(0, len(values), 16):
        lines.append(indent + ", ".join(f"0x{b:02x}" for b in values[start : start + 16]) + ",")
    return lines


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("tokenizer", type=Path)
    parser.add_argument("out_dir", type=Path)
    args = parser.parse_args()

    data = args.tokenizer.read_bytes()
    off = 0
    max_len = struct.unpack_from("<i", data, off)[0]
    off += 4

    offsets = []
    lengths = []
    scores = []
    blob = bytearray()
    for _ in range(512):
        score_bits = struct.unpack_from("<I", data, off)[0]
        score = int(struct.unpack("<f", struct.pack("<I", score_bits))[0])
        scores.append(score)
        off += 4
        length = struct.unpack_from("<i", data, off)[0]
        off += 4
        token = data[off : off + length]
        off += length
        offsets.append(len(blob))
        lengths.append(length)
        blob.extend(token)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "gbc_vocab.h").write_text(
        "\n".join(
            [
                "#ifndef GBC_VOCAB_H",
                "#define GBC_VOCAB_H",
                "#include <gb/gb.h>",
                "#include <stdint.h>",
                "#define GBC_VOCAB_SIZE 512U",
                f"#define GBC_VOCAB_BLOB_SIZE {len(blob)}U",
                f"#define GBC_VOCAB_MAX_TOKEN_LENGTH {max_len}U",
                "BANKREF_EXTERN(gbc_vocab_blob)",
                "BANKREF_EXTERN(gbc_vocab_offsets)",
                "BANKREF_EXTERN(gbc_vocab_lengths)",
                "BANKREF_EXTERN(gbc_vocab_scores)",
                "extern const uint8_t gbc_vocab_blob[GBC_VOCAB_BLOB_SIZE];",
                "extern const uint8_t gbc_vocab_offsets[1024];",
                "extern const uint8_t gbc_vocab_lengths[512];",
                "extern const int16_t gbc_vocab_scores[512];",
                "void gbc_vocab_print_token(uint16_t token);",
                "uint8_t gbc_vocab_token_len(uint16_t token);",
                "int16_t gbc_vocab_token_score(uint16_t token);",
                "uint8_t gbc_vocab_copy_token(uint16_t token, char *out);",
                "int16_t gbc_vocab_lookup(const char *text, uint8_t len);",
                "#endif",
                "",
            ]
        )
    )

    offset_words = bytearray()
    for value in offsets:
        offset_words.extend(struct.pack("<H", value))

    (args.out_dir / "gbc_vocab.c").write_text(
        "\n".join(
            [
                "#pragma bank 255",
                "",
                "#include <gb/gb.h>",
                "#include <stdio.h>",
                '#include "gbc_vocab.h"',
                "",
                "BANKREF(gbc_vocab_blob)",
                f"const uint8_t gbc_vocab_blob[{len(blob)}] = {{",
                *c_bytes(bytes(blob)),
                "};",
                "",
                "BANKREF(gbc_vocab_offsets)",
                "const uint8_t gbc_vocab_offsets[1024] = {",
                *c_bytes(bytes(offset_words)),
                "};",
                "",
                "BANKREF(gbc_vocab_lengths)",
                "const uint8_t gbc_vocab_lengths[512] = {",
                *c_bytes(bytes(lengths)),
                "};",
                "",
                "BANKREF(gbc_vocab_scores)",
                "const int16_t gbc_vocab_scores[512] = {",
                *[
                    "    " + ", ".join(str(v) for v in scores[start : start + 16]) + ","
                    for start in range(0, len(scores), 16)
                ],
                "};",
                "",
            ]
        )
    )

    print(f"wrote vocab blob {len(blob)} bytes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
