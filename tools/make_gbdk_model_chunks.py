#!/usr/bin/env python3
"""Split the packed Q8 checkpoint into GBDK autobanked INCBIN chunks."""

from __future__ import annotations

import argparse
from pathlib import Path


CHUNK_SIZE = 8 * 1024


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("q8_model", type=Path)
    parser.add_argument("out_dir", type=Path)
    args = parser.parse_args()

    data = args.q8_model.read_bytes()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    chunks = []
    for idx, start in enumerate(range(0, len(data), CHUNK_SIZE)):
        chunk = data[start : start + CHUNK_SIZE]
        bin_path = args.out_dir / f"q8_chunk_{idx:03d}.bin"
        bin_path.write_bytes(chunk)
        chunks.append((idx, bin_path, len(chunk)))

    for old in args.out_dir.glob("q8_chunk_*.c"):
        old.unlink()
    h = args.out_dir / "gbc_q8_chunks.h"
    c = args.out_dir / "gbc_q8_index.c"

    h.write_text(
        "\n".join(
            [
                "#ifndef GBC_Q8_CHUNKS_H",
                "#define GBC_Q8_CHUNKS_H",
                "#include <stdint.h>",
                f"#define Q8_MODEL_SIZE {len(data)}UL",
                f"#define Q8_CHUNK_SIZE {CHUNK_SIZE}U",
                f"#define Q8_CHUNK_COUNT {len(chunks)}U",
                "typedef struct { const uint8_t *ptr; uint8_t bank; uint16_t size; } q8_chunk_ref_t;",
                "extern const q8_chunk_ref_t q8_chunks[Q8_CHUNK_COUNT];",
                "#endif",
                "",
            ]
        )
    )

    externs = []
    refs = []
    for idx, bin_path, size in chunks:
        name = f"q8_chunk_{idx:03d}"
        chunk = bin_path.read_bytes()
        externs.append(f"BANKREF_EXTERN({name})")
        externs.append(f"extern const uint8_t {name}[{size}];")
        byte_lines = []
        for start in range(0, len(chunk), 16):
            row = ", ".join(f"0x{b:02x}" for b in chunk[start : start + 16])
            byte_lines.append(f"    {row},")
        (args.out_dir / f"{name}.c").write_text(
            "\n".join(
                [
                    "#pragma bank 255",
                    "",
                    "#include <gb/gb.h>",
                    "#include <stdint.h>",
                    '#include "gbc_q8_chunks.h"',
                    "",
                    f"BANKREF({name})",
                    f"const uint8_t {name}[{size}] = {{",
                    *byte_lines,
                    "};",
                    "",
                ]
            )
        )
        refs.append(f"    {{ {name}, BANK({name}), {size}U }},")

    c.write_text(
        "\n".join(
            [
                "#include <gb/gb.h>",
                '#include "gbc_q8_chunks.h"',
                "",
                *externs,
                "",
                "const q8_chunk_ref_t q8_chunks[Q8_CHUNK_COUNT] = {",
                *refs,
                "};",
                "",
            ]
        )
    )

    print(f"wrote {len(chunks)} chunks for {len(data)} bytes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
