#!/usr/bin/env python3
"""Pack a llama2.c TinyStories checkpoint into a row-wise INT8 artifact.

The output is intentionally simple while Phase 0 is still desktop-first:

  magic:        8 bytes, "TS260Q8\0"
  config:       7 little-endian int32 values
  tensor_count: uint32
  tensors:      repeated tensor records

Each tensor record:

  name_len:     uint16
  name:         UTF-8 bytes
  rows:         uint32
  cols:         uint32
  scale_q16:    rows little-endian uint32 values
  data:         rows * cols signed int8 values

Scale is stored as Q16 where approximate dequantization is:

  fp32_value ~= int8_value * scale_q16 / 65536

This file is not the final GBC bank layout; it is the clean desktop bridge
between Karpathy's FP32 checkpoint and the eventual MBC5 ROM packer.
"""

from __future__ import annotations

import argparse
import math
import struct
from dataclasses import dataclass
from pathlib import Path


MAGIC = b"TS260Q8\0"


@dataclass(frozen=True)
class Config:
    dim: int
    hidden_dim: int
    n_layers: int
    n_heads: int
    n_kv_heads: int
    vocab_size: int
    max_seq_len: int

    @classmethod
    def read(cls, data: bytes) -> "Config":
        values = struct.unpack_from("<7i", data, 0)
        return cls(*values)

    def packed(self) -> bytes:
        return struct.pack(
            "<7i",
            self.dim,
            self.hidden_dim,
            self.n_layers,
            self.n_heads,
            self.n_kv_heads,
            self.vocab_size,
            self.max_seq_len,
        )


def take_floats(data: bytes, offset: int, count: int) -> tuple[list[float], int]:
    end = offset + count * 4
    if end > len(data):
        raise ValueError("checkpoint ended while reading tensor")
    return list(struct.unpack_from(f"<{count}f", data, offset)), end


def tensor_plan(config: Config) -> list[tuple[str, int, int]]:
    dim = config.dim
    hidden_dim = config.hidden_dim
    layers = config.n_layers
    head_size = dim // config.n_heads
    kv_dim = (dim * config.n_kv_heads) // config.n_heads
    vocab_size = abs(config.vocab_size)
    max_seq_len = config.max_seq_len
    shared_weights = config.vocab_size > 0

    plan: list[tuple[str, int, int]] = [
        ("tok_embeddings", vocab_size, dim),
        ("rms_att_weight", layers, dim),
        ("wq", layers * dim, dim),
        ("wk", layers * kv_dim, dim),
        ("wv", layers * kv_dim, dim),
        ("wo", layers * dim, dim),
        ("rms_ffn_weight", layers, dim),
        ("w1", layers * hidden_dim, dim),
        ("w2", layers * dim, hidden_dim),
        ("w3", layers * hidden_dim, dim),
        ("rms_final_weight", 1, dim),
        ("freq_cis_real", max_seq_len, head_size // 2),
        ("freq_cis_imag", max_seq_len, head_size // 2),
    ]
    if not shared_weights:
        plan.append(("wcls", vocab_size, dim))
    return plan


def quantize_rows(values: list[float], rows: int, cols: int) -> tuple[list[int], bytes]:
    scales: list[int] = []
    out = bytearray()
    for row in range(rows):
        start = row * cols
        chunk = values[start : start + cols]
        max_abs = max((abs(v) for v in chunk), default=0.0)
        scale = max_abs / 127.0 if max_abs else 1.0 / 65536.0
        scale_q16 = max(1, min(0xFFFFFFFF, int(round(scale * 65536.0))))
        scales.append(scale_q16)
        for value in chunk:
            q = int(round(value / scale))
            out.append(max(-127, min(127, q)) & 0xFF)
    return scales, bytes(out)


def write_tensor(out, name: str, rows: int, cols: int, values: list[float]) -> None:
    scales, packed = quantize_rows(values, rows, cols)
    encoded_name = name.encode("utf-8")
    out.write(struct.pack("<H", len(encoded_name)))
    out.write(encoded_name)
    out.write(struct.pack("<II", rows, cols))
    out.write(struct.pack(f"<{len(scales)}I", *scales))
    out.write(packed)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()

    data = args.checkpoint.read_bytes()
    config = Config.read(data)
    plan = tensor_plan(config)
    offset = struct.calcsize("<7i")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("wb") as out:
        out.write(MAGIC)
        out.write(config.packed())
        out.write(struct.pack("<I", len(plan)))
        for name, rows, cols in plan:
            count = rows * cols
            values, offset = take_floats(data, offset, count)
            write_tensor(out, name, rows, cols, values)
            print(f"{name:16s} {rows:5d} x {cols:5d}")

    if offset != len(data):
        unused = len(data) - offset
        print(f"warning: {unused} trailing bytes were not consumed")
    print(f"wrote {args.output} ({args.output.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
