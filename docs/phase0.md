# Phase 0 Desktop Reference

The desktop reference path validates TinyStories-260K before building a Game
Boy ROM.

Current artifacts:

- `src/tinystories_fp32.c`: portable desktop FP32 baseline for the TinyStories
  260K llama2.c-format checkpoint.
- `tools/quantize_model.py`: row-wise INT8 packer. It writes a compact Q8
  tensor format used by both the desktop Q8 runner and the Game Boy ROM packer.
- `src/tinystories_q8.c`: zero-`float` desktop inference runner. It uses Q12
  activations, row-wise INT8 weights, integer RMSNorm, integer RoPE, integer
  SiLU approximation, integer attention normalization, and greedy decoding.
- `tools/compare_phase0.sh`: deterministic FP32-vs-Q8 comparison helper.

Model dimensions for `stories260K.bin`:

| Field | Value |
|---|---:|
| dim | 64 |
| hidden_dim | 172 |
| n_layers | 5 |
| n_heads | 8 |
| n_kv_heads | 4 |
| vocab_size | 512 |
| max_seq_len | 512 |

Example desktop Q8 output:

```text
Once upon a time there was a little girl named Lily. She loved to play with her toys and her friends. One day, she went to the park with her mommy. They
```

The Game Boy path intentionally diverges from the desktop Q8 runner to fit the
hardware: 16-token context, bank-switched ROM weights, cartridge SRAM KV cache,
and additional fixed-point compromises.
