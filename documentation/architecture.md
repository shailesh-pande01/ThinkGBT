# ThinkGBT v0.1 architecture

```
bits  x ∈ {0,1}^T  (T ≤ 1024)
  │
  ├─ BitEmbedding      nn.Embedding(2, 64)          → [T, 64]
  ├─ + PositionalEmb   nn.Embedding(1024, 64)       → [T, 64]
  │
  ├─ DecoderBlock ×2   (Pre-LayerNorm)
  │     x = x + Attn(LN(x))     4 heads × 16 dims, causal (scaled_dot_product_attention, is_causal=True)
  │     x = x + FFN(LN(x))      64 → 256 → GELU → 64
  │
  ├─ LayerNorm(64)
  └─ Linear(64, 2)  → logits for "next bit = 0" / "next bit = 1"
```

| Preset | Layers | Heads | d_model | Params | Use |
|---|---|---|---|---|---|
| `default` | 2 | 4 | 64 | 165,890 | recommended v0.1 model |
| `tiny` | 1 | 2 | 32 | 45,666 | your original starting point; smoke tests |

## Sequence layout (fixed offset)
```
byte:  0      6                        30 31    36                              ≤121    ≤126
       USER: ·····················<prompt>\nGBT: <response ...................><END>
bit:   0                                        288                                      ≤1008
```
* Bits 0–287: serialised prompt (always 36 bytes; prompt right-aligned in a 24-byte field).
* Bits 288+: response followed by the 40 bits of `<END>`.
* Training loss is computed only on bits ≥ 288.

## Why these choices
* **2 classes, 2-entry embedding** — the core experimental constraint.
* **Fixed-offset layout + learned absolute positions** — measured to be the decisive factor; without
  it the tiny model ignored the prompt (`research/binary_language_model_research.md` §3).
* **2 layers / 64 dims** — reproduced all 101 training answers in both benchmark runs; 1 layer /
  32 dims reached 74/101 and 64/101 and was unstable on the headline prompts.
* **1024-bit context** — 512 bits (64 bytes) cannot hold the longest example (126 bytes);
  768 bits (96 bytes) cannot either. 1024 is the smallest power of two that fits with the
  fixed-offset layout.
* **No dropout** — the goal is to learn 11 answers reliably, not to regularise.

## Generation
Greedy argmax per bit (default) or temperature sampling. Stops at `<END>`, at a byte budget,
or when the 1024-bit context is full.
