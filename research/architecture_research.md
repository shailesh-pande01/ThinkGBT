# Architecture research — the lightest model that works

Sources: B1, B8, A3, C1 in `references.md`; measurements in `benchmarks/BENCHMARK_RESULTS.md`.

## Recommended v0.1 architecture

| Parameter | Value | Notes |
|---|---|---|
| Type | Decoder-only Transformer (GPT-style), Pre-LayerNorm | B1, B8 |
| Input vocabulary | 2 (`0`, `1`) | `nn.Embedding(2, d_model)` |
| Output classes | 2 | `nn.Linear(d_model, 2)` + cross-entropy |
| Layers | **2** (config `n_layer`) | 1 layer learns partly (64–74/101, unstable); 2 layers reached 101/101 twice |
| Heads | **4** | head dim = 16 |
| Embedding dim | **64** | |
| Feed-forward | 4 × d_model = 256, GELU | |
| Positional encoding | **Learned absolute**, `nn.Embedding(1024, d_model)` | Works because of fixed-offset serialisation |
| Context length | **1024 bits** (128 bytes) | Longest example = 126 bytes = 1008 bits |
| Dropout | 0.0 | Memorisation task; dropout only slows it |
| Bias / init | Linear+LayerNorm bias on; weights N(0, 0.02); biases 0 | nanoGPT-style |
| Precision | FP32 | |
| Parameters | **≈166 k** (2L/64d) — ≈46 k for 1L/32d | ~0.65 MB of FP32 weights |
| Device | CPU only; `torch.set_num_threads` configurable | |

A "tiny" preset (`n_layer=1, n_head=2, d_model=32`) — the starting point you proposed —
must also be supported and is the right choice for the smoke test.

## Component decisions

### A. Bit embedding
An embedding table with exactly two rows. Mathematically, this equals one learned vector
for `0` and one for `1`. Alternatives (feeding the raw scalar 0/1 through a linear layer)
are equivalent but less clear. **Assert at runtime that every input id ∈ {0,1}.**

### B. Positional encoding
* Bits need position information more than words do: the model has to know which bit of a
  byte it is predicting.
* Learned absolute embeddings are the simplest and cheapest (1024 × 64 = 65 k params);
  Vaswani et al. (B1) found learned and sinusoidal encodings perform about the same.
* They only work well here because the response always starts at the same bit offset
  (fixed-offset serialisation, see `binary_language_model_research.md` §3). With
  variable offsets the 1-layer model failed completely in our test.
* Optional v0.2: rotary embeddings + a learned "bit phase" embedding (`pos % 8`).

### C. Self-attention
Multi-head causal self-attention via `F.scaled_dot_product_attention(q, k, v, is_causal=True)`
(A3). At T = 1024 the attention matrix is 1024² per head; for batch 16 × 4 heads × 2 layers
that is fine on 16 GB RAM: the whole benchmark process (PyTorch runtime included) peaked at ≈1.0 GB RSS. No
efficient-attention variants (linear, sparse, flash) are needed at this size.

### D. Feed-forward network
`Linear(d, 4d) → GELU → Linear(4d, d)`, the standard GPT block.

### E. Output layer
`LayerNorm → Linear(d_model, 2)`; logits for bit 0 and bit 1. (A single logit with BCE is
equivalent, but a 2-class softmax makes "two output classes" explicit.)

### F. Training objective
Next-bit cross-entropy, computed **only on response bits and the `<END>` bits** (the prompt
is given at inference time, so learning to predict it is wasted capacity). Padding is masked.

### G. Generation
Autoregressive, one bit per forward pass. **Greedy (argmax) is the default** — the task is to
reproduce learned responses reliably, and greedy measured well. Temperature sampling
(`softmax(logits / T)`, T ≈ 0.7–1.0) is an option in the UI for experimentation. Top-k / top-p
are pointless with 2 classes.

No KV cache is needed for v0.1: we measured ≈3 ms per generated bit for 2L/64d with two threads
(≈5 ms with one), i.e. ≈2–4 s for the longest 720-bit answer. A KV cache is an optional optimisation.

## Rejected options

| Option | Why rejected |
|---|---|
| Byte-level (256-way) output | Violates the core requirement |
| Pretrained GPT-2 / nanoGPT weights | Violates "trained from scratch" |
| MEGABYTE-style patching (B4) | Built for million-byte sequences; overkill at 128 bytes |
| RNN/LSTM | Weaker at the long-distance prompt→response dependency; not a Transformer |
| Binary weights/activations | Explicitly deferred to later versions |
