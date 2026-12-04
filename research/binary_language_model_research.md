# Bit-level language modelling — research notes

## 1. Where ThinkGBT sits

| Level | Vocabulary | Sequence length for "Hello" | Example work |
|---|---|---|---|
| Sub-word tokens | ~50k | 1–2 | GPT-2/3, most LLMs |
| Characters / bytes | 256 (+ specials) | 5 | Al-Rfou et al. 2018 (B2), ByT5 (B3), MEGABYTE (B4), bGPT (B5) |
| **Bits** | **2** | **40** | ThinkGBT; scattered community experiments (C2, C4) |

The established research (B2–B5) shows that Transformers can model text below the word
level, and that the price is longer sequences. All of those well-studied models predict
**bytes** (256-way softmax). Predicting **bits** (2-way softmax) is not an established
technique. The few public experiments we found (C2, C4) are unreviewed and report little
or no learning on general text. ThinkGBT v0.1 is therefore a genuine **experiment**, which is
why the scope is narrow.

## 2. What a bit-level model must learn that a byte model gets for free

1. **Byte boundaries.** A byte model knows every position is a whole character. A bit model
   must learn that bit *i* is the *(i mod 8)*-th bit of a byte. For ASCII text the first
   bit of every byte is always `0` and the second is almost always `1` for letters, so this
   structure is easy to learn *if the model can tell where a byte starts*.
2. **Multi-bit "spelling".** One character = 8 correct binary decisions in a row. One wrong
   bit corrupts the whole character (e.g. `T` 01010100 vs `P` 01010000).
3. **Prompt conditioning across a long distance.** The answer to "Who are you?" depends on
   bits 300–400 positions earlier. Self-attention handles this directly; RNNs would struggle.

## 3. Key finding from our benchmark: alignment matters more than size

Our first benchmark (1 layer, 2 heads, 32-dim, learned absolute positions, prompts of
varying length) learned ASCII-shaped bytes but **ignored the prompt**: every prompt
produced the same gibberish, shifted by the prompt length. The output was tied to
*absolute bit position*, and because prompts have different lengths, the response started at
a different absolute position in every example. The tiny model never worked out "response
byte k" from that.

**Fix (adopted): fixed-offset serialisation.** The prompt is left-padded with ASCII spaces
to a fixed 24-byte field, so the response always begins at the same bit offset (bit 288).
The learned absolute positional embedding then directly means "response byte *k*, bit *j*",
and attention only has to pick *which* response to produce from the prompt bits.
This is still pure bit-level modelling: the padding spaces are ordinary UTF-8 bytes
(`00100000`) and no special token is introduced.

With the identical 2-layer model and 600 steps, the measured loss was **0.0026 (aligned)** vs
**0.357 (unaligned)**. See `benchmarks/BENCHMARK_RESULTS.md` for all numbers.

Alternatives considered:

| Option | Pros | Cons | Verdict |
|---|---|---|---|
| Fixed-offset prompt field (left-pad to 24 bytes) | Trivial, works with learned absolute positions, measured to work | Prompts longer than 24 bytes must be truncated | **v0.1 default** |
| Rotary/relative positions (RoPE/ALiBi) + bit-phase embedding (pos mod 8) | Principled, no truncation | More code; not benchmarked here | Recommended v0.2 experiment |
| Bigger model / many more steps | No format change | Slower; unaligned model was still far behind at 600 steps | Not needed |

## 4. End-of-response marker

`<END>` is encoded like any other text: `00111100 01000101 01001110 01000100 00111110`.
The model learns to emit these 40 bits after the response. Detection happens *after*
decoding: the decoder keeps the decoded text and stops when it contains `<END>`. To avoid the
user briefly seeing `<`, `<E`, `<EN` or `<END` on screen, the streamer holds back any trailing
text that is a prefix of `<END>` until the next byte proves otherwise. No special non-binary
token exists anywhere.

## 5. Scientific honesty notes

* Representation and prediction are bit-level: input vocabulary {0,1}, output classes {0,1}.
* Arithmetic inside the network is ordinary FP32. ThinkGBT is **not** a binary neural network
  (binary weights/activations are future work).
* With 101 training examples, success means **memorisation plus light generalisation over
  prompt paraphrases**. It proves the bit-level pipeline works end-to-end; it does not show
  language understanding.
