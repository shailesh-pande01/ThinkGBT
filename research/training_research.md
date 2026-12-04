# Training research — CPU-friendly configuration

All numbers marked [MEASURED] come from `benchmarks/BENCHMARK_RESULTS.md` (2-vCPU cloud Xeon,
not the user's laptop).

## Recommended configuration (`configs/default.json`)

| Setting | Value | Evidence / reasoning |
|---|---|---|
| Model | 2 layers, 4 heads, d_model 64, FF 256, 165,890 params | 101/101 exact-match in 2 of 2 runs [MEASURED] |
| Context | 1024 bits | longest example 1008 bits; 512 and 768 are too short [MEASURED from data] |
| Batch size | 16 examples | ≈9.5k bits per step; 256 ms/step on 2 threads [MEASURED] |
| Steps | 1500 max; early stop at 100 % train exact-match; 30-minute cap | 600 steps → 72/101; 1500 → 101/101 [MEASURED] |
| "Epochs" | ≈ 238 passes over 101 examples (1500 × 16 / 101) | a tiny dataset needs many passes; random sampling with replacement |
| Optimiser | AdamW, lr 3e-3, β (0.9, 0.99), wd 0.01 | B7; high LR is fine for tiny models (nanoGPT's char-level config uses 1e-3 for a bigger model) |
| Schedule | 100-step linear warm-up, cosine decay | standard; stabilises the first steps |
| Grad clip | 1.0 | standard |
| Dropout | 0 | memorisation objective |
| Loss | 2-class cross-entropy on response + `<END>` bits only | prompt is always provided at inference |
| Padding | dynamic (pad to longest example in the batch) | mean example 592 bits vs 1024 max, so roughly 40 % less compute than fixed padding |
| Threads | benchmark 1/4/8/12 on the laptop and keep the fastest | A4, A5; avoid over-subscription |
| Checkpoints | every 500 steps + final; ≈0.7 MB (weights only) | |

## Smoke and tiny modes
* `smoke`: tiny model, 60 steps. Proves the pipeline runs end-to-end in about a minute; output will be garbage.
* `tiny`: 1L/2H/32d, 1500 steps; ≈1.5 min pure training on 2 vCPUs [MEASURED]; unstable quality.

## Expected duration on the user's laptop
Not measured, so **no promise is made**. For orientation only: on 2 cloud vCPUs, pure training
took ≈6.4 min (default) and ≈1.5 min (tiny), plus ≈1–2 min for the end-of-training evaluation.
The i5-12450H has 8 physical cores, but its E-cores are slower and laptop power limits vary, so
the real number must be measured. Antigravity's training script records wall time in every log.

## RAM and CPU
* Peak process RSS ≈1.0 GB (default) / ≈0.9 GB (tiny) including the PyTorch runtime [MEASURED].
* Attention memory per step ≈ batch × heads × layers × T² × 4 bytes ≈ 16 × 4 × 2 × 1024² × 4 B ≈ 0.5 GB
  worst case at full length (activations kept for backward). With dynamic padding it is usually much lower. Fine for 16 GB.
* Close heavy apps during training; plug the laptop in (Windows power saver throttles the CPU).

## Context-length analysis
| Context | Bytes | Fits longest example (126 B)? | Note |
|---|---|---|---|
| 512 bits | 64 | No | the "Who are you?" answer alone is 85 bytes |
| 768 bits | 96 | No | |
| **1024 bits** | 128 | **Yes**, 2 bytes spare | chosen |
| 1152 bits | 144 | Yes | use if responses get longer |

Attention cost grows with T², so do not raise the context without a reason. To keep it small:
short responses, fixed 24-byte prompt field, short labels (`USER: `/`GBT: `), and dataset
validation that rejects over-long examples.

## Generation speed
≈1 ms/bit (tiny) to ≈3 ms/bit (default) on 2 vCPUs without a KV cache [MEASURED]. The longest
answer (720 bits) took ≈2.1 s with the default model. Fine for a demo; a KV cache is optional.

## Early stopping and failure handling
* Early stop when an eval reaches 100 % train exact-match (saves time).
* If a run ends without learning, keep the logs and report it. Try in order: more steps (3000),
  then `lr 1e-3`, then a different seed. Never add rule-based responses.
