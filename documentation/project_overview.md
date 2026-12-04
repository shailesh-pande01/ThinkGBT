# ThinkGBT — Project overview

**ThinkGBT (Generative Binary Transformer) v0.1** is an experiment, not a product.

**Question:** can a tiny Transformer, trained from scratch on a laptop CPU, produce short
readable answers by predicting **one bit at a time**?

```
User text ─▶ UTF-8 bytes ─▶ bits (0/1) ─▶ ThinkGBT Transformer ─▶ next bit ─▶ … ─▶ bits ─▶ bytes ─▶ UTF-8 text ─▶ website
                deterministic utilities                 the only learned part            deterministic utilities
```

## Scope of v0.1
* Knows only ~11 kinds of interaction: greetings, how-are-you, who/what are you, name, meaning
  of ThinkGBT, abilities, intelligence, how it works, thanks, goodbye.
* Single-turn: each prompt is answered independently.
* Prompts are limited to 24 UTF-8 bytes (longer prompts keep their last 24 bytes).
* Not intelligent, not general, not a ChatGPT replacement.

## What is genuinely bit-level, and what is not
| Bit-level | Not bit-level |
|---|---|
| Input vocabulary {0,1}; output classes {0,1}; training targets; generation loop | FP32 weights and arithmetic inside the network; the website's display of decoded text |

## Status at hand-off
* Research, dataset, documentation and the Antigravity implementation prompt: **done**.
* A feasibility benchmark was **actually run** (on a cloud CPU, not on the laptop) — see
  `research/benchmarks/BENCHMARK_RESULTS.md`.
* The real implementation (package, website, tests, scripts): **to be built by Antigravity**
  from `antigravity/ANTIGRAVITY_MASTER_PROMPT.md`.
* No model has been trained on the user's laptop yet; no training time on that laptop is claimed.

## Document map
| Question | Read |
|---|---|
| Why this architecture? | `documentation/architecture.md`, `research/architecture_research.md` |
| How does text become bits and back? | `documentation/binary_conversion_workflow.md` |
| How is it trained? | `documentation/training_workflow.md`, `research/training_research.md` |
| What data? | `research/dataset_research.md`, `data/dataset_manifest.json` |
| What did the benchmark show? | `research/benchmarks/BENCHMARK_RESULTS.md` |
| Sources | `research/references.md` |
