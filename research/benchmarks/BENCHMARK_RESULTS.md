# Feasibility benchmark results

**What was run:** `feasibility_benchmark.py` (a single-file prototype; not the production
implementation), trained from random initialisation on the ThinkGBT dataset.
**Where:** a cloud Linux container, Intel Xeon @ 2.30 GHz, **2 vCPUs**, 8 GB RAM, PyTorch 2.15.0,
FP32, CPU only. **Not** the user's laptop: timings on the i5-12450H are still to be measured
(it has more and faster cores, so it will probably be faster, but that is not guaranteed).
**Date:** 2026-12-04.

## Final confirmation runs (final dataset, nothing else running, 2 threads)

| Config | Params | Steps | Pure training time | ms/step | Final loss | Train exact-match | Held-out exact-match | Peak RSS |
|---|---|---|---|---|---|---|---|---|
| **default: 2 layers, 4 heads, d=64** | 165,890 | 1500 | **384 s (6.4 min)** | 256 | 0.0000 | **101 / 101** | 3 / 8 | 1.04 GB |
| tiny: 1 layer, 2 heads, d=32 | 45,666 | 1500 | **89 s (1.5 min)** | 59 | 0.0031 | 64 / 101 | 1 / 8 | 0.88 GB |

"Pure training time" excludes the final evaluation (greedy generation of 109 answers took
another ≈1.5 min for the 2-layer model). Logs: `logs/final_2L_64d_1500steps.log`,
`logs/final_1L_32d_1500steps.log`.

### Headline prompts (greedy decoding, default model)
| Prompt | Generated (decoded from generated bits) | Bits | Time |
|---|---|---|---|
| Hi | Hi! | 64 | 0.09 s |
| Hello | Hello! How are you? | 192 | 0.33 s |
| Who are you? | I am ThinkGBT, an experimental AI model that generates text using binary predictions. | 720 | 2.14 s |
| What is your name? | My name is ThinkGBT. | 200 | 0.38 s |
| What can you do? | I can respond to simple greetings and questions about myself. | 528 | 1.35 s |
| What does ThinkGBT mean? | ThinkGBT stands for Generative Binary Transformer. | 440 | 1.00 s |
| Are you intelligent? | I am a small experimental language model. I am still learning. | 536 | 1.45 s |
| Bye | Goodbye! | 104 | 0.18 s |

Bit counts include the 40 bits of `<END>`.

### Held-out prompts (never seen in training), default model
| Prompt | Output | Verdict |
|---|---|---|
| HI | Hi! | correct |
| Hello again | Hello! How are you? | correct |
| WHO ARE YOU? | I am ThinkGBT, an experimental AI model … | correct |
| What is ur name? | I am fine, thank you. | wrong intent, readable |
| what can u do | Hgllo! How are you? | wrong intent, one corrupted bit |
| bye bye | Yoim ebUsslmd`vh$simEmd`fqdmvencs`and uuentaonm qnout myself. | garbage |
| What is Think GBT? | I`am fuamkll&mvpdrimynu!l!ealkmag!`mddel. I am ctmlt learning. | garbage |
| Are you clever | Goodbye! | wrong intent, readable |

The tiny model failed on `Hi` in this run (garbage) and on `Are you intelligent?` (partially
corrupted), although it got all 8 headline prompts right in an earlier exploratory run. **The
tiny model is unstable from run to run; the 2-layer model is the recommended default.**

## Exploratory runs (how we got here)

| # | Format | Config | Steps | Threads | Result | Log |
|---|---|---|---|---|---|---|
| 1 | compact (variable offset) | 1L/2H/32d | 300 | 2 | 0/101; output identical for all prompts, shifted by prompt length | `exploratory/run_compact_1_32_300steps_CONSOLE_EXCERPT.log` |
| 2 | aligned, 32-byte field | — | — | — | rejected by validation: 1072 bits > 1024 | `exploratory/run_aligned_field32_FAILED_too_long.log` |
| 3 | compact (variable offset) | 2L/4H/64d | 600 | 1 | loss 0.357 at step 600 (still high; stopped) | `exploratory/run_compact_2_64.log` |
| 4 | **aligned, 24-byte field** | 2L/4H/64d | 600 | 1 | loss 0.0026; **72/101**, held-out 3/8 | `exploratory/run_aligned_2_64.log` |
| 5 | aligned | 2L/4H/64d | 1500 | 1 | **101/101**, held-out 5/8 | `exploratory/run_aligned_2_64_1500.log` |
| 6 | aligned | 1L/2H/32d | 1500 | 1 | 74/101, held-out 2/8, all 8 headline prompts correct | `exploratory/run_aligned_1_32_1500.log` |

Runs 3–6 ran two at a time on 2 vCPUs, so their timings are pessimistic. Runs 1–6 used the
first version of the dataset (two training prompts and one held-out prompt were 25 bytes and got
truncated to 24); the final runs used the corrected dataset.

## Conclusions
1. **The core experiment works:** a Transformer with a 2-symbol input and 2-class output, trained
   from scratch on CPU in minutes, produces exact, readable answers by generating bits one at a time.
2. **Fixed-offset serialisation is essential** for a tiny model with learned absolute positions
   (runs 1 and 3 vs. 4).
3. **2 layers / 64 dims / 1500 steps** reliably memorised all 101 examples (2 of 2 runs).
4. **Generalisation is limited:** 3–5 of 8 unseen paraphrases correct. That is expected with 101
   examples, and should be reported as such.
5. **Context:** 1024 bits is required (longest example 1008 bits); 512 or 768 would not fit.
6. Peak RAM ≈1 GB, mostly PyTorch itself; no memory problem on a 16 GB laptop.
