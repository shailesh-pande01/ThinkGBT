# ThinkGBT — Generative Binary Transformer (v0.1)

ThinkGBT is an experimental language model that reads and writes text **one bit at a time**.
Its input vocabulary is `{0, 1}`, its output layer predicts `0` or `1`, and it is trained from
scratch on a laptop CPU.

> We are not trying to build another ChatGPT. We are trying to prove that a tiny Transformer
> trained from scratch can generate short readable text by predicting binary bits one at a time.

## Current status
| Part | Status |
|---|---|
| Research, architecture decisions, references | ✅ done — [research/](file:///C:/ThinkGBT/research) |
| Custom training dataset (101 examples + 8 held-out) | ✅ done — [data/raw/](file:///C:/ThinkGBT/data/raw) |
| Feasibility benchmark (cloud CPU baseline) | ✅ done — [BENCHMARK_RESULTS.md](file:///C:/ThinkGBT/research/benchmarks/BENCHMARK_RESULTS.md) |
| Python package, training pipeline, Flask UI, tests | ✅ done — [thinkgbt/](file:///C:/ThinkGBT/thinkgbt), [web/](file:///C:/ThinkGBT/web), [tests/](file:///C:/ThinkGBT/tests) |
| Training & verification on this laptop (i5-12450H, CPU) | ✅ done — `101/101` train exact-match, `5/5` acceptance PASS, `32/32` pytest PASS |

## Quickstart (five commands)

```powershell
.\setup.ps1     # 1. create .venv, install CPU PyTorch + Flask/NumPy/Pytest, prepare data
.\train.ps1     # 2. train ThinkGBT from scratch (default config) + run acceptance report
.\test.ps1      # 3. run fast unit + integration tests (use .\test.ps1 -All for slow tests too)
.\run.ps1       # 4. launch the local website at http://127.0.0.1:5000
.\stop.ps1      # 5. stop the background website
```

If Windows PowerShell blocks script execution, run once:
```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```
(Or run any script with `powershell -ExecutionPolicy Bypass -File .\setup.ps1`.)

Optional interactive terminal chat:
```powershell
.\.venv\Scripts\python.exe -m thinkgbt.inference.cli --show-bits
```

## Measured results on this laptop

**Environment:** Windows 11, Intel Core i5-12450H (4 P-cores + 4 E-cores, 12 threads), 16 GB RAM, Python 3.12.10, PyTorch `2.15.0+cpu` (`cuda_available = False`).

### Thread-count benchmark (`tiny` 1L/2H/32d, 200 steps)
| Threads | Pure train time | ms/step | Steps/s |
|---:|---:|---:|---:|
| 1 | 38.62 s | 193.1 | 5.18 |
| **4** | **23.26 s** | **116.3** | **8.60** |
| 8 | 27.33 s | 136.7 | 7.32 |
| 12 | 32.02 s | 160.1 | 6.25 |

4 threads matches the 4 performance cores and was fastest, so `"num_threads": 4` is set in all [configs/](file:///C:/ThinkGBT/configs). See [thread_benchmark.md](file:///C:/ThinkGBT/reports/thread_benchmark.md).

### Default model training (`default` 2L/4H/64d, 165,890 params, 1,500 steps, 4 threads)
- **Wall time:** `1184.73 s` (`~19.7 min`, which includes the two intermediate 109-prompt greedy evaluations at steps 500 and 1000)
- **Final training loss:** `0.000003` (`bit_acc = 1.0000`)
- **Training exact-match:** **101 / 101** (up from `50/101` at step 500 and `97/101` at step 1000)
- **Held-out exact-match:** **2 / 8** (`"HI"` → `"Hi!"`, `"WHO ARE YOU?"` → `"I am ThinkGBT, an experimental AI model that generates text using binary predictions."`)
- **Automated tests (`.\test.ps1 -All`):** **32 / 32 passed** in `41.01 s`
- **Live web UI:** verified at `http://127.0.0.1:5000` streaming all 5 acceptance prompts bit-by-bit with the Binary inspector showing input/output bit streams and `<END>` markers.

### Acceptance table (greedy decoding, [acceptance_20261204_032509.json](file:///C:/ThinkGBT/reports/acceptance_20261204_032509.json))
| Test | Input | Decoded Output (from generated bits) | Bits | Time (ms) | Verdict |
|---|---|---|---:|---:|---|
| T1 | `Hello` | `Hello! How are you?` | 192 | 590.3 | **PASS** |
| T2 | `Hi` | `Hi!` | 64 | 191.4 | **PASS** |
| T3 | `Who are you?` | `I am ThinkGBT, an experimental AI model that generates text using binary predictions.` | 720 | 4833.0 | **PASS** |
| T4 | `What is your name?` | `My name is ThinkGBT.` | 200 | 785.4 | **PASS** |
| T5 | `What can you do?` | `I can respond to simple greetings and questions about myself.` | 528 | 2805.0 | **PASS** |

Bit counts include the 40 bits of the literal `<END>` marker (`00111100 01000101 01001110 01000100 00111110`).

### Limitations observed on held-out and out-of-domain prompts
- **Held-out paraphrases (`2/8` exact):** Unseen phrasings such as `"What is ur name?"` (`"I cm fine, thank you."`), `"Are you clever"` (`"I am f)ne, thank you."`), `"Hello again"`, `"bye bye"`, and `"What is Think GBT?"` frequently suffered single-bit flips, wrong intent selection, or corrupted characters (including invalid UTF-8 / control bytes).
- **Out-of-domain (`0/3`):** Prompts outside ThinkGBT's scope (`"What is 2+2?"`, `"Tell me a joke"`, `"Where is Paris?"`) produced corrupted/memorised fragments or hit the 1024-bit context limit.

## Headline architectural findings
* **It works end-to-end.** A 2-layer, 64-dim, 165,890-parameter bit-level Transformer trained from scratch on CPU learned all **101/101** training answers and generated readable text one bit at a time.
* **Fixed-offset alignment matters more than model size.** Right-aligning the prompt in a fixed 24-byte field so the response always starts at bit 288 lets learned absolute positions map directly to response byte/bit offsets. See [binary_language_model_research.md](file:///C:/ThinkGBT/research/binary_language_model_research.md).
* **Context must be 1024 bits.** The longest serialized example is 126 bytes (1008 bits).

## Folder guide
```
ThinkGBT/
├── thinkgbt/          # binary encoder/decoder, dataset, Transformer, training, inference, acceptance
├── web/               # Flask SSE server + offline HTML/CSS/JS chat UI + Binary inspector
├── configs/           # default.json, tiny.json, smoke.json
├── tests/             # 16 pytest modules (32 tests)
├── data/              # raw JSONL (101 train + 8 held-out), serialized preview, binary tensors
├── checkpoints/       # trained checkpoints (checkpoints/current.pt loaded by web UI)
├── reports/           # environment check, thread benchmark, training logs/CSVs, acceptance reports
├── research/          # research notes, references, benchmark + logs
├── documentation/     # overview, architecture, training, binary workflow
├── setup.ps1  train.ps1  test.ps1  run.ps1  stop.ps1
└── IMPLEMENTATION_NOTES.md
```

## Honesty notes
* Prompts, bits and predictions are binary. The network's weights and arithmetic are ordinary FP32.
* All training data was written for this project. No external dataset or pretrained model is used.
* Every response comes from the trained model's generated bits. There are no canned replies.
* With 101 examples, this demonstrates memorisation plus a little paraphrase generalisation, not understanding.
