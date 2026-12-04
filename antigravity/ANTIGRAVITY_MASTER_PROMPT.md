# ANTIGRAVITY MASTER PROMPT — ThinkGBT v0.1 (Generative Binary Transformer)

> Give this entire file to Google Antigravity. It is self-contained: the research is done,
> the decisions are made, and the dataset already exists. Your job is to implement, test and
> run the project exactly as specified below. Where this prompt says MUST, it is a hard
> requirement. Where something is genuinely ambiguous, pick the simplest option that keeps
> the experiment honest, and write the decision into `IMPLEMENTATION_NOTES.md`.

---

## 0. Mission and non-negotiable rules

You are implementing **ThinkGBT v0.1**, an experimental *bit-level* generative language model,
plus its training pipeline, binary encoder/decoder and a local chat website.

The single scientific claim the project must demonstrate:

> A tiny decoder-only Transformer, trained from random initialisation on this laptop's CPU,
> receives a prompt as a stream of bits, predicts the response **one bit at a time**, and those
> bits decode (via UTF-8) into readable text.

Hard rules (violating any of these fails the project):

1. **Input vocabulary = exactly 2 symbols (0 and 1). Output layer = exactly 2 classes.**
   No byte-level (256-way) or word/sub-word tokens anywhere in the model.
2. **Trained from scratch.** No pretrained weights, no Hugging Face `transformers` models,
   no nanoGPT/GPT-2 checkpoints, no `torch.hub` downloads.
3. **No external AI.** No OpenAI/ChatGPT/Claude/Gemini or any other API, paid or free.
4. **No fake answers.** No dictionary lookup, no `if prompt == ...`, no similarity search over the
   dataset, no hardcoded or fallback replies — not in the backend, not in the frontend, not in
   the tests. Every response shown on the website MUST come from the model's generated bits.
   If no trained checkpoint exists, the website shows an error telling the user to run training.
5. **No special tokens.** Everything that enters the model is the UTF-8 bitstream of ordinary
   text. The end-of-response marker is the literal text `<END>`.
6. **Honest reporting.** If the model produces nonsense, record it as nonsense. Never claim a
   training run or test succeeded unless it actually ran.
7. **CPU only.** Install CPU wheels of PyTorch. Never require CUDA.
8. Work **only inside the project root** (the folder containing this `antigravity/` directory,
   on the user's machine `C:\ThinkGBT`). Do not delete or overwrite the existing files listed in §2
   except where this prompt says so.

---

## 1. Target machine

| Item | Value |
|---|---|
| Laptop | Lenovo IdeaPad Slim 3 |
| CPU | Intel Core i5-12450H (8 cores: 4 performance + 4 efficient, 12 threads) |
| RAM | 16 GB |
| GPU | Integrated only — **no CUDA** |
| OS | Windows 11 Home, PowerShell |
| User | Intermediate Python; must be able to run everything with the `.ps1` scripts |

---

## 2. What already exists in the project (read these first)

```
ThinkGBT/
├── README.md                                   ← project overview (update at the end, keep the honesty notes)
├── research/
│   ├── architecture_research.md                ← model decisions + rationale
│   ├── binary_language_model_research.md       ← why fixed-offset serialisation is required
│   ├── training_research.md                    ← hyper-parameters + measured timings
│   ├── dataset_research.md                     ← dataset design, serialisation format
│   ├── website_research.md                     ← Flask + streaming protocol + UI spec
│   ├── references.md                           ← all sources
│   └── benchmarks/
│       ├── feasibility_benchmark.py            ← single-file proof of concept (DO NOT import it from the app; reimplement cleanly)
│       ├── BENCHMARK_RESULTS.md                ← measured results you should be able to reproduce
│       └── logs/                               ← raw logs
├── data/
│   ├── raw/thinkgbt_conversations_v0.1.jsonl   ← 101 training examples (created for ThinkGBT)
│   ├── raw/thinkgbt_heldout_v0.1.jsonl         ← 8 held-out prompts (never train on these)
│   ├── processed/                              ← you write serialized previews here
│   ├── training/                               ← you write the binary training tensors here
│   ├── scripts/make_dataset.py                 ← regenerates the raw JSONL deterministically
│   └── dataset_manifest.json
├── resources/
│   ├── downloaded_resources/nanogpt_reference/ ← nanoGPT model.py + MIT licence, READING REFERENCE ONLY
│   └── resource_manifest.md
├── documentation/
│   ├── project_overview.md
│   ├── architecture.md
│   ├── training_workflow.md
│   └── binary_conversion_workflow.md          ← exact encoder/decoder contract (follow it)
└── antigravity/ANTIGRAVITY_MASTER_PROMPT.md   ← this file
```

`research/benchmarks/feasibility_benchmark.py` is a working, measured single-file prototype of
the model and training loop. Use it to understand the approach and to sanity-check your
results, but build the real package with the structure below, with tests and clean modules.

---

## 3. Final project layout you must produce

```
ThinkGBT/
├── thinkgbt/                      # Python package
│   ├── __init__.py                # __version__ = "0.1.0"
│   ├── config.py                  # dataclasses ModelConfig, TrainConfig, FormatConfig + JSON load/save
│   ├── binary/
│   │   ├── __init__.py
│   │   ├── encoder.py
│   │   ├── decoder.py             # incl. StreamingBitDecoder
│   │   └── serialization.py       # fit_prompt, serialize_prompt, serialize_example, END_MARKER
│   ├── data/
│   │   ├── __init__.py
│   │   ├── loader.py              # load + validate JSONL
│   │   ├── dataset.py             # BitConversationDataset, collate_fn
│   │   └── prepare.py             # CLI: writes data/processed + data/training
│   ├── model/
│   │   ├── __init__.py
│   │   └── transformer.py         # BitEmbedding, CausalSelfAttention, FeedForward, DecoderBlock, ThinkGBT
│   ├── training/
│   │   ├── __init__.py
│   │   └── train.py               # CLI training entry point
│   ├── inference/
│   │   ├── __init__.py
│   │   ├── generator.py           # BitGenerator (load checkpoint, generate, stream)
│   │   └── cli.py                 # interactive terminal chat
│   └── evaluation/
│       ├── __init__.py
│       └── acceptance.py          # runs PART-12 acceptance tests, writes reports
├── web/
│   ├── app.py                     # Flask app
│   ├── templates/index.html
│   └── static/{style.css, app.js}
├── configs/
│   ├── smoke.json                 # 1 layer, 2 heads, d=32, 60 steps
│   ├── tiny.json                  # 1 layer, 2 heads, d=32, 1500 steps
│   └── default.json               # 2 layers, 4 heads, d=64, 1500 steps   ← recommended
├── checkpoints/                   # created by training (git-ignored)
├── reports/                       # training logs + acceptance reports
├── tests/                         # pytest
├── setup.ps1  train.ps1  test.ps1  run.ps1  stop.ps1
├── requirements.txt
├── IMPLEMENTATION_NOTES.md        # your decisions + deviations
└── README.md
```

---

## PHASE 1 — Project initialisation

1. Inspect the project folder and confirm the files in §2 exist. Do not modify `data/raw/*.jsonl`.
2. Verify Python: `py -3 --version` (or `python --version`). Require **3.10–3.13**
   (PyTorch on Windows supports 3.10–3.14; 3.11 or 3.12 is the safest choice). If missing,
   stop and tell the user to install Python 3.12 from python.org with "Add to PATH" ticked.
3. Create a virtual environment at `.venv` (`py -3 -m venv .venv`).
4. Install dependencies **into the venv**:
   ```powershell
   .\.venv\Scripts\python.exe -m pip install --upgrade pip
   .\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   ```
5. `requirements.txt` (torch is installed separately above, from the CPU index, so it is **not**
   listed here — listing it would pull the default wheel):
   ```
   flask>=3.0,<4
   numpy>=1.26
   pytest>=8
   ```
   Nothing else. No `transformers`, `datasets`, `accelerate`, `tiktoken`, `sentencepiece`.
6. Verify PyTorch CPU: print `torch.__version__`, `torch.cuda.is_available()` (expected `False`),
   `torch.get_num_threads()`, and run a tiny matmul. Save the output to `reports/environment.txt`.
7. Create the folder structure in §3, a `.gitignore` (`.venv/`, `checkpoints/`, `__pycache__/`,
   `reports/*.log`), and `IMPLEMENTATION_NOTES.md`.

### `setup.ps1`
Must be idempotent and readable. It: checks Python version, creates `.venv` if missing, installs
torch from the CPU index and `requirements.txt`, runs the PyTorch CPU check, runs
`python -m thinkgbt.data.prepare`, and prints next steps. Start every `.ps1` with
`$ErrorActionPreference = "Stop"` and `Set-Location $PSScriptRoot`. Always call
`.\.venv\Scripts\python.exe` explicitly rather than relying on activation. If script execution is
blocked, the README must tell the user to run
`Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once (or `powershell -ExecutionPolicy Bypass -File .\setup.ps1`).

---

## PHASE 2 — Binary conversion system

Implement exactly the contract in `documentation/binary_conversion_workflow.md`. Summary:

### `thinkgbt/binary/encoder.py`
```python
def text_to_bytes(text: str) -> bytes            # text.encode("utf-8"), strict
def bytes_to_bits(data: bytes) -> list[int]      # MSB first, 8 bits per byte
def text_to_bits(text: str) -> list[int]
def bits_to_string(bits, group: int = 8) -> str  # "01001000 01100101"
```
`"Hello"` → bytes `[72, 101, 108, 108, 111]` → `01001000 01100101 01101100 01101100 01101111`.

### `thinkgbt/binary/decoder.py`
```python
def bits_to_bytes(bits) -> bytes          # ValueError if len % 8 or a value not in {0,1}
def bits_to_text(bits, errors="strict") -> str
@dataclass class StreamEvent:  byte: int; bits: str; text_delta: str; ended: bool
@dataclass class FinalResult:  text: str; raw_bytes: bytes; utf8_valid: bool; ended_by_marker: bool; dangling_bits: list[int]
class StreamingBitDecoder:
    def __init__(self, end_marker: str = "<END>"): ...
    def push_bit(self, bit: int) -> StreamEvent | None   # returns an event on every 8th bit
    def finish(self) -> FinalResult
```
Implementation requirements:
* Use `codecs.getincrementaldecoder("utf-8")(errors="replace")`; call `decode(bytes([b]), final=False)`
  per byte and `decode(b"", final=True)` in `finish()`. A partial multi-byte character must produce
  `""` until complete (never display half a character).
* Stop condition: when the accumulated decoded text contains `<END>`, cut it off and set `ended=True`.
* **Hold-back:** never emit a trailing fragment that is a proper prefix of `<END>`
  (`<`, `<E`, `<EN`, `<END`); emit it later if it turns out not to be the marker.
* `utf8_valid` = the raw bytes before the marker decode with `errors="strict"`.

### `thinkgbt/binary/serialization.py`
The serialisation format is **fixed-offset** and is the most important design decision of the
project — do not change it without reading `research/binary_language_model_research.md` §3
(the unaligned format failed to condition on the prompt in our benchmarks).
```python
END_MARKER = "<END>"
PROMPT_FIELD_BYTES = 24
def fit_prompt(prompt: str, field_bytes=24) -> str:
    # 1. replace \r \n \t with a space, collapse nothing else, strip outer whitespace
    # 2. if len(utf8) > field_bytes: keep the LAST field_bytes bytes, then drop any leading
    #    continuation bytes (0b10xxxxxx) so no character is split; decode strictly
    # 3. return the result (may be shorter than field_bytes)
def serialize_prompt(prompt: str) -> str:
    p = fit_prompt(prompt)
    pad = PROMPT_FIELD_BYTES - len(p.encode("utf-8"))      # pad by BYTES, not characters
    return "USER: " + " " * pad + p + "\nGBT: "
def serialize_example(prompt: str, response: str) -> str:
    return serialize_prompt(prompt) + response + END_MARKER
```
* `serialize_prompt(x)` is always exactly **36 bytes = 288 bits**, so every response starts at bit 288.
* Pad by UTF-8 **bytes** (not `str.rjust`, which counts characters) so non-ASCII prompts stay aligned.
* `fit_prompt` must be used identically in training and inference.

### Unit tests (`tests/test_encoder.py`, `tests/test_decoder.py`, `tests/test_serialization.py`)
* Round trips `text → bits → text` for: `Hello`, `ThinkGBT`, `Hello ThinkGBT`, `0123456789`,
  `!?.,;:'"()-`, `a  b   c`, `AbCdEf`, `""`, `café`, `€`, `你好`, `🙂`, `<END>`, plus 200 random
  strings (fixed seed) drawn from printable ASCII and some BMP/emoji characters.
* Exact bit patterns for `Hello`, `<END>`, `€`, `🙂` (see `documentation/binary_conversion_workflow.md`).
* `StreamingBitDecoder`: feeding `a€🙂` bit by bit yields deltas `a`, `€`, `🙂` and never a partial char.
* Marker: `Hi!<END>garbage` streams `Hi!` only, `ended=True`, and `<` is never emitted.
* Hold-back release: `a<b` streams `a<b` (the `<` is released once `b` arrives).
* Invalid UTF-8: bytes `0xFF 0x41` give text `"\ufffdA"` and `utf8_valid=False`, no exception.
* `bits_to_bytes` rejects 7 bits and rejects a value of 2.
* `serialize_prompt` is 288 bits for `"Hi"`, for a 24-byte prompt, for a 60-byte prompt, and for
  `"héllo"`; truncation never splits a multi-byte character.

---

## PHASE 3 — Dataset processing

### Loader (`thinkgbt/data/loader.py`)
`load_jsonl(path) -> list[dict]` and `validate(rows, cfg) -> list[dict]`. Validation errors
abort with a clear message naming the line. Rules:
* each line is valid JSON with non-empty string `prompt` and `response`;
* `<END>` must not appear in prompt or response;
* text must be encodable as UTF-8;
* `len(serialize_example(p, r).encode()) * 8 <= cfg.context_bits` (default 1024) — the longest
  current example is 126 bytes = **1008 bits**;
* no duplicate prompts; held-out prompts must not occur in the training file.
Extra keys (`intent`, `source`) are allowed but **must never be used by training or inference**.

### Prepare (`python -m thinkgbt.data.prepare`)
1. Load + validate both JSONL files.
2. Write `data/processed/serialized_preview.txt`: for each example, the serialised text
   (spaces visible as `·` in a second line), byte count, bit count, and the first 64 bits.
3. Build tensors and save to `data/training/train_bits_v0.1.pt`:
   * `bits`: `uint8` tensor `[N, context_bits]`, right-padded with 0;
   * `lengths`: `int16` `[N]` (bits of the full serialised example);
   * `response_start`: `int16` `[N]` (always 288);
   * plus a `meta` dict (format version, context_bits, prompt field, source file SHA-256).
4. Assert `bits.unique()` ⊆ {0, 1}. Print a summary (examples, max bits, mean bits, total bits).
5. Write `data/training/stats.json` with those numbers.

### Dataset + collate (`thinkgbt/data/dataset.py`)
* One example per row; **always starting at position 0** (no packing of several examples into one
  sequence — packing would destroy the fixed response offset).
* For an example of `L` bits: `x = bits[:L-1]`, `y = bits[1:L]`.
* Loss mask: `mask[t] = 1` iff target `y[t]` is a response or `<END>` bit, i.e. `t >= 288 - 1`;
  padding positions mask 0. (Training on prompt bits is pointless: the prompt is always given.)
* `collate_fn` pads to the longest example **in the batch** (dynamic padding — much faster than
  always padding to 1024) and returns `x: long [B,T]`, `y: long [B,T]`, `mask: float [B,T]`.
* Assert all `x`, `y` values ∈ {0,1}.

---

## PHASE 4 — Transformer (`thinkgbt/model/transformer.py`)

Write it from scratch with `torch.nn`. Pre-LayerNorm GPT-style decoder.

```python
@dataclass
class ModelConfig:
    vocab_size: int = 2          # MUST be 2 — assert in __init__
    n_classes: int = 2           # MUST be 2 — assert in __init__
    n_layer: int = 2
    n_head: int = 4
    d_model: int = 64
    ff_mult: int = 4
    context_bits: int = 1024
    dropout: float = 0.0
```
Modules:
* `BitEmbedding`: `nn.Embedding(2, d_model)`; `forward` asserts `idx.min() >= 0 and idx.max() <= 1`.
* Positional encoding: **learned absolute** `nn.Embedding(context_bits, d_model)`.
  Raise a clear error if `T > context_bits`.
* `CausalSelfAttention`: one `Linear(d, 3d)` for q,k,v, split into heads, use
  `torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=...)`,
  then output `Linear(d, d)`.
* `FeedForward`: `Linear(d, ff_mult*d) → GELU → Linear(ff_mult*d, d)`.
* `DecoderBlock`: `x = x + attn(ln1(x)); x = x + ff(ln2(x))`.
* `ThinkGBT`: embeddings → blocks → final `LayerNorm` → `Linear(d_model, 2)` → logits `[B, T, 2]`.
* Init: all `Linear` and `Embedding` weights `normal(0, 0.02)`, biases zero.
* Helpers: `num_parameters()`, `config` attribute, `@torch.no_grad() next_bit_logits(bits)`.

Expected parameter counts (check these in a test): `default` (2L/4H/64d/1024) = **165,890**;
`tiny` (1L/2H/32d/1024) = **45,666**.

---

## PHASE 5 — Training (`python -m thinkgbt.training.train --config configs/default.json`)

### Config files
`configs/default.json`
```json
{
  "run_name": "default",
  "model": {"n_layer": 2, "n_head": 4, "d_model": 64, "ff_mult": 4, "context_bits": 1024, "dropout": 0.0},
  "train": {"steps": 1500, "batch_size": 16, "lr": 0.003, "warmup_steps": 100, "min_lr_ratio": 0.0,
            "weight_decay": 0.01, "betas": [0.9, 0.99], "grad_clip": 1.0, "seed": 0,
            "num_threads": 0, "log_every": 25, "eval_every": 500, "checkpoint_every": 500,
            "early_stop_train_exact": 1.0, "max_minutes": 30},
  "data": {"train_file": "data/raw/thinkgbt_conversations_v0.1.jsonl",
           "heldout_file": "data/raw/thinkgbt_heldout_v0.1.jsonl"}
}
```
`configs/tiny.json`: same but `n_layer 1, n_head 2, d_model 32`.
`configs/smoke.json`: tiny model, `steps 60, eval_every 60, checkpoint_every 60` (must finish in
about a minute; it proves the pipeline runs, not that the model learns).
`num_threads: 0` means "leave PyTorch's default". CLI flags `--steps`, `--threads`, `--max-minutes`
override the file.

### Training loop requirements
1. Seed `random`, `numpy`, `torch`. `torch.set_num_threads(n)` **before** building the model if `n > 0`.
2. Build a **new, randomly initialised** `ThinkGBT`. Never load weights unless `--resume` is given.
3. Optimiser: `torch.optim.AdamW`; schedule: linear warm-up then cosine decay to `min_lr_ratio*lr`.
4. Each step: sample a random batch (with replacement, seeded generator), forward, masked loss
   `sum(CE(logits, y) * mask) / sum(mask)`, backward, clip grad norm, step.
5. Log every `log_every` steps: step, loss, bit accuracy on masked positions, lr, elapsed seconds,
   steps/s. Print to console **and** append to `reports/train_<run_name>_<timestamp>.log`.
   Also write `reports/train_<run_name>_<timestamp>.csv` (step, loss, bit_acc, lr, elapsed).
6. Every `eval_every` steps and at the end: greedy-generate a response for **every** training prompt
   and every held-out prompt; report exact-match counts (`train_exact`, `heldout_exact`).
   (This eval costs a few minutes on CPU for 109 prompts; allow `--no-eval` to skip intermediate evals.)
7. Early stop when `train_exact / N >= early_stop_train_exact` at an eval, or when
   `max_minutes` is exceeded (stop gracefully and save).
8. Checkpoints in `checkpoints/<run_name>/`:
   * `latest.pt` every `checkpoint_every` steps and at the end, and `final.pt` at the end:
     `{"model_state": ..., "model_config": asdict(cfg), "format": {"prompt_field_bytes": 24,
       "end_marker": "<END>", "user_prefix": "USER: ", "bot_prefix": "\nGBT: "},
       "train_config": ..., "step": ..., "final_loss": ..., "train_exact": ..., "heldout_exact": ...,
       "trained_at": ISO time, "train_seconds": ..., "torch_version": ..., "dataset_sha256": ...}`
   * `config.json` (human-readable copy of the above minus weights).
   * Also copy/link the final checkpoint to `checkpoints/current.pt` — this is what the website loads.
9. Print a final summary: parameters, steps, wall time, ms/step, final loss, exact-match scores,
   checkpoint path, and peak RAM (`psutil` is **not** a dependency: on Windows report it only if
   available, otherwise skip).

### Expected behaviour (measured — see `research/benchmarks/BENCHMARK_RESULTS.md`)
On a 2-vCPU cloud Xeon (2.3 GHz), the same model/data/hyper-parameters reached:
* `default` (2L/4H/64d), 1500 steps: train exact-match **101/101** in two separate runs; held-out **3/8 and 5/8** (two runs, slightly different held-out sets);
* `tiny` (1L/2H/32d), 1500 steps: 74/101 and 64/101 in two runs; 8/8 then 6/8 headline prompts — unstable.
* Pure training time on that 2-vCPU machine: ≈6.4 min (default) and ≈1.5 min (tiny), plus ≈1–2 min for the final evaluation.
The training time on the user's i5-12450H is **unknown until measured** — do not promise a figure;
measure it and write it in the README.

---

## PHASE 6 — Binary inference (`thinkgbt/inference/generator.py`)

```python
class BitGenerator:
    def __init__(self, checkpoint="checkpoints/current.pt", num_threads=0): ...  # model.eval()
    status -> dict   # loaded?, params, config, trained_at, step, train_exact, checkpoint path
    def generate_stream(self, prompt: str, mode="greedy", temperature=1.0,
                        max_new_bytes=100, seed=None) -> Iterator[dict]
    def generate(self, prompt: str, **kw) -> dict   # consumes the stream, returns the "done" payload
```
Pipeline (and nothing else): `prompt → fit_prompt → serialize_prompt → UTF-8 → bits → tensor
[1, 288] → loop { logits = model(bits)[0, -1] → choose bit → append → StreamingBitDecoder.push_bit }`.
* Greedy: `bit = argmax(logits)`. Temperature: `bit = multinomial(softmax(logits / T))`, `T ∈ [0.1, 1.5]`.
* Stop when: the decoder reports `<END>` (`stopped_by="end_marker"`), or `max_new_bytes*8` bits were
  generated (`"max_bits"`), or the sequence reaches `context_bits` (`"context_full"`).
* Run under `torch.inference_mode()`. No KV cache needed for v0.1 (measured ≈1–5 ms/bit on 1–2 cloud CPU threads); if you
  add one, it must give bit-identical greedy output to the no-cache path (test it).
* Yield events matching the website protocol (§PHASE 7): one `meta`, one `byte` per completed byte,
  one `done`. The `done` payload includes `generated_bits` (full string), `n_generated_bits`,
  `response`, `utf8_valid`, `stopped_by`, `duration_ms`, `bits_per_second`, `model: "trained"`.
* `python -m thinkgbt.inference.cli` — a terminal chat loop that prints the response and, with
  `--show-bits`, the bit streams.

The generator must contain **no** reference to the dataset file or any response text.

---

## PHASE 7 — Local website (Flask)

### Backend `web/app.py`
* `app = Flask(__name__)`; load `BitGenerator` once at start-up. If `checkpoints/current.pt` is
  missing, start anyway with status `"no_model"`.
* Routes:
  * `GET /` → `templates/index.html`.
  * `GET /api/status` → JSON status (model loaded?, params, layers, heads, d_model, context_bits,
    trained_at, steps, train_exact, heldout_exact, torch version, threads).
  * `POST /api/encode` `{text}` → `{utf8_bytes:[...], hex:"48 65 ...", bits:"01001000 ...", n_bits}`
    (pure encoder; used by the inspector, no model involved).
  * `POST /api/generate` `{prompt, mode, temperature, max_new_bytes}` → `text/event-stream`.
    Use a generator wrapped in `stream_with_context`, headers `Cache-Control: no-cache`,
    `X-Accel-Buffering: no`. Guard the model with a global `threading.Lock`; if busy, return HTTP 429
    `{"error": "ThinkGBT is already generating"}`. If no model: HTTP 503 with a message telling the
    user to run `train.ps1`. Validate input: non-empty, ≤ 500 characters.
  * SSE framing: `event: <name>\ndata: <json>\n\n`.
* Event payloads:
  * `meta`: `{prompt, fitted_prompt, serialized_prompt, prompt_utf8_bytes, prompt_bits, n_input_bits, model_status}`
  * `byte`: `{bits, byte, text_delta}`
  * `done`: as in PHASE 6
  * `error`: `{message}`
* Run on `http://127.0.0.1:5000` only (never `0.0.0.0`), `threaded=True`, `debug=False`.
  Write the PID to `reports/web.pid` so `stop.ps1` can stop it.

### Frontend (`templates/index.html`, `static/style.css`, `static/app.js`)
Vanilla HTML/CSS/JS. No frameworks, no CDN, no web fonts from the internet — must work offline.

Design: clean, modern, minimal; feels like an independent research project.
* Light background (`#f7f7f5`), dark text (`#1d1d1f`), a single accent (deep teal `#0f766e`),
  monospace (`ui-monospace, Consolas, monospace`) for every bit/byte display, system font stack for text.
* Header: wordmark **ThinkGBT** with a small `01` glyph, subtitle **Generative Binary Transformer**,
  status pill on the right (green dot "Model ready · 166k params" / amber "Loading" / grey
  "No trained model — run train.ps1"). Poll `/api/status` on load.
* Main column (max-width ~760 px): conversation; user bubbles right (accent background, white text),
  ThinkGBT bubbles left (white card, subtle border) labelled "ThinkGBT".
* Empty state: one sentence explaining what ThinkGBT is and that it only knows greetings and facts
  about itself — **no clickable example prompts that produce canned text** (example chips that just
  fill the input box are fine).
* Composer: auto-growing textarea, Send button, **Enter sends, Shift+Enter newline**, disabled while
  generating; a "generating…" indicator (three animated dots plus a live bit counter "312 bits").
* "Clear conversation" button (client-side only; the model is stateless — every prompt is answered
  independently; say so in a tooltip).
* Streaming: `fetch("/api/generate", {method:"POST", body: JSON})`, read `response.body.getReader()`,
  decode with `TextDecoder`, split on blank lines, parse `event:`/`data:`. Append `text_delta` to the
  bubble as it arrives. Never insert partial characters (the server already guarantees this).
* **Binary inspector** (collapsible `<details>` under each ThinkGBT reply, closed by default) showing:
  original prompt; fitted + serialised prompt (spaces shown as `·`); UTF-8 bytes (decimal and hex);
  binary encoded prompt grouped in bytes; number of input bits; generated binary output grouped in
  bytes, with the 40 `<END>` bits visually marked; decoded text; UTF-8 valid ✓/✗; stop reason;
  generation time; bits/second; model status. Each bit block has a Copy button.
* Settings (small gear popover): decoding `Greedy` (default) / `Temperature` + slider 0.1–1.5;
  max new bytes (default 100).
* Errors are shown inline in red with the server message. Never show invented text.
* Accessible: buttons have labels, focus styles visible, `aria-live="polite"` on the reply area.

---

## PHASE 8 — Testing (pytest, `tests/`)

| # | File | Must verify |
|---|---|---|
| 1 | `test_encoder.py` | exact bit patterns; MSB-first; empty string |
| 2 | `test_decoder.py` | `bits_to_bytes` validation; strict vs replace |
| 3 | `test_unicode.py` | `café`, `€`, `你好`, `🙂`; incremental decoder never emits partial chars |
| 4 | `test_roundtrip.py` | all strings in PHASE 2 + 200 random |
| 5 | `test_model_shapes.py` | input `[B,T]` long in {0,1} → logits `[B,T,2]`; vocab/classes asserted ==2; param counts 165,890 / 45,666; error if T > context |
| 6 | `test_model_rejects.py` | a token id of 2 raises |
| 7 | `test_next_bit.py` | **overfit test**: train the tiny model ~300 steps on ONE example (e.g. `Hi`→`Hi!`); greedy generation returns `Hi!` exactly. Mark `@pytest.mark.slow` if > 60 s |
| 8 | `test_causality.py` | changing bit t+1 does not change logits at positions ≤ t |
| 9 | `test_checkpoint.py` | save → load → identical logits; config round-trips; missing file → clear error |
| 10 | `test_generation.py` | with a fixed random model: greedy is deterministic; stops at `max_new_bytes`; output bits ∈ {0,1}; stream events are consistent with the `done` payload |
| 11 | `test_end_marker.py` | decoder stops at `<END>`; marker never shown; hold-back release |
| 12 | `test_dataset.py` | every example ≤ 1024 bits; response starts at bit 288 for all rows; mask covers exactly response+`<END>` bits; no non-binary values; held-out ∩ train = ∅ |
| 13 | `test_web.py` | Flask test client: `/api/status` JSON; `/api/encode` for `Hello`; `/api/generate` streams `meta`→`byte`*→`done` with a tiny random checkpoint written to a temp dir; 503 when no model; 400 on empty prompt |
| 14 | `test_no_cheating.py` | static checks: no `import transformers`, `openai`, `anthropic`, `google.generativeai`, `requests` in `thinkgbt/` or `web/`; the inference package and `web/` never open `data/raw`; none of the 11 canonical response strings appear in `thinkgbt/inference`, `web/` (static scan) |
| 15 | `test_end_to_end.py` (slow) | if `checkpoints/current.pt` exists: prompt `Hello` → pipeline runs end to end and returns a `done` payload with `model: "trained"` (asserts the pipeline, **not** the wording) |

`test.ps1` runs `pytest -q -m "not slow"` by default and `pytest -q` with `-All`.

---

## PHASE 9 — Acceptance tests and final execution

### Acceptance runner (`python -m thinkgbt.evaluation.acceptance`)
Runs the user's acceptance tests with the current checkpoint, greedy decoding:

| Test | Input | Target behaviour (not a guaranteed output) |
|---|---|---|
| 1 | `Hello` | a short readable greeting |
| 2 | `Hi` | a short readable greeting |
| 3 | `Who are you?` | identifies itself as ThinkGBT |
| 4 | `What is your name?` | `My name is ThinkGBT.` |
| 5 | `What can you do?` | short explanation of its limited capabilities |

Plus, for information, the 8 held-out prompts and 3 out-of-domain prompts (`What is 2+2?`,
`Tell me a joke`, `Where is Paris?`), which the model is *expected* to fail.

For every prompt record: original input; serialised input; encoded binary input; number of input
bits; generated binary output; decoded response; UTF-8 valid; stop reason; generation duration;
`generated_by: "trained ThinkGBT checkpoint <path> step <n>"`; and an automatic verdict:
* T1/T2: PASS if response is non-empty, ≤ 40 chars, valid UTF-8, and contains `hi`/`hello` (case-insensitive);
* T3: PASS if it contains `ThinkGBT`;
* T4: PASS if exactly `My name is ThinkGBT.`;
* T5: PASS if it contains `can` and is valid UTF-8.
These verdict rules are used **only for scoring the report**, never to alter or choose a response.

Write `reports/acceptance_<timestamp>.md` (readable table + the full bit strings in collapsible
sections) and `reports/acceptance_<timestamp>.json`. If the model produces nonsense, the report says
so. Print a one-line summary `Acceptance: 5/5 PASS` (or the honest number).

### PowerShell scripts
| Script | Does |
|---|---|
| `setup.ps1` | PHASE 1 steps + `prepare` |
| `train.ps1 [-Config default\|tiny\|smoke] [-Steps N] [-Threads N]` | runs training (default config `default`), then the acceptance runner; prints where the report is |
| `test.ps1 [-All]` | pytest |
| `run.ps1 [-Port 5000]` | starts the website in the background (`Start-Process` with the venv python, PID saved to `reports/web.pid`), waits until `/api/status` answers, opens the browser at `http://127.0.0.1:5000` |
| `stop.ps1` | stops the PID in `reports/web.pid` (and removes the file); prints a message if nothing is running |

The user must never need to edit Python to launch anything.

### Thread-count benchmark (do this once on the user's machine)
Run `train.ps1 -Config tiny -Steps 200` with `-Threads 1, 4, 8, 12`, record ms/step in
`reports/thread_benchmark.md`, then set the best value as `num_threads` in all configs. (PyTorch
recommends avoiding over-subscription; physical-core counts usually win. The i5-12450H has 8 physical cores.)

### Final run order (do it, don't just describe it)
1. `.\setup.ps1`
2. `.\test.ps1`  → all non-slow tests pass
3. `.\train.ps1 -Config smoke` → completes, produces a checkpoint (quality irrelevant)
4. thread benchmark (above)
5. `.\train.ps1` (default) → record wall time, final loss, exact-match
6. `.\test.ps1 -All`
7. `.\run.ps1` → manually try the 5 acceptance prompts in the browser and confirm the inspector
   shows the bits; then `.\stop.ps1`
8. Update `README.md` with the **measured** numbers from steps 5–7 and the acceptance table.

---

## 10. If things go wrong (do not "fix" by cheating)

| Symptom | Likely cause | Fix |
|---|---|---|
| Same output for every prompt, shifted | serialisation not fixed-offset (response not at bit 288) | check `serialize_prompt` length == 36 bytes for every prompt |
| Loss stalls ~0.69 | learning rate / masking bug; mask all zeros | print `mask.sum()`; check targets are shifted by one |
| Loss ≈ 0 but garbage at inference | train/inference serialisation differ, or prompt bits not passed | use the same `serialize_prompt`; generate from `len(prompt_bits)=288` |
| Output never ends | `<END>` not in training targets or mask | mask must include the 40 marker bits |
| Slow training | dynamic padding missing; too many threads | pad per batch; thread benchmark |
| Garbled paraphrases | expected: 101 examples, tiny model | report honestly; optional v0.2 ideas below |

Never solve a quality problem by adding rules, templates, retrieval or fallback text.

## 11. Optional v0.2 ideas (do NOT implement in v0.1 unless asked)
RoPE + bit-phase embedding instead of fixed-offset padding; KV cache; more paraphrases (the CC0
`Hexastack/hexabot-smalltalk` prompts could be adapted); multi-turn context; binary weights/activations.

## 12. Definition of done
* All non-slow tests pass; slow tests pass or their failure is explained.
* A checkpoint trained from scratch on this laptop exists; its training log and wall time are saved.
* The website streams answers generated bit by bit by that checkpoint, and the inspector shows the bits.
* `reports/acceptance_*.md` exists with honest results.
* README explains setup → train → test → run → stop in five commands and states the measured results
  and limitations.
