# Implementation Notes — ThinkGBT v0.1

This document records implementation choices and verified hardware/environment notes for ThinkGBT v0.1.

## Environment & Python Version
- Python 3.14 was the default `py -3` on this machine, while Python 3.12 (`py -3.12`) is also installed.
- Per the master prompt ("Require 3.10–3.13; 3.11 or 3.12 is the safest choice"), `.ps1` scripts and `.venv` prefer Python 3.12 when available via `py -3.12`, falling back to `py -3` or `python` if its version is in `3.10..3.13`.

## Package & API Decisions
- `thinkgbt/binary/serialization.py`: `fit_prompt` replaces `\r`, `\n`, `\t` with spaces, strips outer whitespace, and if the UTF-8 byte length exceeds `field_bytes` (default 24), keeps the last `field_bytes` bytes and drops any leading UTF-8 continuation bytes (`(b & 0xC0) == 0x80`) so a multi-byte character is never split. `serialize_prompt` pads on the left with ASCII spaces (`0x20`) based on UTF-8 byte length so every serialized prompt is strictly 36 bytes (288 bits).
- `thinkgbt/binary/decoder.py`: `StreamingBitDecoder` uses `codecs.getincrementaldecoder("utf-8")(errors="replace")` and tracks raw bytes prior to `<END>` to compute `utf8_valid` strictly. It holds back any trailing suffix of decoded text that is a proper prefix of `end_marker` (`<`, `<E`, `<EN`, `<END`), releasing it on completion or once subsequent characters prove it is not `<END>`.
- `thinkgbt/training/train.py`: Uses `torch.optim.AdamW` with linear warmup followed by cosine decay to `min_lr_ratio * lr`. Note on LR scheduler: `scheduler.step()` is called after `optimizer.step()`. At `step=1` (0-indexed step 0), warmup multiplier is `1 / warmup_steps` (matching `feasibility_benchmark.py`).
- `thinkgbt/inference/generator.py` & `web/app.py`: In `meta` event payload, included `prompt_utf8_bytes` as specified in the master prompt (`PHASE 7`), plus `prompt_bytes` as an alias for compatibility if any inspector/client expects it. Wait — let's keep the exact schema from the master prompt (`prompt, fitted_prompt, serialized_prompt, prompt_utf8_bytes, prompt_bits, n_input_bits, model_status`).
- `thinkgbt/evaluation/acceptance.py`: Evaluates the 5 acceptance prompts, the 8 held-out prompts, and the 3 out-of-domain prompts using greedy decoding without modifying or filtering model output.
