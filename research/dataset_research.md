# Dataset research

## Requirement
50–200 short conversational examples: greetings, identity questions, ThinkGBT facts, short
simple-English answers, minimal punctuation, JSONL.

## External candidates checked (details and URLs in `references.md` §D)

| Dataset | Licence | Fit | Decision |
|---|---|---|---|
| TinyStories | CDLA-Sharing-1.0, ≈1.6 GB archive, GPT-generated stories | Stories, not dialogue; nothing about ThinkGBT | Not downloaded |
| hexabot-smalltalk | CC0-1.0 | Prompts + intent labels only, **no responses** | Not downloaded; possible paraphrase source for v0.2 |
| SmallTalkDialogues | MIT, synthetic | Generic human small talk; answers like "I love hiking" contradict ThinkGBT's identity | Not downloaded |
| TinyData | licence not verified | Placeholder tokens (`.name.`) | Not downloaded |

**Conclusion:** no external dataset contains what ThinkGBT must say about itself, and every
external answer would have to be rewritten anyway. Downloading one only to satisfy
"download something" would add licence obligations and noise. **No external training
data was downloaded.**

## Dataset created for ThinkGBT

| File | Rows | Origin |
|---|---|---|
| `data/raw/thinkgbt_conversations_v0.1.jsonl` | 101 | **Created specifically for ThinkGBT**: the prompt lists and the answers you specified were written out by Claude (the AI assistant that prepared this package) and are emitted deterministically by `data/scripts/make_dataset.py`. Nothing was scraped or downloaded. Review and edit freely. |
| `data/raw/thinkgbt_heldout_v0.1.jsonl` | 8 | **Created specifically for ThinkGBT**; prompts deliberately *not* in training, used only to measure generalisation |

Record schema:
```json
{"prompt": "Who are you?", "response": "I am ThinkGBT, an experimental AI model that generates text using binary predictions.", "intent": "who", "source": "created_for_thinkgbt"}
```
Only `prompt` and `response` are used by training. `intent` and `source` are metadata for
reports and must never reach the model or the inference path.

### Intents (11) and canonical responses
| Intent | # prompts | Response |
|---|---|---|
| greet_hi | 12 | Hi! |
| greet_hello | 12 | Hello! How are you? |
| how_are_you | 8 | I am fine, thank you. |
| who | 10 | I am ThinkGBT, an experimental AI model that generates text using binary predictions. |
| name | 10 | My name is ThinkGBT. |
| meaning | 9 | ThinkGBT stands for Generative Binary Transformer. |
| abilities | 9 | I can respond to simple greetings and questions about myself. |
| intelligent | 8 | I am a small experimental language model. I am still learning. |
| how_work | 6 | I predict one bit at a time. |
| thanks | 7 | You are welcome! |
| bye | 10 | Goodbye! |

Design choices:
* **One canonical answer per intent.** With ~100 examples a tiny model can memorise 11 answers
  far more reliably than 100 different ones.
* **Prompt variation** (case, `?`/`!`, short rewordings) teaches the model that the answer
  depends on the meaning of the prompt, not on one exact bit pattern.
* **ASCII only**, every prompt ≤ 24 bytes, every response ≤ 85 bytes, so each example fits the
  1024-bit context with the fixed-offset format (longest serialised example: 126 bytes = 1008 bits).
* No duplicates (checked by the generator).

## Serialisation (bit-level, no special tokens)
```
USER: <prompt right-aligned in a 24-byte field of spaces>\nGBT: <response><END>
```
Example (spaces shown as `·`):
```
USER: ······················Hi
GBT: Hi!<END>
```
* The whole string is UTF-8 encoded and turned into bits MSB-first; nothing else enters the model.
* The response always starts at byte 36 = **bit 288**.
* Prompts longer than 24 UTF-8 bytes are truncated at inference time, keeping the **last**
  24 bytes and never splitting a multi-byte character. This is a documented limitation of v0.1.
* `GBT:` replaces the longer `ASSISTANT:` label to save 48 bits per example. The website still
  calls the assistant "ThinkGBT".

## Extending the dataset
Add rows to the JSONL (or extend `INTENTS` in the generator) and re-run validation. The
validator must reject any example whose serialised length exceeds `context_bits`, any
non-UTF-8 text, any prompt that is empty after stripping, and any row containing `<END>` in
the prompt or response.
