# ThinkGBT — References

Every major technical decision in this package points back to one of these sources.
Labels: **[ESTABLISHED]** = standard, widely used technique or official documentation.
**[RESEARCH]** = peer-reviewed or preprint research. **[EXPERIMENTAL]** = unreviewed community
project; treat its claims as anecdotal. **[MEASURED]** = our own benchmark in `research/benchmarks/`.

No benchmark number in this package comes from anywhere other than these sources or our own logs.

---

## A. Official documentation

| # | Title | Organisation | Date | URL | Relevant information | Why it matters to ThinkGBT |
|---|---|---|---|---|---|---|
| A1 | `codecs` — Codec registry and base classes | Python Software Foundation | current (Python 3 docs) | https://docs.python.org/3/library/codecs.html | `codecs.getincrementaldecoder(encoding)` returns an incremental decoder; `IncrementalDecoder.decode(obj, final=False)` keeps state between calls and must be called with `final=True` on the last call; error handlers `strict`, `replace` (U+FFFD), `ignore`. **[ESTABLISHED]** | Basis of the streaming decoder: partial multi-byte UTF-8 characters are buffered until complete, so the website never shows half a character. |
| A2 | Get Started / Previous versions (pip CPU wheels) | PyTorch Foundation | current | https://pytorch.org/get-started/locally/ and https://docs.pytorch.org/get-started/previous-versions/ | CPU-only wheels are installed with `--index-url https://download.pytorch.org/whl/cpu`; PyTorch on Windows supports Python 3.10–3.14. **[ESTABLISHED]** | Exact install command for a laptop with no NVIDIA GPU; avoids downloading CUDA libraries. |
| A3 | `torch.nn.functional.scaled_dot_product_attention` | PyTorch | current (2.x docs) | https://docs.pytorch.org/docs/main/generated/torch.nn.functional.scaled_dot_product_attention.html | `is_causal=True` applies a lower-triangular mask; a math (reference) implementation is used on CPU. **[ESTABLISHED]** | One-line, correct causal self-attention, so Antigravity does not hand-roll the mask. |
| A4 | `torch.set_num_threads` / CPU threading notes | PyTorch | current | https://docs.pytorch.org/docs/stable/generated/torch.set_num_threads.html and https://pytorch.org/docs/stable/notes/cpu_threading_torchscript_inference.html | Sets intra-op threads on CPU; must be called before running code; avoid oversubscription. **[ESTABLISHED]** | CPU training-speed knob for the i5-12450H; exposed as a config value. |
| A5 | Grokking PyTorch Intel CPU performance from first principles | PyTorch tutorials | updated Jan 2025 | https://pytorch.org/tutorials/intermediate/torchserve_with_ipex | Recommends avoiding logical (hyper-threaded) cores for deep-learning workloads. **[ESTABLISHED]** | Supports benchmarking thread counts equal to physical cores rather than all 12 logical threads. |
| A6 | Streaming Contents | Pallets (Flask) | current | https://flask.palletsprojects.com/patterns/streaming/ | Return a generator in a `Response` to stream; `stream_with_context` keeps the request context alive. **[ESTABLISHED]** | Backend side of token-by-token (byte-by-byte) streaming. |
| A7 | Server-Sent Events (SSE) | FastAPI (S. Ramírez) | FastAPI ≥ 0.135.0 | https://fastapi.tiangolo.com/tutorial/server-sent-events/ | `EventSourceResponse` + `yield`. **[ESTABLISHED]** | Considered as the alternative backend; Flask chosen for fewer moving parts (see `website_research.md`). |
| A8 | Using server-sent events / EventSource | MDN Web Docs | current | https://developer.mozilla.org/en-US/docs/Web/API/Server-sent_events/Using_server-sent_events | `text/event-stream` format; EventSource is one-directional. **[ESTABLISHED]** | Wire format for the stream. |
| A9 | Using readable streams | MDN Web Docs | current | https://developer.mozilla.org/docs/Web/API/Streams_API/Using_readable_streams | `fetch()` response bodies are `ReadableStream`s read with `getReader()`. **[ESTABLISHED]** | Lets the browser POST the prompt and still read an SSE-formatted stream (EventSource itself only issues GET without a body — see sse.js README, C3). |

## B. Research papers

| # | Title | Authors | Date | URL | Relevant information | Why it matters |
|---|---|---|---|---|---|---|
| B1 | Attention Is All You Need | Vaswani et al. | 2017 | https://arxiv.org/abs/1706.03762 | Original Transformer; scaled dot-product attention; sinusoidal and learned positional encodings perform similarly. **[ESTABLISHED]** | Foundation of the decoder block. |
| B2 | Character-Level Language Modeling with Deeper Self-Attention | Al-Rfou, Choe, Constant, Guo, Jones (Google AI), AAAI-19 | 2018 | https://arxiv.org/abs/1808.04444 | A 64-layer Transformer with fixed context beats RNNs on character-level LM; sub-word units must be learned "from scratch" and sequences are much longer. **[RESEARCH]** | Evidence that Transformers can learn below the word level — but also that finer units make modelling harder and sequences longer. Bits are 8× finer than bytes. |
| B3 | ByT5: Towards a token-free future with pre-trained byte-to-byte models | Xue et al. (Google Research), TACL 2022 | 2021/2022 | https://arxiv.org/abs/2105.13626 | Standard Transformer works on UTF-8 bytes with minimal changes; main drawback is longer sequences. **[RESEARCH]** | Closest established precedent: UTF-8 as the representation. ThinkGBT goes one level lower (bits). |
| B4 | MEGABYTE: Predicting Million-byte Sequences with Multiscale Transformers | Yu, Simig, Flaherty, Aghajanyan, Zettlemoyer, Lewis, NeurIPS 2023 | 2023 | https://arxiv.org/abs/2305.07185 | Patch-based global/local model makes long byte sequences tractable. **[RESEARCH]** | Future direction if ThinkGBT ever needs long contexts (e.g. a byte-patch global model + bit-level local model). Not needed for v0.1. |
| B5 | Beyond Language Models: Byte Models are Digital World Simulators (bGPT) | Wu, Tan, Wang, Wang, Li, Sun | Feb 2024 | https://arxiv.org/abs/2402.19155 | Next-*byte* prediction over arbitrary binary data. **[RESEARCH]** | Shows the "everything is bytes" framing; note it still predicts 256-way bytes, not bits. |
| B6 | TinyStories: How Small Can Language Models Be and Still Speak Coherent English? | Eldan & Li | 2023 | https://arxiv.org/abs/2305.07759 | Very small models can produce fluent text when the data distribution is narrow. **[RESEARCH]** | Justifies a narrow, curated dataset instead of general English. Dataset itself not used (see `dataset_research.md`). |
| B7 | Decoupled Weight Decay Regularization (AdamW) | Loshchilov & Hutter | 2017/2019 | https://arxiv.org/abs/1711.05101 | AdamW optimizer. **[ESTABLISHED]** | Optimizer choice. |
| B8 | On Layer Normalization in the Transformer Architecture (Pre-LN) | Xiong et al. | 2020 | https://arxiv.org/abs/2002.04745 | Pre-LN Transformers train stably with less warm-up sensitivity. **[ESTABLISHED]** | Pre-LN blocks chosen for stable tiny-model training. |
| B9 | The Curious Case of Neural Text Degeneration | Holtzman et al. | 2019 | https://arxiv.org/abs/1904.09751 | Discusses greedy vs. sampling decoding trade-offs. **[ESTABLISHED]** | Greedy chosen as default for a memorisation-style experiment; temperature kept as an option. |

## C. Code and community resources

| # | Title | Author | Date | URL | Relevant information | Why it matters |
|---|---|---|---|---|---|---|
| C1 | nanoGPT (`model.py`, `LICENSE`) | Andrej Karpathy, MIT licence | repo HEAD `3adf61e` fetched 2026-12-04 | https://github.com/karpathy/nanoGPT | Minimal GPT: `CausalSelfAttention`, `MLP`, `Block`, `GPT`; README shows a CPU run of a small char-level model (`--device=cpu --compile=False --n_layer=4 --n_embd=128 ...`). **[ESTABLISHED]** | Downloaded to `resources/downloaded_resources/nanogpt_reference/` as a *reading reference only*. ThinkGBT must not import it or any pretrained GPT-2 weights. |
| C2 | PureBit Transformer (model card) | OpenTransformer (Hugging Face) | n.d. | https://huggingface.co/OpenTransformer/purebit-transformer | Vocab 2, 6 layers, d_model 256, ~18M params on ~70 MB of text reports best loss 0.6863 vs 0.693 random, i.e. almost no learning. **[EXPERIMENTAL, unverified]** | Warning sign: bit-level modelling of *general* text is hard. Supports keeping the v0.1 task narrow. |
| C3 | sse.js README | nosco (GitHub) | n.d. | https://github.com/nosco/sse.js | States EventSource only supports no-payload GET requests and no custom headers. **[ESTABLISHED in practice]** | Why the frontend uses `fetch` + stream reader instead of `EventSource`. |
| C4 | BitTransformerLM (model card) | WCNegentropy (Hugging Face) | Aug 2025 | https://huggingface.co/WCNegentropy/BitTransformerLM | Another bit-native experiment; reports convergence on toy datasets only. **[EXPERIMENTAL, unverified]** | Further evidence that bit-level LMs are currently a toy-scale research area. |

## D. Datasets examined (not downloaded unless stated)

| # | Dataset | Licence | URL | Decision |
|---|---|---|---|---|
| D1 | TinyStories (roneneldan) | CDLA-Sharing-1.0; synthetic stories generated by GPT-3.5/GPT-4; full archive ≈1.6 GB | https://huggingface.co/datasets/roneneldan/TinyStories | **Not downloaded.** Stories, not conversations; irrelevant to greetings/identity; too large. |
| D2 | hexabot-smalltalk (Hexastack) | CC0-1.0 | https://huggingface.co/datasets/Hexastack/hexabot-smalltalk | **Not downloaded.** Intent-classification utterances (`text;intent;lang`) without responses. Could later supply extra prompt paraphrases (CC0 permits it). |
| D3 | SmallTalkDialogues (infinite-dataset-hub) | MIT; synthetic | https://huggingface.co/datasets/infinite-dataset-hub/SmallTalkDialogues | **Not downloaded.** Generic human small-talk; responses would contradict ThinkGBT's identity. |
| D4 | TinyData (wop) | not verified | https://huggingface.co/datasets/wop/TinyData | **Not downloaded.** Uses placeholders such as `.name.`; licence not verified. |

## E. Our own measurements

| # | Item | Location |
|---|---|---|
| E1 | Feasibility benchmark script | `research/benchmarks/feasibility_benchmark.py` |
| E2 | Raw logs | `research/benchmarks/logs/*.log` |
| E3 | Summary of results | `research/benchmarks/BENCHMARK_RESULTS.md` **[MEASURED]** |
