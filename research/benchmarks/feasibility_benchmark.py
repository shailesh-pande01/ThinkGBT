"""ThinkGBT feasibility benchmark (research artefact, NOT the production implementation).

Purpose: measure, on a real CPU, whether a tiny decoder-only Transformer with a 2-symbol
input vocabulary and a 2-class output can learn the ThinkGBT v0.1 dataset by next-bit
prediction, and how long that takes. Antigravity should implement the real project from
antigravity/ANTIGRAVITY_MASTER_PROMPT.md; this script only exists so the recommendations
in research/ are based on measurements rather than guesses.

Usage:
  python feasibility_benchmark.py --data ../../data/raw/thinkgbt_conversations_v0.1.jsonl \
      --heldout ../../data/raw/thinkgbt_heldout_v0.1.jsonl --layers 2 --heads 4 --dim 64 --steps 1500
"""
import argparse, json, math, time, codecs
try:
    import resource  # Unix only; peak-RAM reporting is skipped on Windows
except ImportError:
    resource = None
import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------------------------------------------------------------- binary utilities
END = "<END>"

def text_to_bits(s: str) -> list[int]:
    return [(b >> (7 - i)) & 1 for b in s.encode("utf-8") for i in range(8)]

def bits_to_bytes(bits: list[int]) -> bytes:
    n = len(bits) // 8 * 8
    return bytes(int("".join(map(str, bits[i:i + 8])), 2) for i in range(0, n, 8))

PROMPT_FIELD = 24  # bytes; used by the "aligned" format

def serialize(prompt: str, response: str | None, fmt: str) -> str:
    if fmt == "long":
        head = f"USER: {prompt}\nASSISTANT: "
    elif fmt == "aligned":
        # left-pad the prompt with spaces so the response always starts at the same bit offset
        p = prompt.encode("utf-8")[-PROMPT_FIELD:].decode("utf-8", "ignore")
        head = f"USER: {p.rjust(PROMPT_FIELD)}\nGBT: "
    else:  # compact
        head = f"USER: {prompt}\nGBT: "
    return head if response is None else head + response + END

# ---------------------------------------------------------------- model
class Block(nn.Module):
    def __init__(self, d, h, ff_mult):
        super().__init__()
        self.h = h
        self.ln1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)
        self.ln2 = nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, ff_mult * d), nn.GELU(), nn.Linear(ff_mult * d, d))

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.qkv(self.ln1(x)).split(C, dim=2)
        q, k, v = (t.view(B, T, self.h, C // self.h).transpose(1, 2) for t in (q, k, v))
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.proj(y.transpose(1, 2).contiguous().view(B, T, C))
        return x + self.ff(self.ln2(x))

class BitGPT(nn.Module):
    def __init__(self, layers, heads, dim, ctx, ff_mult=4):
        super().__init__()
        self.ctx = ctx
        self.bit_emb = nn.Embedding(2, dim)          # vocabulary = {0, 1}
        self.pos_emb = nn.Embedding(ctx, dim)        # learned absolute positions
        self.blocks = nn.ModuleList([Block(dim, heads, ff_mult) for _ in range(layers)])
        self.ln_f = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, 2)                # 2 output classes: bit 0 / bit 1
        self.apply(self._init)

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, 0.0, 0.02)
        if isinstance(m, nn.Linear) and m.bias is not None:
            nn.init.zeros_(m.bias)

    def forward(self, idx):
        T = idx.shape[1]
        x = self.bit_emb(idx) + self.pos_emb(torch.arange(T))
        for b in self.blocks:
            x = b(x)
        return self.head(self.ln_f(x))

# ---------------------------------------------------------------- data
def build(rows, fmt, ctx):
    seqs, masks = [], []
    for r in rows:
        prompt_bits = text_to_bits(serialize(r["prompt"], None, fmt))
        full = text_to_bits(serialize(r["prompt"], r["response"], fmt))
        assert len(full) <= ctx, f"example too long: {len(full)} bits > ctx {ctx}"
        m = [0] * (len(prompt_bits) - 1) + [1] * (len(full) - len(prompt_bits))  # loss on response bits only
        seqs.append(full); masks.append(m)
    return seqs, masks

def batchify(seqs, masks, idx):
    T = max(len(seqs[i]) for i in idx)
    x = torch.zeros(len(idx), T - 1, dtype=torch.long)
    y = torch.zeros(len(idx), T - 1, dtype=torch.long)
    w = torch.zeros(len(idx), T - 1)
    for j, i in enumerate(idx):
        s = torch.tensor(seqs[i]); n = len(s) - 1
        x[j, :n] = s[:-1]; y[j, :n] = s[1:]; w[j, :n] = torch.tensor(masks[i], dtype=torch.float)
    return x, y, w

@torch.no_grad()
def generate(model, prompt, fmt, max_bytes=100, temperature=0.0):
    bits = text_to_bits(serialize(prompt, None, fmt))
    start = len(bits)
    dec = codecs.getincrementaldecoder("utf-8")("replace")
    text = ""
    t0 = time.perf_counter()
    while len(bits) - start < max_bytes * 8 and len(bits) < model.ctx:
        logits = model(torch.tensor([bits]))[0, -1]
        if temperature <= 0:
            nb = int(logits.argmax())
        else:
            nb = int(torch.multinomial(F.softmax(logits / temperature, -1), 1))
        bits.append(nb)
        if (len(bits) - start) % 8 == 0:
            text += dec.decode(bits_to_bytes(bits[-8:]))
            if END in text:
                text = text[: text.index(END)]
                break
    return text, len(bits) - start, time.perf_counter() - t0

# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True); ap.add_argument("--heldout", required=True)
    ap.add_argument("--layers", type=int, default=2); ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--dim", type=int, default=64); ap.add_argument("--ctx", type=int, default=1024)
    ap.add_argument("--steps", type=int, default=1500); ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-3); ap.add_argument("--fmt", default="compact")
    ap.add_argument("--threads", type=int, default=0); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eval_every", type=int, default=500)
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    if a.threads: torch.set_num_threads(a.threads)
    rows = [json.loads(l) for l in open(a.data, encoding="utf-8")]
    held = [json.loads(l) for l in open(a.heldout, encoding="utf-8")]
    seqs, masks = build(rows, a.fmt, a.ctx)
    model = BitGPT(a.layers, a.heads, a.dim, a.ctx)
    nparams = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, betas=(0.9, 0.99), weight_decay=0.01)
    warm = 100
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(s, a.steps) / a.steps)))
    print(f"config layers={a.layers} heads={a.heads} dim={a.dim} ctx={a.ctx} fmt={a.fmt} params={nparams:,} "
          f"threads={torch.get_num_threads()} max_example_bits={max(map(len, seqs))}")
    g = torch.Generator().manual_seed(a.seed)
    t0 = time.perf_counter(); results = {}
    for step in range(1, a.steps + 1):
        idx = torch.randint(len(seqs), (a.batch,), generator=g).tolist()
        x, y, w = batchify(seqs, masks, idx)
        logits = model(x)
        loss = (F.cross_entropy(logits.view(-1, 2), y.view(-1), reduction="none") * w.view(-1)).sum() / w.sum()
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step()
        if step % 50 == 0 or step == 1:
            print(f"step {step:5d}  loss {loss.item():.4f}  elapsed {time.perf_counter()-t0:7.1f}s", flush=True)
        if step % a.eval_every == 0 or step == a.steps:
            model.eval()
            ok = sum(generate(model, r["prompt"], a.fmt)[0] == r["response"] for r in rows)
            hok = sum(generate(model, r["prompt"], a.fmt)[0] == r["response"] for r in held)
            model.train()
            print(f"  EVAL step {step}: train exact-match {ok}/{len(rows)}  held-out exact-match {hok}/{len(held)}", flush=True)
            results = {"step": step, "train_exact": ok, "heldout_exact": hok}
    train_time = time.perf_counter() - t0
    model.eval()
    print(f"\nTRAIN_TIME {train_time:.1f}s for {a.steps} steps ({train_time/a.steps*1000:.1f} ms/step)")
    for p in ["Hi", "Hello", "Who are you?", "What is your name?", "What can you do?", "Bye",
              "What does ThinkGBT mean?", "Are you intelligent?"] + [r["prompt"] for r in held]:
        txt, nbits, dt = generate(model, p, a.fmt)
        print(f"  {p!r:32} -> {txt!r}  ({nbits} bits, {dt:.2f}s)")
    peak_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 if resource else -1  # Linux: KiB -> MiB
    print(f"PEAK_RSS_MB {peak_mb:.0f}")
    print("RESULT", json.dumps({"peak_rss_mb": round(peak_mb),"layers": a.layers, "heads": a.heads, "dim": a.dim, "params": nparams,
                               "steps": a.steps, "train_time_s": round(train_time, 1), **results}))

if __name__ == "__main__":
    main()
