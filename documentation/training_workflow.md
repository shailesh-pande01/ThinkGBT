# Training workflow

```
data/raw/*.jsonl
   │  load + validate (thinkgbt.data.loader)
   ▼
serialise  "USER: <24-byte right-aligned prompt>\nGBT: <response><END>"
   │  UTF-8 → bits, MSB first (thinkgbt.binary)
   ▼
data/training/train_bits_v0.1.pt   [N, 1024] uint8 + lengths + response_start (=288)
   │  random batch of 16, padded to longest in batch
   ▼
x = bits[:-1], y = bits[1:], mask = 1 on response + <END> bits only
   │
   ▼
new randomly initialised ThinkGBT ──▶ logits [B,T,2] ──▶ masked cross-entropy ──▶ AdamW step
   │  every 25 steps: log loss / bit accuracy / time
   │  every 500 steps: greedy exact-match on all prompts, checkpoint
   ▼
checkpoints/<run>/final.pt  +  config.json  +  checkpoints/current.pt  →  website
reports/train_*.log / *.csv  →  reports/acceptance_*.md
```

## Commands (after Antigravity has built the project)
```powershell
.\setup.ps1                      # once
.\train.ps1 -Config smoke        # ~1 min pipeline check (quality irrelevant)
.\train.ps1                      # recommended run (default: 2 layers, 64 dims, 1500 steps)
.\train.ps1 -Config tiny         # your original 1-layer / 32-dim configuration
.\test.ps1
.\run.ps1                        # website at http://127.0.0.1:5000
.\stop.ps1
```

## Default hyper-parameters
| Setting | Value | Reason |
|---|---|---|
| Steps | 1500 (configurable; early stop at 100 % train exact-match; 30-min safety cap) | 600 steps reached 72/101 in the benchmark, 1500 reached 101/101 |
| Batch | 16 examples (≈ 9.5 k bits per batch on average) | small, fits easily in RAM |
| Optimiser | AdamW, β = (0.9, 0.99), weight decay 0.01 | B7 |
| LR | 3e-3, 100 warm-up steps, cosine decay to 0 | tiny models tolerate high LR |
| Grad clip | 1.0 | stability |
| Loss | cross-entropy over 2 classes, masked to response + `<END>` bits | prompt is always given |
| Threads | benchmark 1/4/8/12, keep the fastest | A4, A5 |

## What "success" means
* Loss falls from ≈ 0.69 (coin-flip) towards ≈ 0.
* Greedy generation reproduces the training answers exactly (exact-match counter).
* Held-out paraphrases: partial success is expected and should be reported honestly.

## If the model does not learn
Record it, then check the troubleshooting table in the master prompt (§10). Never replace
model output with hardcoded text.
