# Resource manifest

## Downloaded files

| Filename | Source URL | Purpose | Licence | Size | Required? | SHA-256 |
|---|---|---|---|---|---|---|
| `downloaded_resources/nanogpt_reference/nanogpt_model_reference.py` | https://raw.githubusercontent.com/karpathy/nanoGPT/master/model.py (repo HEAD `3adf61e`, fetched 2026-12-04) | Reading reference for a clean, minimal GPT implementation (attention, MLP, block layout, init). **Not imported, not executed, no weights.** ThinkGBT reimplements its own 2-class bit model. | MIT (Andrej Karpathy, 2022) | 16,345 B | Optional | `7c01703240dbec5d554527dc666e35b3df8391d0b117fddc07afcf325a21d11c` |
| `downloaded_resources/nanogpt_reference/LICENSE_nanoGPT_MIT.txt` | https://raw.githubusercontent.com/karpathy/nanoGPT/master/LICENSE | Licence that must accompany the file above | MIT | 1,072 B | Required if the file above is kept | `a59ec5cdb1c1e447e5266a014b3e7ded511f8d6e5a08931e931c87490ff821fe` |

That is the complete list. Total downloaded: **17.4 KB**.

## Deliberately not downloaded

| Item | Why not |
|---|---|
| Any pretrained model or checkpoint (GPT-2, nanoGPT, bGPT, PureBit, BitTransformerLM…) | Forbidden by the project rules |
| TinyStories and other datasets | Irrelevant or too large — see `research/dataset_research.md` |
| PyTorch wheel, Flask, etc. | Installed by `setup.ps1` with pip from official indexes (copies in the folder would be stale and platform-specific) |
| Research PDFs | Linked in `research/references.md`; keeping copies adds size and licence questions for no benefit |

## Install with pip (done by `setup.ps1`, Phase 1 of the master prompt)

| Package | Command | Source | Licence |
|---|---|---|---|
| PyTorch (CPU build) | `python -m pip install torch --index-url https://download.pytorch.org/whl/cpu` | download.pytorch.org (official) | BSD-3-Clause |
| Flask | `python -m pip install "flask>=3.0,<4"` | PyPI | BSD-3-Clause |
| NumPy | `python -m pip install "numpy>=1.26"` | PyPI | BSD-3-Clause |
| pytest | `python -m pip install "pytest>=8"` | PyPI | MIT |

Approximate disk use after setup: the PyTorch CPU wheel for Windows is a few hundred MB once
installed. Everything else is small. Checkpoints are ≈ 0.7–2 MB each.
