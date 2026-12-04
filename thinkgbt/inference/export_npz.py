"""Export a PyTorch ThinkGBT checkpoint (.pt) to a pure-NumPy bundle (.npz)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch


def export_pt_to_npz(pt_path: str | Path, npz_path: str | Path) -> Path:
    """Convert a ThinkGBT .pt checkpoint into a compressed .npz archive."""
    src = Path(pt_path)
    dst = Path(npz_path)
    dst.parent.mkdir(parents=True, exist_ok=True)

    payload = torch.load(src, map_location="cpu", weights_only=False)
    metadata_bundle = {
        "model_config": payload["model_config"],
        "format": payload.get("format", {}),
        "metadata": {
            "step": payload.get("step"),
            "final_loss": payload.get("final_loss"),
            "train_exact": payload.get("train_exact"),
            "heldout_exact": payload.get("heldout_exact"),
            "trained_at": payload.get("trained_at"),
            "train_seconds": payload.get("train_seconds"),
            "torch_version": payload.get("torch_version"),
            "dataset_sha256": payload.get("dataset_sha256"),
        },
    }

    arrays: dict[str, np.ndarray] = {
        "__metadata_json__": np.array(json.dumps(metadata_bundle)),
    }
    for key, tensor in payload["model_state"].items():
        arrays[key] = tensor.detach().cpu().numpy().astype(np.float32)

    np.savez_compressed(dst, **arrays)
    return dst


def main() -> None:
    parser = argparse.ArgumentParser(description="Export ThinkGBT .pt checkpoint to .npz")
    parser.add_argument("--checkpoint", default="checkpoints/current.pt")
    parser.add_argument("--output", default="web/weights/thinkgbt_default.npz")
    args = parser.parse_args()
    out = export_pt_to_npz(args.checkpoint, args.output)
    print(f"Exported {args.checkpoint} -> {out} ({out.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
