"""CLI to validate raw JSONL files and write serialized previews and binary tensors."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import torch

from thinkgbt.binary.encoder import bits_to_string, text_to_bits
from thinkgbt.binary.serialization import serialize_example, serialize_prompt
from thinkgbt.config import FormatConfig
from thinkgbt.data.loader import validate_train_and_heldout


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def prepare_data(
    train_file: str | Path = "data/raw/thinkgbt_conversations_v0.1.jsonl",
    heldout_file: str | Path = "data/raw/thinkgbt_heldout_v0.1.jsonl",
    processed_dir: str | Path = "data/processed",
    training_dir: str | Path = "data/training",
    fmt: FormatConfig | None = None,
) -> dict[str, Any]:
    """Validate raw datasets, write serialized preview, and save binary training tensors."""
    fmt_cfg = fmt or FormatConfig()
    train_path = Path(train_file)
    heldout_path = Path(heldout_file)
    proc_path = Path(processed_dir)
    train_out_dir = Path(training_dir)
    proc_path.mkdir(parents=True, exist_ok=True)
    train_out_dir.mkdir(parents=True, exist_ok=True)

    train_rows, heldout_rows = validate_train_and_heldout(
        train_path, heldout_path, cfg=fmt_cfg
    )

    n_examples = len(train_rows)
    bits_tensor = torch.zeros((n_examples, fmt_cfg.context_bits), dtype=torch.uint8)
    lengths_tensor = torch.zeros((n_examples,), dtype=torch.int16)
    response_start_tensor = torch.zeros((n_examples,), dtype=torch.int16)

    preview_lines: list[str] = []
    for i, row in enumerate(train_rows):
        prompt_str = serialize_prompt(
            row["prompt"],
            field_bytes=fmt_cfg.prompt_field_bytes,
            user_prefix=fmt_cfg.user_prefix,
            bot_prefix=fmt_cfg.bot_prefix,
        )
        full_str = serialize_example(
            row["prompt"],
            row["response"],
            field_bytes=fmt_cfg.prompt_field_bytes,
            end_marker=fmt_cfg.end_marker,
            user_prefix=fmt_cfg.user_prefix,
            bot_prefix=fmt_cfg.bot_prefix,
        )
        prompt_bits = text_to_bits(prompt_str)
        full_bits = text_to_bits(full_str)
        full_bytes = len(full_str.encode("utf-8"))

        bits_tensor[i, : len(full_bits)] = torch.tensor(full_bits, dtype=torch.uint8)
        lengths_tensor[i] = len(full_bits)
        response_start_tensor[i] = len(prompt_bits)

        visible_spaces = full_str.replace(" ", "·").replace("\n", "\\n")
        first64 = bits_to_string(full_bits[:64], group=8)
        preview_lines.append(
            f"[{i + 1:03d}] bytes={full_bytes} bits={len(full_bits)} "
            f"response_start={len(prompt_bits)}\n"
            f"  text : {full_str!r}\n"
            f"  align: {visible_spaces}\n"
            f"  bits : {first64} ...\n"
        )

    unique_bits = set(bits_tensor.unique().tolist())
    assert unique_bits.issubset({0, 1}), f"Unexpected bit values: {unique_bits}"

    preview_file = proc_path / "serialized_preview.txt"
    with open(preview_file, "w", encoding="utf-8") as f:
        f.write("\n".join(preview_lines))

    train_sha = _sha256_file(train_path)
    heldout_sha = _sha256_file(heldout_path)
    pt_file = train_out_dir / "train_bits_v0.1.pt"
    payload = {
        "bits": bits_tensor,
        "lengths": lengths_tensor,
        "response_start": response_start_tensor,
        "meta": {
            "format_version": "0.1",
            "context_bits": fmt_cfg.context_bits,
            "prompt_field_bytes": fmt_cfg.prompt_field_bytes,
            "end_marker": fmt_cfg.end_marker,
            "user_prefix": fmt_cfg.user_prefix,
            "bot_prefix": fmt_cfg.bot_prefix,
            "response_start_bit": int(response_start_tensor[0].item()),
            "train_file": str(train_path.as_posix()),
            "train_sha256": train_sha,
            "heldout_file": str(heldout_path.as_posix()),
            "heldout_sha256": heldout_sha,
        },
    }
    torch.save(payload, pt_file)

    max_bits = int(lengths_tensor.max().item())
    min_bits = int(lengths_tensor.min().item())
    total_bits = int(lengths_tensor.sum().item())
    mean_bits = round(float(lengths_tensor.float().mean().item()), 2)

    stats = {
        "examples": n_examples,
        "heldout_examples": len(heldout_rows),
        "context_bits": fmt_cfg.context_bits,
        "response_start_bit": int(response_start_tensor[0].item()),
        "min_bits": min_bits,
        "max_bits": max_bits,
        "mean_bits": mean_bits,
        "total_bits": total_bits,
        "train_sha256": train_sha,
        "heldout_sha256": heldout_sha,
    }
    stats_file = train_out_dir / "stats.json"
    with open(stats_file, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)
        f.write("\n")

    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare binary dataset for ThinkGBT v0.1")
    parser.add_argument(
        "--train-file", default="data/raw/thinkgbt_conversations_v0.1.jsonl"
    )
    parser.add_argument(
        "--heldout-file", default="data/raw/thinkgbt_heldout_v0.1.jsonl"
    )
    parser.add_argument("--processed-dir", default="data/processed")
    parser.add_argument("--training-dir", default="data/training")
    parser.add_argument("--context-bits", type=int, default=1024)
    args = parser.parse_args()

    fmt = FormatConfig(context_bits=args.context_bits)
    stats = prepare_data(
        train_file=args.train_file,
        heldout_file=args.heldout_file,
        processed_dir=args.processed_dir,
        training_dir=args.training_dir,
        fmt=fmt,
    )
    print(
        f"Prepared {stats['examples']} training examples (+{stats['heldout_examples']} held-out): "
        f"min={stats['min_bits']} bits, max={stats['max_bits']} bits, "
        f"mean={stats['mean_bits']} bits, total={stats['total_bits']} bits."
    )


if __name__ == "__main__":
    main()
