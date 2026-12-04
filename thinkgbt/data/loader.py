"""JSONL dataset loader and strict validator for ThinkGBT."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from thinkgbt.binary.encoder import text_to_bytes
from thinkgbt.binary.serialization import serialize_example
from thinkgbt.config import FormatConfig


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """Load a JSONL file, raising a clear ValueError naming the line on parse errors."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"JSONL file not found: {p}")

    rows: list[dict[str, Any]] = []
    with open(p, "r", encoding="utf-8") as f:
        for line_no, raw_line in enumerate(f, start=1):
            stripped = raw_line.strip()
            if not stripped:
                raise ValueError(f"{p}:{line_no}: empty line is not valid JSONL")
            try:
                obj = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{p}:{line_no}: invalid JSON ({exc})") from exc
            if not isinstance(obj, dict):
                raise ValueError(f"{p}:{line_no}: expected JSON object, got {type(obj).__name__}")
            rows.append(obj)
    return rows


def validate(
    rows: list[dict[str, Any]],
    cfg: FormatConfig | None = None,
    *,
    source_name: str = "dataset",
) -> list[dict[str, Any]]:
    """Validate dataset rows against ThinkGBT v0.1 format and length constraints."""
    fmt = cfg or FormatConfig()
    seen_prompts: set[str] = set()
    validated: list[dict[str, Any]] = []

    for idx, row in enumerate(rows, start=1):
        if "prompt" not in row or "response" not in row:
            raise ValueError(f"{source_name} line {idx}: missing 'prompt' or 'response'")

        prompt = row["prompt"]
        response = row["response"]

        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError(f"{source_name} line {idx}: 'prompt' must be a non-empty string")
        if not isinstance(response, str) or not response.strip():
            raise ValueError(f"{source_name} line {idx}: 'response' must be a non-empty string")

        if fmt.end_marker in prompt or fmt.end_marker in response:
            raise ValueError(
                f"{source_name} line {idx}: {fmt.end_marker!r} must not appear in prompt or response"
            )

        try:
            text_to_bytes(prompt)
            text_to_bytes(response)
            serialized = serialize_example(
                prompt,
                response,
                field_bytes=fmt.prompt_field_bytes,
                end_marker=fmt.end_marker,
                user_prefix=fmt.user_prefix,
                bot_prefix=fmt.bot_prefix,
            )
            n_bits = len(serialized.encode("utf-8", errors="strict")) * 8
        except UnicodeEncodeError as exc:
            raise ValueError(f"{source_name} line {idx}: invalid UTF-8 string ({exc})") from exc

        if n_bits > fmt.context_bits:
            raise ValueError(
                f"{source_name} line {idx}: serialized length {n_bits} bits exceeds "
                f"context_bits={fmt.context_bits} (prompt={prompt!r})"
            )

        if prompt in seen_prompts:
            raise ValueError(f"{source_name} line {idx}: duplicate prompt {prompt!r}")
        seen_prompts.add(prompt)

        validated.append({"prompt": prompt, "response": response})

    return validated


def validate_train_and_heldout(
    train_path: str | Path,
    heldout_path: str | Path,
    cfg: FormatConfig | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Load and validate both train and held-out JSONL files, enforcing disjoint prompts."""
    fmt = cfg or FormatConfig()
    train_rows = validate(load_jsonl(train_path), fmt, source_name=str(train_path))
    heldout_rows = validate(load_jsonl(heldout_path), fmt, source_name=str(heldout_path))

    train_prompts = {r["prompt"] for r in train_rows}
    for idx, r in enumerate(heldout_rows, start=1):
        if r["prompt"] in train_prompts:
            raise ValueError(
                f"{heldout_path} line {idx}: held-out prompt {r['prompt']!r} "
                f"must not appear in training file {train_path}"
            )
    return train_rows, heldout_rows
