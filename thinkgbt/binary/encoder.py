"""Deterministic UTF-8 to bit-stream encoder."""

from __future__ import annotations

from typing import Iterable


def text_to_bytes(text: str) -> bytes:
    """Encode text strictly as UTF-8 bytes."""
    return text.encode("utf-8", errors="strict")


def bytes_to_bits(data: bytes) -> list[int]:
    """Convert bytes into MSB-first bits (8 bits per byte)."""
    return [(byte >> (7 - i)) & 1 for byte in data for i in range(8)]


def text_to_bits(text: str) -> list[int]:
    """Encode text to a list of MSB-first UTF-8 bits."""
    return bytes_to_bits(text_to_bytes(text))


def bits_to_string(bits: Iterable[int], group: int = 8) -> str:
    """Format a bit sequence for display, grouped by `group` bits (default 8)."""
    bit_chars = []
    for b in bits:
        if isinstance(b, bool) or int(b) not in (0, 1):
            raise ValueError(f"Expected bit in {{0, 1}}, got {b!r}")
        bit_chars.append(str(int(b)))
    raw = "".join(bit_chars)
    if group <= 0:
        return raw
    return " ".join(raw[i : i + group] for i in range(0, len(raw), group))
