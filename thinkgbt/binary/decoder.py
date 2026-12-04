"""Deterministic bit-stream to UTF-8 decoder and streaming decoder."""

from __future__ import annotations

import codecs
from dataclasses import dataclass, field
from typing import Iterable


def _validate_bit(b: int) -> int:
    if isinstance(b, bool):
        raise ValueError(f"Expected bit 0 or 1, got bool {b!r}")
    try:
        iv = int(b)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Expected bit 0 or 1, got {b!r}") from exc
    if iv not in (0, 1):
        raise ValueError(f"Expected bit 0 or 1, got {b!r}")
    return iv


def bits_to_bytes(bits: Iterable[int]) -> bytes:
    """Convert an iterable of MSB-first bits (length multiple of 8) into bytes."""
    bit_list = [_validate_bit(b) for b in bits]
    if len(bit_list) % 8 != 0:
        raise ValueError(
            f"Bit length must be a multiple of 8, got {len(bit_list)}"
        )
    out = bytearray()
    for i in range(0, len(bit_list), 8):
        val = 0
        for bit in bit_list[i : i + 8]:
            val = (val << 1) | bit
        out.append(val)
    return bytes(out)


def bits_to_text(bits: Iterable[int], errors: str = "strict") -> str:
    """Decode an MSB-first bit sequence as UTF-8 text."""
    return bits_to_bytes(bits).decode("utf-8", errors=errors)


@dataclass
class StreamEvent:
    byte: int
    bits: str
    text_delta: str
    ended: bool


@dataclass
class FinalResult:
    text: str
    raw_bytes: bytes
    utf8_valid: bool
    ended_by_marker: bool
    dangling_bits: list[int] = field(default_factory=list)


class StreamingBitDecoder:
    """Incremental bit-by-bit UTF-8 decoder with <END> marker detection and hold-back."""

    def __init__(self, end_marker: str = "<END>") -> None:
        self.end_marker = end_marker
        self._end_marker_bytes = end_marker.encode("utf-8") if end_marker else b""
        self._dec = codecs.getincrementaldecoder("utf-8")(errors="replace")
        self._bit_buf: list[int] = []
        self._raw_bytes = bytearray()
        self._text = ""
        self._emitted_len = 0
        self._ended = False

    def _holdback_len(self, text: str) -> int:
        if not self.end_marker:
            return 0
        max_k = min(len(text), len(self.end_marker) - 1)
        for k in range(max_k, 0, -1):
            if self.end_marker.startswith(text[-k:]):
                return k
        return 0

    def push_bit(self, bit: int) -> StreamEvent | None:
        """Push one bit (0 or 1); returns a StreamEvent on every 8th bit."""
        b_val = _validate_bit(bit)
        self._bit_buf.append(b_val)
        if len(self._bit_buf) < 8:
            return None

        byte_bits = self._bit_buf
        self._bit_buf = []
        bits_str = "".join(str(x) for x in byte_bits)
        byte_val = 0
        for x in byte_bits:
            byte_val = (byte_val << 1) | x

        if self._ended:
            return StreamEvent(byte=byte_val, bits=bits_str, text_delta="", ended=True)

        self._raw_bytes.append(byte_val)
        piece = self._dec.decode(bytes([byte_val]), final=False)
        self._text += piece

        if self.end_marker and self.end_marker in self._text:
            idx = self._text.index(self.end_marker)
            self._text = self._text[:idx]
            if self._end_marker_bytes and self._raw_bytes.endswith(self._end_marker_bytes):
                del self._raw_bytes[-len(self._end_marker_bytes) :]
            self._ended = True
            safe_len = len(self._text)
        else:
            safe_len = len(self._text) - self._holdback_len(self._text)

        text_delta = self._text[self._emitted_len : safe_len]
        self._emitted_len = safe_len

        return StreamEvent(
            byte=byte_val,
            bits=bits_str,
            text_delta=text_delta,
            ended=self._ended,
        )

    def finish(self) -> FinalResult:
        """Flush incremental decoder and return FinalResult."""
        if not self._ended:
            tail = self._dec.decode(b"", final=True)
            self._text += tail
            if self.end_marker and self.end_marker in self._text:
                idx = self._text.index(self.end_marker)
                self._text = self._text[:idx]
                if self._end_marker_bytes and self._raw_bytes.endswith(self._end_marker_bytes):
                    del self._raw_bytes[-len(self._end_marker_bytes) :]
                self._ended = True

        raw = bytes(self._raw_bytes)
        try:
            raw.decode("utf-8", errors="strict")
            utf8_valid = True
        except UnicodeDecodeError:
            utf8_valid = False

        return FinalResult(
            text=self._text,
            raw_bytes=raw,
            utf8_valid=utf8_valid,
            ended_by_marker=self._ended,
            dangling_bits=list(self._bit_buf),
        )
