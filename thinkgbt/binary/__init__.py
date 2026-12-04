"""Deterministic binary conversion utilities for ThinkGBT."""

from thinkgbt.binary.decoder import (
    FinalResult,
    StreamEvent,
    StreamingBitDecoder,
    bits_to_bytes,
    bits_to_text,
)
from thinkgbt.binary.encoder import (
    bits_to_string,
    bytes_to_bits,
    text_to_bits,
    text_to_bytes,
)
from thinkgbt.binary.serialization import (
    BOT_PREFIX,
    END_MARKER,
    PROMPT_FIELD_BYTES,
    USER_PREFIX,
    fit_prompt,
    serialize_example,
    serialize_prompt,
)

__all__ = [
    "BOT_PREFIX",
    "END_MARKER",
    "FinalResult",
    "PROMPT_FIELD_BYTES",
    "StreamEvent",
    "StreamingBitDecoder",
    "USER_PREFIX",
    "bits_to_bytes",
    "bits_to_string",
    "bits_to_text",
    "bytes_to_bits",
    "fit_prompt",
    "serialize_example",
    "serialize_prompt",
    "text_to_bits",
    "text_to_bytes",
]
