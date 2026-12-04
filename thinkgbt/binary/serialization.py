"""Fixed-offset prompt and conversation serialization for ThinkGBT v0.1."""

from __future__ import annotations

END_MARKER = "<END>"
PROMPT_FIELD_BYTES = 24
USER_PREFIX = "USER: "
BOT_PREFIX = "\nGBT: "


def fit_prompt(prompt: str, field_bytes: int = PROMPT_FIELD_BYTES) -> str:
    """Normalize whitespace and keep the trailing `field_bytes` UTF-8 bytes safely."""
    cleaned = (
        prompt.replace("\r", " ")
        .replace("\n", " ")
        .replace("\t", " ")
        .strip()
    )
    raw = cleaned.encode("utf-8", errors="strict")
    if len(raw) > field_bytes:
        raw = raw[-field_bytes:]
        # Drop any leading UTF-8 continuation bytes (10xxxxxx) so no character is split.
        while raw and (raw[0] & 0b11000000) == 0b10000000:
            raw = raw[1:]
    return raw.decode("utf-8", errors="strict")


def serialize_prompt(
    prompt: str,
    field_bytes: int = PROMPT_FIELD_BYTES,
    user_prefix: str = USER_PREFIX,
    bot_prefix: str = BOT_PREFIX,
) -> str:
    """Serialize a prompt into a fixed-byte-offset header (36 bytes = 288 bits by default)."""
    p = fit_prompt(prompt, field_bytes=field_bytes)
    pad = field_bytes - len(p.encode("utf-8", errors="strict"))
    return user_prefix + (" " * pad) + p + bot_prefix


def serialize_example(
    prompt: str,
    response: str,
    field_bytes: int = PROMPT_FIELD_BYTES,
    end_marker: str = END_MARKER,
    user_prefix: str = USER_PREFIX,
    bot_prefix: str = BOT_PREFIX,
) -> str:
    """Serialize a full training example: fixed-offset prompt + response + <END>."""
    return (
        serialize_prompt(
            prompt,
            field_bytes=field_bytes,
            user_prefix=user_prefix,
            bot_prefix=bot_prefix,
        )
        + response
        + end_marker
    )
