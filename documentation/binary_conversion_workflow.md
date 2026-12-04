# Binary conversion workflow

The encoder and decoder are **deterministic utilities**. They contain no learning and no
knowledge of responses. Only the Transformer generates new bits.

```
"Hello" ──UTF-8──▶ [72,101,108,108,111] ──8 bits each, MSB first──▶ 0100100001100101011011000110110001101111
```

## Encoder (`thinkgbt/binary/encoder.py`)

| Function | Behaviour |
|---|---|
| `text_to_bytes(text: str) -> bytes` | `text.encode("utf-8")` (strict; Python strings with lone surrogates raise) |
| `bytes_to_bits(data: bytes) -> list[int]` | For each byte `b`, bits `(b >> 7) & 1 … b & 1` (MSB first) |
| `text_to_bits(text) -> list[int]` | composition of the two |
| `bits_to_string(bits, group=8) -> str` | `"01001000 01100101"` for display |
| `serialize_prompt(prompt, cfg) -> str` | `"USER: " + fit_prompt(prompt).rjust(24) + "\nGBT: "` |
| `serialize_example(prompt, response, cfg) -> str` | `serialize_prompt(...) + response + "<END>"` |
| `fit_prompt(prompt, field_bytes=24) -> str` | strips surrounding whitespace, replaces `\r`/`\n`/`\t` with spaces, then if longer than 24 UTF-8 bytes keeps the **last** 24 bytes without splitting a character |

Reference examples (all verified in Python 3):

| Text | UTF-8 bytes | Bits |
|---|---|---|
| `Hello` | 72 101 108 108 111 | 01001000 01100101 01101100 01101100 01101111 |
| `<END>` | 60 69 78 68 62 | 00111100 01000101 01001110 01000100 00111110 |
| `\n` | 10 | 00001010 |
| `€` | 226 130 172 | 11100010 10000010 10101100 |
| `🙂` | 240 159 153 130 | 11110000 10011111 10011001 10000010 |

## Decoder (`thinkgbt/binary/decoder.py`)

| Function | Behaviour |
|---|---|
| `bits_to_bytes(bits) -> bytes` | groups of 8, MSB first; raises `ValueError` if `len % 8 != 0` or any value ∉ {0,1} |
| `bits_to_text(bits, errors="strict") -> str` | `bits_to_bytes(bits).decode("utf-8", errors)` |
| `class StreamingBitDecoder` | see below |

### `StreamingBitDecoder` — the piece the website relies on
```
push_bit(bit) -> StreamEvent | None
    accumulates bits; on every 8th bit forms a byte and returns
    StreamEvent(byte=int, bits="01001000", text_delta=str, ended=bool)
finish() -> FinalResult(text, raw_bytes, utf8_valid, ended_by_marker)
```
Internals:
1. `self._dec = codecs.getincrementaldecoder("utf-8")(errors="replace")`.
2. On each full byte: `piece = self._dec.decode(bytes([b]), final=False)`. A partial multi-byte
   character returns `""` and is held inside the codec (verified: `a€🙂` byte by byte yields
   `'a','','','€','','','','🙂'`).
3. Append `piece` to `self._text`. If `"<END>"` is in `self._text`: cut it (and everything after),
   set `ended=True`.
4. **Hold-back:** compute the longest suffix of `self._text` that is a proper prefix of `"<END>"`
   (`"<"`, `"<E"`, `"<EN"`, `"<END"`). Only text *before* that suffix is "safe" to show.
   `text_delta` = newly safe text since the last event.
5. `finish()`: `self._dec.decode(b"", final=True)` flushes; any trailing held-back text that never
   became `<END>` is released. `utf8_valid` = `raw_bytes_before_marker.decode("utf-8", "strict")`
   succeeds.
6. Trailing bits that do not form a full byte (only possible when generation stops on a bit
   budget) are reported in `FinalResult.dangling_bits` and ignored for text.

### Required round-trip tests
`Hello`, `ThinkGBT`, `Hello ThinkGBT`, `0123456789`, `!?.,;:'"()-`, `a  b   c` (multiple spaces),
`AbCdEf`, empty string, `café`, `€`, `你好`, `🙂`, `<END>`, and 200 random printable strings.
All must satisfy `bits_to_text(text_to_bits(s)) == s`, and the streaming decoder fed bit-by-bit
must reproduce `s` exactly.
