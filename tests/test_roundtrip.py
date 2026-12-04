import random

from thinkgbt.binary.decoder import StreamingBitDecoder, bits_to_text
from thinkgbt.binary.encoder import text_to_bits

FIXED_STRINGS = [
    "Hello",
    "ThinkGBT",
    "Hello ThinkGBT",
    "0123456789",
    "!?.,;:'\"()-",
    "a  b   c",
    "AbCdEf",
    "",
    "café",
    "€",
    "你好",
    "🙂",
    "<END>",
]


def test_fixed_roundtrips_and_streaming():
    for s in FIXED_STRINGS:
        bits = text_to_bits(s)
        assert bits_to_text(bits) == s

        # Streaming decoder (with empty end_marker so <END> itself can be round-tripped)
        dec = StreamingBitDecoder(end_marker="")
        streamed = []
        for bit in bits:
            ev = dec.push_bit(bit)
            if ev is not None:
                streamed.append(ev.text_delta)
        res = dec.finish()
        assert "".join(streamed) == s
        assert res.text == s
        assert res.utf8_valid is True


def test_random_roundtrips_200():
    rng = random.Random(42)
    alphabet = (
        [chr(c) for c in range(32, 127)]
        + ["é", "ü", "€", "你", "好", "🙂", "🚀", "—"]
    )
    for _ in range(200):
        length = rng.randint(0, 60)
        s = "".join(rng.choice(alphabet) for _ in range(length))
        bits = text_to_bits(s)
        assert bits_to_text(bits) == s

        dec = StreamingBitDecoder(end_marker="<END>")
        out = []
        for bit in bits:
            ev = dec.push_bit(bit)
            if ev is not None:
                out.append(ev.text_delta)
        res = dec.finish()
        assert res.text == s
        assert res.utf8_valid is True
