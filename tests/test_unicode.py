from thinkgbt.binary.decoder import StreamingBitDecoder, bits_to_text
from thinkgbt.binary.encoder import bits_to_string, text_to_bits, text_to_bytes


def test_euro_and_emoji_exact_bits():
    assert text_to_bytes("€") == bytes([226, 130, 172])
    assert bits_to_string(text_to_bits("€")) == "11100010 10000010 10101100"

    assert text_to_bytes("🙂") == bytes([240, 159, 153, 130])
    assert (
        bits_to_string(text_to_bits("🙂"))
        == "11110000 10011111 10011001 10000010"
    )


def test_unicode_roundtrips():
    for s in ["café", "€", "你好", "🙂"]:
        assert bits_to_text(text_to_bits(s)) == s


def test_streaming_decoder_never_emits_partial_multibyte_chars():
    dec = StreamingBitDecoder()
    deltas = []
    for bit in text_to_bits("a€🙂"):
        ev = dec.push_bit(bit)
        if ev is not None:
            deltas.append(ev.text_delta)
    res = dec.finish()
    assert deltas == ["a", "", "", "€", "", "", "", "🙂"]
    assert res.text == "a€🙂"
    assert res.utf8_valid is True
