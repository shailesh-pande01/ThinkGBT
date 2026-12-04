import pytest

from thinkgbt.binary.decoder import StreamingBitDecoder, bits_to_bytes, bits_to_text
from thinkgbt.binary.encoder import bytes_to_bits


def test_bits_to_bytes_rejects_bad_length():
    with pytest.raises(ValueError):
        bits_to_bytes([0, 1, 0, 1, 0, 1, 0])


def test_bits_to_bytes_rejects_non_binary():
    with pytest.raises(ValueError):
        bits_to_bytes([0, 1, 2, 0, 0, 0, 0, 0])
    with pytest.raises(ValueError):
        bits_to_bytes([True, False, 0, 0, 0, 0, 0, 0])


def test_strict_vs_replace_invalid_utf8():
    bad_bits = bytes_to_bits(bytes([0xFF, 0x41]))
    with pytest.raises(UnicodeDecodeError):
        bits_to_text(bad_bits, errors="strict")
    assert bits_to_text(bad_bits, errors="replace") == "\ufffdA"


def test_streaming_invalid_utf8():
    dec = StreamingBitDecoder()
    for bit in bytes_to_bits(bytes([0xFF, 0x41])):
        dec.push_bit(bit)
    res = dec.finish()
    assert res.text == "\ufffdA"
    assert res.utf8_valid is False
    assert res.raw_bytes == bytes([0xFF, 0x41])
