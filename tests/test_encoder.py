from thinkgbt.binary.encoder import (
    bits_to_string,
    bytes_to_bits,
    text_to_bits,
    text_to_bytes,
)


def test_hello_exact_bits():
    assert text_to_bytes("Hello") == bytes([72, 101, 108, 108, 111])
    bits = text_to_bits("Hello")
    assert len(bits) == 40
    assert (
        bits_to_string(bits, group=8)
        == "01001000 01100101 01101100 01101100 01101111"
    )


def test_end_marker_exact_bits():
    assert text_to_bytes("<END>") == bytes([60, 69, 78, 68, 62])
    assert (
        bits_to_string(text_to_bits("<END>"), group=8)
        == "00111100 01000101 01001110 01000100 00111110"
    )


def test_msb_first_single_byte():
    assert bytes_to_bits(bytes([0x80])) == [1, 0, 0, 0, 0, 0, 0, 0]
    assert bytes_to_bits(bytes([0x01])) == [0, 0, 0, 0, 0, 0, 0, 1]
    assert bytes_to_bits(bytes([10])) == [0, 0, 0, 0, 1, 0, 1, 0]


def test_empty_string():
    assert text_to_bytes("") == b""
    assert text_to_bits("") == []
    assert bits_to_string([]) == ""
