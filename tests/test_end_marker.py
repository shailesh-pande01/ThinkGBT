from thinkgbt.binary.decoder import StreamingBitDecoder
from thinkgbt.binary.encoder import text_to_bits


def test_stops_at_end_marker_and_never_emits_prefix():
    dec = StreamingBitDecoder(end_marker="<END>")
    emitted = []
    ended_at = None
    for idx, bit in enumerate(text_to_bits("Hi!<END>garbage")):
        ev = dec.push_bit(bit)
        if ev is not None:
            emitted.append(ev.text_delta)
            assert "<" not in ev.text_delta
            if ev.ended and ended_at is None:
                ended_at = idx
    res = dec.finish()
    assert "".join(emitted) == "Hi!"
    assert res.text == "Hi!"
    assert res.ended_by_marker is True
    assert ended_at is not None


def test_holdback_release_when_not_marker():
    dec = StreamingBitDecoder(end_marker="<END>")
    deltas = []
    for bit in text_to_bits("a<b"):
        ev = dec.push_bit(bit)
        if ev is not None:
            deltas.append(ev.text_delta)
    res = dec.finish()
    assert deltas == ["a", "", "<b"]
    assert res.text == "a<b"
    assert res.ended_by_marker is False


def test_dangling_bits_reported():
    dec = StreamingBitDecoder()
    for bit in text_to_bits("A") + [1, 0, 1]:
        dec.push_bit(bit)
    res = dec.finish()
    assert res.text == "A"
    assert res.dangling_bits == [1, 0, 1]
