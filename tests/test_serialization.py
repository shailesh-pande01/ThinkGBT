from thinkgbt.binary.encoder import text_to_bits
from thinkgbt.binary.serialization import fit_prompt, serialize_example, serialize_prompt


def test_serialize_prompt_fixed_288_bits():
    prompts = [
        "Hi",
        "123456789012345678901234",  # exactly 24 bytes
        "This is a much longer prompt that exceeds twenty-four bytes easily",
        "héllo",
        "🙂🙂🙂🙂🙂🙂🙂🙂",
    ]
    for p in prompts:
        s = serialize_prompt(p)
        b = s.encode("utf-8")
        assert len(b) == 36
        assert len(text_to_bits(s)) == 288


def test_fit_prompt_truncation_never_splits_multibyte():
    p = "a" + "€" + "b" * 22  # 1 + 3 + 22 = 26 bytes -> last 24 starts mid-'€'
    fitted = fit_prompt(p, field_bytes=24)
    assert len(fitted.encode("utf-8")) <= 24
    # Leading continuation bytes of '€' dropped, valid UTF-8 preserved
    assert fitted == "b" * 22

    # Normalizing whitespace
    assert fit_prompt("  hi\nthere\t!  ") == "hi there !"


def test_serialize_example_contains_end_marker():
    ex = serialize_example("Hi", "Hi!")
    assert ex.endswith("Hi!<END>")
    assert len(serialize_prompt("Hi").encode("utf-8")) == 36
