import torch

from thinkgbt.config import ModelConfig
from thinkgbt.inference.generator import BitGenerator
from thinkgbt.model.transformer import ThinkGBT


def test_generation_determinism_budget_and_stream_consistency():
    torch.manual_seed(123)
    model = ThinkGBT(ModelConfig(n_layer=1, n_head=2, d_model=32, context_bits=512))
    gen = BitGenerator.from_model(model)

    events1 = list(gen.generate_stream("Hello", mode="greedy", max_new_bytes=6))
    events2 = list(gen.generate_stream("Hello", mode="greedy", max_new_bytes=6))

    assert events1[0]["event"] == "meta"
    assert events1[-1]["event"] == "done"

    done1 = events1[-1]["data"]
    done2 = events2[-1]["data"]
    assert done1["generated_bits"] == done2["generated_bits"]
    assert done1["response"] == done2["response"]
    assert done1["n_generated_bits"] <= 6 * 8

    raw_bits = done1["generated_bits"].replace(" ", "")
    assert set(raw_bits).issubset({"0", "1"})
    assert len(raw_bits) == done1["n_generated_bits"]

    byte_events = [e["data"] for e in events1 if e["event"] == "byte"]
    assert "".join(b["bits"] for b in byte_events) == raw_bits
    assert done1["stopped_by"] in ("end_marker", "max_bits", "context_full")
