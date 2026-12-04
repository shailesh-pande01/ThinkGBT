from pathlib import Path

import pytest

from thinkgbt.inference.generator import BitGenerator


@pytest.mark.slow
def test_end_to_end_trained_checkpoint():
    ckpt = Path("checkpoints/current.pt")
    if not ckpt.exists():
        pytest.skip("checkpoints/current.pt not present yet")

    gen = BitGenerator(checkpoint=ckpt)
    done = gen.generate("Hello", mode="greedy", max_new_bytes=100)
    assert done["model"] == "trained"
    assert isinstance(done["response"], str)
    assert done["n_generated_bits"] > 0
    assert set(done["generated_bits"].replace(" ", "")).issubset({"0", "1"})
