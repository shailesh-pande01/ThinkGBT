import json
import sys
from pathlib import Path

import numpy as np
import torch

from thinkgbt.config import ModelConfig
from thinkgbt.inference.export_npz import export_pt_to_npz
from thinkgbt.inference.generator import BitGenerator
from thinkgbt.model.transformer import ThinkGBT
from web.app import create_app


def test_numpy_export_matches_pytorch_and_serves_web(tmp_path):
    cfg = ModelConfig(n_layer=1, n_head=2, d_model=32, context_bits=512)
    torch.manual_seed(7)
    model = ThinkGBT(cfg)
    pt_ckpt = tmp_path / "model.pt"
    torch.save(
        {
            "model_state": model.state_dict(),
            "model_config": {
                "vocab_size": 2,
                "n_classes": 2,
                "n_layer": 1,
                "n_head": 2,
                "d_model": 32,
                "ff_mult": 4,
                "context_bits": 512,
                "dropout": 0.0,
            },
            "format": {
                "prompt_field_bytes": 24,
                "end_marker": "<END>",
                "user_prefix": "USER: ",
                "bot_prefix": "\nGBT: ",
            },
            "step": 1,
        },
        pt_ckpt,
    )

    npz_ckpt = tmp_path / "model.npz"
    export_pt_to_npz(pt_ckpt, npz_ckpt)

    pt_gen = BitGenerator(pt_ckpt)
    np_gen = BitGenerator(npz_ckpt)

    # Verify full forward vs KV-cached forward match closely
    prompt_bits = [0, 1, 0, 1, 1, 0, 0, 1]
    assert np_gen._numpy_model is not None
    full_logits = np_gen._numpy_model.forward_last_logits(prompt_bits)
    kv_logits, cache = np_gen._numpy_model.init_kv_cache(prompt_bits[:-1])
    step_logits, _ = np_gen._numpy_model.step_kv_cache(prompt_bits[-1], len(prompt_bits) - 1, cache)
    assert np.allclose(full_logits, step_logits, atol=1e-5)

    r_pt = pt_gen.generate("Hello", mode="greedy", max_new_bytes=6)
    r_np = np_gen.generate("Hello", mode="greedy", max_new_bytes=6)
    assert r_np["generated_bits"] == r_pt["generated_bits"]
    assert r_np["response"] == r_pt["response"]

    # Verify Flask app works with .npz checkpoint directly
    app = create_app(checkpoint_path=npz_ckpt)
    client = app.test_client()
    assert client.get("/").status_code == 200
    status = client.get("/api/status").get_json()
    assert status["loaded"] is True
    assert status["params"] == model.num_parameters()

    resp = client.post("/api/generate", json={"prompt": "Hello", "mode": "temperature", "temperature": 0.8, "max_new_bytes": 4})
    assert resp.status_code == 200
    assert "event: done" in resp.get_data(as_text=True)

    # Verify api/index.py imports cleanly
    import api.index as vercel_entry
    assert vercel_entry.app is not None
