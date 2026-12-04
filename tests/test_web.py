import json

import torch

from thinkgbt.config import ModelConfig
from thinkgbt.model.transformer import ThinkGBT
from web.app import create_app


def _parse_sse(raw_text: str) -> list[tuple[str, dict]]:
    events = []
    for block in raw_text.strip().split("\n\n"):
        if not block.strip():
            continue
        ev_name = None
        data_line = None
        for line in block.splitlines():
            if line.startswith("event:"):
                ev_name = line[6:].strip()
            elif line.startswith("data:"):
                data_line = line[5:].strip()
        if ev_name and data_line:
            events.append((ev_name, json.loads(data_line)))
    return events


def test_web_routes_with_missing_and_temp_checkpoint(tmp_path):
    # 1. Missing model -> 503 on /api/generate, loaded=False on /api/status
    app_no_model = create_app(checkpoint_path=tmp_path / "missing.pt")
    client_empty = app_no_model.test_client()

    r_status = client_empty.get("/api/status")
    assert r_status.status_code == 200
    assert r_status.get_json()["loaded"] is False

    r_gen_503 = client_empty.post("/api/generate", json={"prompt": "Hello"})
    assert r_gen_503.status_code == 503

    r_enc = client_empty.post("/api/encode", json={"text": "Hello"})
    assert r_enc.status_code == 200
    enc_json = r_enc.get_json()
    assert enc_json["utf8_bytes"] == [72, 101, 108, 108, 111]
    assert enc_json["n_bits"] == 40

    # 2. Temp tiny checkpoint -> streams meta -> byte* -> done
    cfg = ModelConfig(n_layer=1, n_head=2, d_model=32, context_bits=512)
    model = ThinkGBT(cfg)
    ckpt = tmp_path / "tiny.pt"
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
        ckpt,
    )

    app_ready = create_app(checkpoint_path=ckpt)
    client = app_ready.test_client()

    assert client.get("/").status_code == 200
    assert client.get("/api/status").get_json()["loaded"] is True
    assert client.post("/api/generate", json={"prompt": "   "}).status_code == 400

    r_stream = client.post(
        "/api/generate",
        json={"prompt": "Hello", "mode": "greedy", "max_new_bytes": 4},
    )
    assert r_stream.status_code == 200
    events = _parse_sse(r_stream.get_data(as_text=True))
    assert events[0][0] == "meta"
    assert events[-1][0] == "done"
    assert all(ev[0] == "byte" for ev in events[1:-1])
    assert len(events[1:-1]) <= 4
