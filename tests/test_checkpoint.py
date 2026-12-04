import pytest
import torch

from thinkgbt.config import ExperimentConfig, load_config, save_config
from thinkgbt.inference.generator import BitGenerator
from thinkgbt.model.transformer import ThinkGBT


def test_checkpoint_roundtrip_and_missing_error(tmp_path):
    cfg = load_config("configs/smoke.json")
    cfg_path = tmp_path / "cfg.json"
    save_config(cfg, cfg_path)
    cfg_reloaded = load_config(cfg_path)
    assert cfg_reloaded.to_dict() == cfg.to_dict()

    model = ThinkGBT(cfg.model)
    model.eval()
    ckpt_path = tmp_path / "ckpt.pt"
    torch.save(
        {
            "model_state": model.state_dict(),
            "model_config": cfg.to_dict()["model"],
            "format": {
                "prompt_field_bytes": 24,
                "end_marker": "<END>",
                "user_prefix": "USER: ",
                "bot_prefix": "\nGBT: ",
            },
            "step": 10,
        },
        ckpt_path,
    )

    gen = BitGenerator(checkpoint=ckpt_path)
    sample = torch.randint(0, 2, (1, 40), dtype=torch.long)
    with torch.no_grad():
        orig_logits = model(sample)
        loaded_logits = gen.model(sample)
    assert torch.allclose(orig_logits, loaded_logits)

    with pytest.raises(FileNotFoundError):
        BitGenerator(checkpoint=tmp_path / "does_not_exist.pt")
