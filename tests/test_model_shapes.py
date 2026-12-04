import pytest
import torch

from thinkgbt.config import ModelConfig
from thinkgbt.model.transformer import ThinkGBT


def test_model_output_shape_and_param_counts():
    default_cfg = ModelConfig(n_layer=2, n_head=4, d_model=64, context_bits=1024)
    default_model = ThinkGBT(default_cfg)
    assert default_model.num_parameters() == 165890

    tiny_cfg = ModelConfig(n_layer=1, n_head=2, d_model=32, context_bits=1024)
    tiny_model = ThinkGBT(tiny_cfg)
    assert tiny_model.num_parameters() == 45666

    x = torch.randint(0, 2, (3, 128), dtype=torch.long)
    logits = default_model(x)
    assert logits.shape == (3, 128, 2)


def test_model_config_enforces_binary_vocab_and_classes():
    with pytest.raises(ValueError):
        ModelConfig(vocab_size=256)
    with pytest.raises(ValueError):
        ModelConfig(n_classes=256)


def test_model_rejects_sequence_longer_than_context():
    cfg = ModelConfig(n_layer=1, n_head=2, d_model=32, context_bits=64)
    model = ThinkGBT(cfg)
    x = torch.zeros((1, 65), dtype=torch.long)
    with pytest.raises(ValueError, match="context_bits"):
        model(x)
