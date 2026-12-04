import pytest
import torch

from thinkgbt.config import ModelConfig
from thinkgbt.model.transformer import ThinkGBT


def test_model_rejects_non_binary_token_id():
    model = ThinkGBT(ModelConfig(n_layer=1, n_head=2, d_model=32, context_bits=64))
    bad = torch.tensor([[0, 1, 2, 0]], dtype=torch.long)
    with pytest.raises(ValueError):
        model(bad)

    neg = torch.tensor([[0, -1, 1]], dtype=torch.long)
    with pytest.raises(ValueError):
        model(neg)
