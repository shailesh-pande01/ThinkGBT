import torch

from thinkgbt.config import ModelConfig
from thinkgbt.model.transformer import ThinkGBT


def test_causal_masking_future_bit_does_not_affect_past_logits():
    torch.manual_seed(7)
    model = ThinkGBT(ModelConfig(n_layer=2, n_head=4, d_model=32, context_bits=64))
    model.eval()

    x1 = torch.randint(0, 2, (1, 24), dtype=torch.long)
    x2 = x1.clone()
    t = 12
    x2[0, t + 1 :] = 1 - x2[0, t + 1 :]  # flip all future bits after t

    with torch.no_grad():
        logits1 = model(x1)
        logits2 = model(x2)

    assert torch.allclose(logits1[:, : t + 1, :], logits2[:, : t + 1, :], atol=1e-6)
