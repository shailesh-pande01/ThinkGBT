import torch
import torch.nn.functional as F

from thinkgbt.binary.encoder import text_to_bits
from thinkgbt.binary.serialization import serialize_example, serialize_prompt
from thinkgbt.config import ModelConfig
from thinkgbt.inference.generator import BitGenerator
from thinkgbt.model.transformer import ThinkGBT


def test_overfit_single_example():
    torch.manual_seed(0)
    cfg = ModelConfig(n_layer=1, n_head=2, d_model=32, context_bits=512, dropout=0.0)
    model = ThinkGBT(cfg)

    prompt = "Hi"
    response = "Hi!"
    prompt_bits = text_to_bits(serialize_prompt(prompt))
    full_bits = text_to_bits(serialize_example(prompt, response))

    seq = torch.tensor(full_bits, dtype=torch.long)
    x = seq[:-1].unsqueeze(0)
    y = seq[1:].unsqueeze(0)
    mask = torch.zeros_like(y, dtype=torch.float32)
    mask[0, len(prompt_bits) - 1 :] = 1.0

    opt = torch.optim.AdamW(model.parameters(), lr=5e-3, weight_decay=0.0)
    model.train()
    for _ in range(300):
        logits = model(x)
        ce = F.cross_entropy(logits.view(-1, 2), y.view(-1), reduction="none")
        loss = (ce * mask.view(-1)).sum() / mask.sum()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

    gen = BitGenerator.from_model(model)
    out = gen.generate(prompt, mode="greedy", max_new_bytes=32)
    assert out["response"] == response
    assert out["stopped_by"] == "end_marker"
