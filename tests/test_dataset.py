import torch

from thinkgbt.binary.serialization import serialize_example, serialize_prompt
from thinkgbt.config import FormatConfig
from thinkgbt.data.dataset import BitConversationDataset, collate_fn
from thinkgbt.data.loader import validate_train_and_heldout


def test_dataset_constraints_alignment_and_mask():
    fmt = FormatConfig()
    train_rows, heldout_rows = validate_train_and_heldout(
        "data/raw/thinkgbt_conversations_v0.1.jsonl",
        "data/raw/thinkgbt_heldout_v0.1.jsonl",
        cfg=fmt,
    )
    assert len(train_rows) == 101
    assert len(heldout_rows) == 8

    train_prompts = {r["prompt"] for r in train_rows}
    held_prompts = {r["prompt"] for r in heldout_rows}
    assert train_prompts.isdisjoint(held_prompts)

    # Check every example fits in 1024 bits and starts response at bit 288
    n = len(train_rows)
    bits = torch.zeros((n, fmt.context_bits), dtype=torch.uint8)
    lengths = torch.zeros((n,), dtype=torch.int16)
    r_start = torch.zeros((n,), dtype=torch.int16)

    for i, r in enumerate(train_rows):
        p_bytes = serialize_prompt(r["prompt"]).encode("utf-8")
        assert len(p_bytes) * 8 == 288
        ex_bytes = serialize_example(r["prompt"], r["response"]).encode("utf-8")
        ex_bits = [(b >> (7 - j)) & 1 for b in ex_bytes for j in range(8)]
        assert len(ex_bits) <= 1024
        bits[i, : len(ex_bits)] = torch.tensor(ex_bits, dtype=torch.uint8)
        lengths[i] = len(ex_bits)
        r_start[i] = 288

    ds = BitConversationDataset(bits=bits, lengths=lengths, response_start=r_start)
    assert len(ds) == 101

    batch = [ds[0], ds[1], ds[2]]
    x, y, mask = collate_fn(batch)
    assert set(x.unique().tolist()).issubset({0, 1})
    assert set(y.unique().tolist()).issubset({0, 1})

    for j in range(len(batch)):
        length = int(lengths[j].item())
        assert mask[j, : 288 - 1].sum().item() == 0.0
        assert mask[j, 288 - 1 : length - 1].sum().item() == float(length - 288)
        if length - 1 < mask.shape[1]:
            assert mask[j, length - 1 :].sum().item() == 0.0
