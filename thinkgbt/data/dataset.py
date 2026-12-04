"""PyTorch Dataset and dynamic-padding collate_fn for ThinkGBT."""

from __future__ import annotations

from pathlib import Path

import torch
from torch.utils.data import Dataset


class BitConversationDataset(Dataset):
    """Bit-level conversation dataset with fixed-offset response masks."""

    def __init__(
        self,
        bits: torch.Tensor,
        lengths: torch.Tensor,
        response_start: torch.Tensor,
    ) -> None:
        if bits.ndim != 2:
            raise ValueError(f"Expected 2D bits tensor [N, C], got shape {tuple(bits.shape)}")
        if len(bits) != len(lengths) or len(bits) != len(response_start):
            raise ValueError("Mismatched dataset tensor lengths")
        unique_vals = set(bits.unique().tolist())
        if not unique_vals.issubset({0, 1}):
            raise ValueError(f"Dataset bits must be in {{0, 1}}, got {unique_vals}")

        self.bits = bits
        self.lengths = lengths
        self.response_start = response_start

    @classmethod
    def from_pt(cls, path: str | Path) -> "BitConversationDataset":
        payload = torch.load(path, map_location="cpu", weights_only=True)
        return cls(
            bits=payload["bits"],
            lengths=payload["lengths"],
            response_start=payload["response_start"],
        )

    def __len__(self) -> int:
        return self.bits.shape[0]

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        length = int(self.lengths[idx].item())
        r_start = int(self.response_start[idx].item())
        if length < 2:
            raise ValueError(f"Sequence {idx} too short: length={length}")

        seq = self.bits[idx, :length].to(torch.long)
        x = seq[:-1]
        y = seq[1:]

        if not (x.min() >= 0 and x.max() <= 1 and y.min() >= 0 and y.max() <= 1):
            raise AssertionError("Non-binary values encountered in dataset item")

        mask = torch.zeros(length - 1, dtype=torch.float32)
        # Target y[t] corresponds to bit index t + 1 in the original sequence.
        # Loss applies to response + <END> bits, i.e. t + 1 >= r_start -> t >= r_start - 1.
        mask[r_start - 1 :] = 1.0
        return x, y, mask


def collate_fn(
    batch: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pad sequences dynamically to the longest example in the batch."""
    bsz = len(batch)
    max_len = max(item[0].shape[0] for item in batch)

    x_out = torch.zeros((bsz, max_len), dtype=torch.long)
    y_out = torch.zeros((bsz, max_len), dtype=torch.long)
    mask_out = torch.zeros((bsz, max_len), dtype=torch.float32)

    for i, (x, y, mask) in enumerate(batch):
        n = x.shape[0]
        x_out[i, :n] = x
        y_out[i, :n] = y
        mask_out[i, :n] = mask

    assert int(x_out.min()) >= 0 and int(x_out.max()) <= 1
    assert int(y_out.min()) >= 0 and int(y_out.max()) <= 1
    return x_out, y_out, mask_out
