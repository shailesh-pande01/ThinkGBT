"""From-scratch bit-level decoder-only Transformer (vocab={0,1}, classes=2)."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from thinkgbt.config import ModelConfig


class BitEmbedding(nn.Module):
    """Embedding layer strictly for binary inputs {0, 1}."""

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.emb = nn.Embedding(2, d_model)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        if idx.numel() > 0:
            min_v = int(idx.min().item())
            max_v = int(idx.max().item())
            if min_v < 0 or max_v > 1:
                raise ValueError(
                    f"BitEmbedding expects binary inputs in {{0, 1}}, got range [{min_v}, {max_v}]"
                )
        return self.emb(idx)


class CausalSelfAttention(nn.Module):
    """Multi-head causal self-attention using PyTorch scaled_dot_product_attention."""

    def __init__(self, d_model: int, n_head: int, dropout: float = 0.0) -> None:
        super().__init__()
        if d_model % n_head != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_head ({n_head})")
        self.n_head = n_head
        self.d_model = d_model
        self.dropout = dropout
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, dim = x.shape
        q, k, v = self.qkv(x).split(dim, dim=2)
        head_dim = dim // self.n_head
        q = q.view(bsz, seq_len, self.n_head, head_dim).transpose(1, 2)
        k = k.view(bsz, seq_len, self.n_head, head_dim).transpose(1, 2)
        v = v.view(bsz, seq_len, self.n_head, head_dim).transpose(1, 2)

        drop_p = self.dropout if self.training else 0.0
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=drop_p)
        y = y.transpose(1, 2).contiguous().view(bsz, seq_len, dim)
        return self.proj(y)


class FeedForward(nn.Module):
    """Two-layer MLP with GELU activation."""

    def __init__(self, d_model: int, ff_mult: int = 4, dropout: float = 0.0) -> None:
        super().__init__()
        self.fc1 = nn.Linear(d_model, ff_mult * d_model)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(ff_mult * d_model, d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop(self.fc2(self.act(self.fc1(x))))


class DecoderBlock(nn.Module):
    """Pre-LayerNorm Transformer decoder block."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.d_model)
        self.attn = CausalSelfAttention(cfg.d_model, cfg.n_head, cfg.dropout)
        self.ln2 = nn.LayerNorm(cfg.d_model)
        self.ff = FeedForward(cfg.d_model, cfg.ff_mult, cfg.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))
        x = x + self.ff(self.ln2(x))
        return x


class ThinkGBT(nn.Module):
    """Tiny decoder-only Transformer operating strictly on 0/1 bit sequences."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        assert config.vocab_size == 2, f"vocab_size MUST be 2, got {config.vocab_size}"
        assert config.n_classes == 2, f"n_classes MUST be 2, got {config.n_classes}"
        self.config = config

        self.bit_emb = BitEmbedding(config.d_model)
        self.pos_emb = nn.Embedding(config.context_bits, config.d_model)
        self.drop = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList(
            [DecoderBlock(config) for _ in range(config.n_layer)]
        )
        self.ln_f = nn.LayerNorm(config.d_model)
        self.head = nn.Linear(config.d_model, config.n_classes)

        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        if idx.ndim != 2:
            raise ValueError(f"Expected 2D input [B, T], got shape {tuple(idx.shape)}")
        seq_len = idx.shape[1]
        if seq_len > self.config.context_bits:
            raise ValueError(
                f"Sequence length {seq_len} exceeds context_bits={self.config.context_bits}"
            )
        pos = torch.arange(seq_len, device=idx.device)
        x = self.drop(self.bit_emb(idx) + self.pos_emb(pos))
        for block in self.blocks:
            x = block(x)
        x = self.ln_f(x)
        return self.head(x)

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    @torch.no_grad()
    def next_bit_logits(self, bits: torch.Tensor | list[int]) -> torch.Tensor:
        """Return 2-class logits for the next bit given a 1D or 2D bit tensor/list."""
        if not isinstance(bits, torch.Tensor):
            bits_t = torch.tensor(bits, dtype=torch.long)
        else:
            bits_t = bits.to(dtype=torch.long)
        if bits_t.ndim == 1:
            bits_t = bits_t.unsqueeze(0)
            logits = self.forward(bits_t)
            return logits[0, -1]
        logits = self.forward(bits_t)
        return logits[:, -1]
