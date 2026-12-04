"""Pure-NumPy inference engine for ThinkGBT (no PyTorch dependency required)."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from thinkgbt.config import FormatConfig, ModelConfig


def _erf_approx(x: np.ndarray) -> np.ndarray:
    """Vectorized erf via Python's math.erf in float32 (exact to float32)."""
    flat = x.ravel()
    out = np.fromiter((math.erf(float(v)) for v in flat), dtype=np.float32, count=flat.size)
    return out.reshape(x.shape)


def _gelu(x: np.ndarray) -> np.ndarray:
    """Exact Gaussian Error Linear Unit matching torch.nn.GELU()."""
    inv_sqrt2 = np.float32(1.0 / math.sqrt(2.0))
    return np.float32(0.5) * x * (np.float32(1.0) + _erf_approx(x * inv_sqrt2))


def _layer_norm(x: np.ndarray, weight: np.ndarray, bias: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    """LayerNorm over the last dimension matching torch.nn.LayerNorm."""
    mean = x.mean(axis=-1, keepdims=True)
    var = np.var(x, axis=-1, keepdims=True)
    normed = (x - mean) / np.sqrt(var + np.float32(eps))
    return normed * weight + bias


def _softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    x_max = np.max(x, axis=axis, keepdims=True)
    e = np.exp(x - x_max)
    return e / np.sum(e, axis=axis, keepdims=True)


class NumpyThinkGBT:
    """Pure-NumPy decoder-only Transformer matching ThinkGBT weights."""

    def __init__(self, config: ModelConfig, weights: dict[str, np.ndarray]) -> None:
        self.config = config
        self.weights = {k: np.asarray(v, dtype=np.float32) for k, v in weights.items()}
        self._num_params = int(sum(v.size for v in self.weights.values()))

    def num_parameters(self) -> int:
        return self._num_params

    def forward_last_logits(self, bits: list[int] | np.ndarray) -> np.ndarray:
        """Compute 2-class logits at the final token position (no KV cache)."""
        idx = np.asarray(bits, dtype=np.int64)
        if idx.ndim != 1:
            raise ValueError(f"Expected 1D bit array, got shape {idx.shape}")
        seq_len = int(idx.shape[0])
        if seq_len == 0:
            raise ValueError("Input sequence must be non-empty")
        if seq_len > self.config.context_bits:
            raise ValueError(
                f"Sequence length {seq_len} exceeds context_bits={self.config.context_bits}"
            )
        if int(idx.min()) < 0 or int(idx.max()) > 1:
            raise ValueError("BitEmbedding expects binary inputs in {0, 1}")

        w = self.weights
        x = w["bit_emb.emb.weight"][idx] + w["pos_emb.weight"][:seq_len]
        n_head = self.config.n_head
        d_model = self.config.d_model
        head_dim = d_model // n_head
        scale = np.float32(1.0 / math.sqrt(head_dim))

        mask = np.triu(np.full((seq_len, seq_len), -np.inf, dtype=np.float32), k=1)

        for i in range(self.config.n_layer):
            p = f"blocks.{i}"
            h = _layer_norm(x, w[f"{p}.ln1.weight"], w[f"{p}.ln1.bias"])
            qkv = h @ w[f"{p}.attn.qkv.weight"].T + w[f"{p}.attn.qkv.bias"]
            q, k, v = np.split(qkv, 3, axis=-1)
            q = q.reshape(seq_len, n_head, head_dim).transpose(1, 0, 2)
            k = k.reshape(seq_len, n_head, head_dim).transpose(1, 0, 2)
            v = v.reshape(seq_len, n_head, head_dim).transpose(1, 0, 2)

            scores = (q @ k.transpose(0, 2, 1)) * scale + mask
            attn = _softmax(scores, axis=-1)
            y = (attn @ v).transpose(1, 0, 2).reshape(seq_len, d_model)
            x = x + (y @ w[f"{p}.attn.proj.weight"].T + w[f"{p}.attn.proj.bias"])

            h2 = _layer_norm(x, w[f"{p}.ln2.weight"], w[f"{p}.ln2.bias"])
            ff = _gelu(h2 @ w[f"{p}.ff.fc1.weight"].T + w[f"{p}.ff.fc1.bias"])
            ff = ff @ w[f"{p}.ff.fc2.weight"].T + w[f"{p}.ff.fc2.bias"]
            x = x + ff

        x_last = _layer_norm(x[-1:], w["ln_f.weight"], w["ln_f.bias"])
        logits = x_last @ w["head.weight"].T + w["head.bias"]
        return logits[0]

    def init_kv_cache(self, prompt_bits: list[int] | np.ndarray) -> tuple[np.ndarray, list[tuple[np.ndarray, np.ndarray]]]:
        """Prefill KV cache for prompt_bits and return (last_logits, kv_cache)."""
        idx = np.asarray(prompt_bits, dtype=np.int64)
        seq_len = int(idx.shape[0])
        if seq_len == 0:
            raise ValueError("Input sequence must be non-empty")
        if seq_len > self.config.context_bits:
            raise ValueError(
                f"Sequence length {seq_len} exceeds context_bits={self.config.context_bits}"
            )
        if int(idx.min()) < 0 or int(idx.max()) > 1:
            raise ValueError("BitEmbedding expects binary inputs in {0, 1}")

        w = self.weights
        x = w["bit_emb.emb.weight"][idx] + w["pos_emb.weight"][:seq_len]
        n_head = self.config.n_head
        d_model = self.config.d_model
        head_dim = d_model // n_head
        scale = np.float32(1.0 / math.sqrt(head_dim))
        mask = np.triu(np.full((seq_len, seq_len), -np.inf, dtype=np.float32), k=1)

        kv_cache: list[tuple[np.ndarray, np.ndarray]] = []
        for i in range(self.config.n_layer):
            p = f"blocks.{i}"
            h = _layer_norm(x, w[f"{p}.ln1.weight"], w[f"{p}.ln1.bias"])
            qkv = h @ w[f"{p}.attn.qkv.weight"].T + w[f"{p}.attn.qkv.bias"]
            q, k, v = np.split(qkv, 3, axis=-1)
            q = q.reshape(seq_len, n_head, head_dim).transpose(1, 0, 2)
            k = k.reshape(seq_len, n_head, head_dim).transpose(1, 0, 2)
            v = v.reshape(seq_len, n_head, head_dim).transpose(1, 0, 2)
            kv_cache.append((k, v))

            scores = (q @ k.transpose(0, 2, 1)) * scale + mask
            attn = _softmax(scores, axis=-1)
            y = (attn @ v).transpose(1, 0, 2).reshape(seq_len, d_model)
            x = x + (y @ w[f"{p}.attn.proj.weight"].T + w[f"{p}.attn.proj.bias"])

            h2 = _layer_norm(x, w[f"{p}.ln2.weight"], w[f"{p}.ln2.bias"])
            ff = _gelu(h2 @ w[f"{p}.ff.fc1.weight"].T + w[f"{p}.ff.fc1.bias"])
            ff = ff @ w[f"{p}.ff.fc2.weight"].T + w[f"{p}.ff.fc2.bias"]
            x = x + ff

        x_last = _layer_norm(x[-1:], w["ln_f.weight"], w["ln_f.bias"])
        logits = x_last @ w["head.weight"].T + w["head.bias"]
        return logits[0], kv_cache

    def step_kv_cache(
        self,
        bit: int,
        pos: int,
        kv_cache: list[tuple[np.ndarray, np.ndarray]],
    ) -> tuple[np.ndarray, list[tuple[np.ndarray, np.ndarray]]]:
        """Advance one bit position using the KV cache and return (logits, updated_cache)."""
        if bit not in (0, 1):
            raise ValueError(f"Expected bit 0 or 1, got {bit!r}")
        if pos >= self.config.context_bits:
            raise ValueError(f"Position {pos} exceeds context_bits={self.config.context_bits}")

        w = self.weights
        x = (w["bit_emb.emb.weight"][bit] + w["pos_emb.weight"][pos])[None, :]
        n_head = self.config.n_head
        d_model = self.config.d_model
        head_dim = d_model // n_head
        scale = np.float32(1.0 / math.sqrt(head_dim))

        new_cache: list[tuple[np.ndarray, np.ndarray]] = []
        for i in range(self.config.n_layer):
            p = f"blocks.{i}"
            h = _layer_norm(x, w[f"{p}.ln1.weight"], w[f"{p}.ln1.bias"])
            qkv = h @ w[f"{p}.attn.qkv.weight"].T + w[f"{p}.attn.qkv.bias"]
            q, k_new, v_new = np.split(qkv, 3, axis=-1)
            q = q.reshape(1, n_head, head_dim).transpose(1, 0, 2)
            k_new = k_new.reshape(1, n_head, head_dim).transpose(1, 0, 2)
            v_new = v_new.reshape(1, n_head, head_dim).transpose(1, 0, 2)

            k_prev, v_prev = kv_cache[i]
            k_all = np.concatenate([k_prev, k_new], axis=1)
            v_all = np.concatenate([v_prev, v_new], axis=1)
            new_cache.append((k_all, v_all))

            scores = (q @ k_all.transpose(0, 2, 1)) * scale
            attn = _softmax(scores, axis=-1)
            y = (attn @ v_all).transpose(1, 0, 2).reshape(1, d_model)
            x = x + (y @ w[f"{p}.attn.proj.weight"].T + w[f"{p}.attn.proj.bias"])

            h2 = _layer_norm(x, w[f"{p}.ln2.weight"], w[f"{p}.ln2.bias"])
            ff = _gelu(h2 @ w[f"{p}.ff.fc1.weight"].T + w[f"{p}.ff.fc1.bias"])
            ff = ff @ w[f"{p}.ff.fc2.weight"].T + w[f"{p}.ff.fc2.bias"]
            x = x + ff

        x_last = _layer_norm(x, w["ln_f.weight"], w["ln_f.bias"])
        logits = x_last @ w["head.weight"].T + w["head.bias"]
        return logits[0], new_cache


def load_npz_checkpoint(
    npz_path: str | Path,
) -> tuple[NumpyThinkGBT, ModelConfig, FormatConfig, dict[str, Any]]:
    """Load a compressed NumPy weight bundle exported from a .pt checkpoint."""
    with np.load(npz_path, allow_pickle=False) as archive:
        meta_raw = str(archive["__metadata_json__"].item())
        meta_bundle = json.loads(meta_raw)
        weights = {
            key: archive[key]
            for key in archive.files
            if key != "__metadata_json__"
        }

    model_cfg = ModelConfig(**meta_bundle["model_config"])
    fmt_raw = meta_bundle.get("format", {})
    fmt_cfg = FormatConfig(
        prompt_field_bytes=fmt_raw.get("prompt_field_bytes", 24),
        end_marker=fmt_raw.get("end_marker", "<END>"),
        user_prefix=fmt_raw.get("user_prefix", "USER: "),
        bot_prefix=fmt_raw.get("bot_prefix", "\nGBT: "),
        context_bits=model_cfg.context_bits,
    )
    metadata = dict(meta_bundle.get("metadata", {}))
    model = NumpyThinkGBT(model_cfg, weights)
    return model, model_cfg, fmt_cfg, metadata
