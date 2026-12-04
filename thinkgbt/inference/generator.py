"""Bit-by-bit autoregressive generator for ThinkGBT."""

from __future__ import annotations

import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, Iterator

import numpy as np

try:
    import torch
    import torch.nn.functional as F
except ImportError:  # pragma: no cover - serverless NumPy-only environments
    torch = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]

from thinkgbt.binary.decoder import StreamingBitDecoder
from thinkgbt.binary.encoder import bits_to_string, bytes_to_bits, text_to_bytes
from thinkgbt.binary.serialization import (
    BOT_PREFIX,
    END_MARKER,
    PROMPT_FIELD_BYTES,
    USER_PREFIX,
    fit_prompt,
    serialize_prompt,
)
from thinkgbt.config import FormatConfig, ModelConfig
from thinkgbt.inference.numpy_model import NumpyThinkGBT, load_npz_checkpoint

if TYPE_CHECKING:
    from thinkgbt.model.transformer import ThinkGBT


class BitGenerator:
    """Loads a ThinkGBT checkpoint and streams generated bits/bytes."""

    def __init__(
        self,
        checkpoint: str | Path = "checkpoints/current.pt",
        num_threads: int = 0,
        *,
        allow_missing: bool = False,
    ) -> None:
        if num_threads > 0 and torch is not None:
            torch.set_num_threads(num_threads)

        self.checkpoint_path = Path(checkpoint)
        self.model: ThinkGBT | None = None
        self._numpy_model: NumpyThinkGBT | None = None
        self.model_config: ModelConfig | None = None
        self.format_config = FormatConfig()
        self.metadata: dict[str, Any] = {}
        self._model_label = "trained"

        if not self.checkpoint_path.exists():
            if allow_missing:
                return
            raise FileNotFoundError(
                f"Checkpoint not found: {self.checkpoint_path}. "
                "Please run training (e.g. .\\train.ps1) first."
            )

        if self.checkpoint_path.suffix == ".npz":
            np_model, model_cfg, fmt_cfg, metadata = load_npz_checkpoint(self.checkpoint_path)
            self._numpy_model = np_model
            self.model_config = model_cfg
            self.format_config = fmt_cfg
            self.metadata = metadata
            return

        if torch is None:
            raise RuntimeError(
                f"PyTorch is not installed, so .pt checkpoint {self.checkpoint_path} cannot be loaded. "
                "Use an exported .npz weight bundle instead."
            )

        from thinkgbt.model.transformer import ThinkGBT

        payload = torch.load(self.checkpoint_path, map_location="cpu", weights_only=False)
        model_cfg = ModelConfig(**payload["model_config"])
        fmt_raw = payload.get("format", {})
        fmt_cfg = FormatConfig(
            prompt_field_bytes=fmt_raw.get("prompt_field_bytes", PROMPT_FIELD_BYTES),
            end_marker=fmt_raw.get("end_marker", END_MARKER),
            user_prefix=fmt_raw.get("user_prefix", USER_PREFIX),
            bot_prefix=fmt_raw.get("bot_prefix", BOT_PREFIX),
            context_bits=model_cfg.context_bits,
        )

        model = ThinkGBT(model_cfg)
        model.load_state_dict(payload["model_state"])
        model.eval()

        self.model = model
        self.model_config = model_cfg
        self.format_config = fmt_cfg
        self.metadata = {
            "step": payload.get("step"),
            "final_loss": payload.get("final_loss"),
            "train_exact": payload.get("train_exact"),
            "heldout_exact": payload.get("heldout_exact"),
            "trained_at": payload.get("trained_at"),
            "train_seconds": payload.get("train_seconds"),
            "torch_version": payload.get("torch_version"),
            "dataset_sha256": payload.get("dataset_sha256"),
        }

    @classmethod
    def from_model(
        cls,
        model: ThinkGBT,
        format_config: FormatConfig | None = None,
        *,
        model_label: str = "trained",
        metadata: dict[str, Any] | None = None,
    ) -> "BitGenerator":
        """Wrap an in-memory ThinkGBT model without reading from disk."""
        inst = cls.__new__(cls)
        inst.checkpoint_path = Path("<memory>")
        inst.model = model
        inst._numpy_model = None
        inst.model.eval()
        inst.model_config = model.config
        inst.format_config = format_config or FormatConfig(
            context_bits=model.config.context_bits
        )
        inst.metadata = dict(metadata or {})
        inst._model_label = model_label
        return inst

    @property
    def is_loaded(self) -> bool:
        return (self.model is not None or self._numpy_model is not None) and self.model_config is not None

    @property
    def status(self) -> dict[str, Any]:
        active_model = self.model if self.model is not None else self._numpy_model
        torch_ver = torch.__version__ if torch is not None else "numpy-only"
        threads = torch.get_num_threads() if torch is not None else 1

        if active_model is None or self.model_config is None:
            return {
                "loaded": False,
                "status": "no_model",
                "params": 0,
                "layers": None,
                "heads": None,
                "d_model": None,
                "context_bits": None,
                "config": None,
                "trained_at": None,
                "step": None,
                "steps": None,
                "train_exact": None,
                "heldout_exact": None,
                "checkpoint": str(self.checkpoint_path),
                "torch_version": torch_ver,
                "threads": threads,
            }
        return {
            "loaded": True,
            "status": "ready",
            "params": active_model.num_parameters(),
            "layers": self.model_config.n_layer,
            "heads": self.model_config.n_head,
            "d_model": self.model_config.d_model,
            "context_bits": self.model_config.context_bits,
            "config": {
                "n_layer": self.model_config.n_layer,
                "n_head": self.model_config.n_head,
                "d_model": self.model_config.d_model,
                "ff_mult": self.model_config.ff_mult,
                "context_bits": self.model_config.context_bits,
                "vocab_size": self.model_config.vocab_size,
                "n_classes": self.model_config.n_classes,
            },
            "trained_at": self.metadata.get("trained_at"),
            "step": self.metadata.get("step"),
            "steps": self.metadata.get("step"),
            "train_exact": self.metadata.get("train_exact"),
            "heldout_exact": self.metadata.get("heldout_exact"),
            "checkpoint": str(self.checkpoint_path),
            "torch_version": self.metadata.get("torch_version", torch_ver),
            "threads": threads,
        }

    def generate_stream(
        self,
        prompt: str,
        mode: str = "greedy",
        temperature: float = 1.0,
        max_new_bytes: int = 100,
        seed: int | None = None,
    ) -> Iterator[dict[str, Any]]:
        """Stream meta, byte, and done events while predicting one bit at a time."""
        if not self.is_loaded or self.model_config is None:
            raise RuntimeError(
                "No trained model loaded. Run .\\train.ps1 to train a checkpoint."
            )
        if mode not in ("greedy", "temperature"):
            raise ValueError(f"Unsupported decoding mode: {mode!r}")
        if mode == "temperature" and not (0.1 <= temperature <= 1.5):
            raise ValueError(
                f"temperature must be in [0.1, 1.5], got {temperature}"
            )
        if max_new_bytes < 1:
            raise ValueError(f"max_new_bytes must be >= 1, got {max_new_bytes}")

        fmt = self.format_config
        fitted = fit_prompt(prompt, field_bytes=fmt.prompt_field_bytes)
        serialized = serialize_prompt(
            prompt,
            field_bytes=fmt.prompt_field_bytes,
            user_prefix=fmt.user_prefix,
            bot_prefix=fmt.bot_prefix,
        )
        prompt_bytes = list(text_to_bytes(serialized))
        prompt_bits = bytes_to_bits(bytes(prompt_bytes))
        n_input_bits = len(prompt_bits)
        context_bits = self.model_config.context_bits

        if n_input_bits >= context_bits:
            raise ValueError(
                f"Prompt requires {n_input_bits} bits >= context_bits={context_bits}"
            )

        yield {
            "event": "meta",
            "data": {
                "prompt": prompt,
                "fitted_prompt": fitted,
                "serialized_prompt": serialized,
                "prompt_utf8_bytes": prompt_bytes,
                "prompt_bits": bits_to_string(prompt_bits, group=8),
                "n_input_bits": n_input_bits,
                "model_status": self._model_label,
            },
        }

        max_new_bits = max_new_bytes * 8
        decoder = StreamingBitDecoder(end_marker=fmt.end_marker)
        generated_bits: list[int] = []
        stopped_by = "max_bits"

        t0 = time.perf_counter()
        for next_bit, stop_reason in self._iter_predicted_bits(
            prompt_bits=prompt_bits,
            context_bits=context_bits,
            max_new_bits=max_new_bits,
            mode=mode,
            temperature=temperature,
            seed=seed,
        ):
            if stop_reason is not None:
                stopped_by = stop_reason
                break
            assert next_bit is not None
            generated_bits.append(next_bit)

            ev = decoder.push_bit(next_bit)
            if ev is not None:
                yield {
                    "event": "byte",
                    "data": {
                        "bits": ev.bits,
                        "byte": ev.byte,
                        "text_delta": ev.text_delta,
                    },
                }
                if ev.ended:
                    stopped_by = "end_marker"
                    break

        elapsed_s = time.perf_counter() - t0
        duration_ms = elapsed_s * 1000.0
        bps = len(generated_bits) / elapsed_s if elapsed_s > 0 else 0.0
        final = decoder.finish()

        yield {
            "event": "done",
            "data": {
                "response": final.text,
                "generated_bits": bits_to_string(generated_bits, group=8),
                "n_generated_bits": len(generated_bits),
                "utf8_valid": final.utf8_valid,
                "stopped_by": stopped_by,
                "duration_ms": round(duration_ms, 2),
                "bits_per_second": round(bps, 2),
                "model": self._model_label,
            },
        }

    def _iter_predicted_bits(
        self,
        *,
        prompt_bits: list[int],
        context_bits: int,
        max_new_bits: int,
        mode: str,
        temperature: float,
        seed: int | None,
    ) -> Iterator[tuple[int | None, str | None]]:
        """Yield (next_bit, None) until hitting max_new_bits or context_bits."""
        n_input_bits = len(prompt_bits)
        cur_len = n_input_bits
        generated_count = 0

        if self._numpy_model is not None:
            np_rng = np.random.default_rng(seed)
            logits, kv_cache = self._numpy_model.init_kv_cache(prompt_bits)
            while True:
                if generated_count >= max_new_bits:
                    yield None, "max_bits"
                    return
                if cur_len >= context_bits:
                    yield None, "context_full"
                    return

                if mode == "greedy":
                    next_bit = int(np.argmax(logits))
                else:
                    scaled = (logits.astype(np.float64) / temperature)
                    scaled -= np.max(scaled)
                    probs = np.exp(scaled)
                    probs /= np.sum(probs)
                    next_bit = int(np_rng.choice(2, p=probs))

                yield next_bit, None
                generated_count += 1
                if generated_count < max_new_bits and cur_len + 1 < context_bits:
                    logits, kv_cache = self._numpy_model.step_kv_cache(next_bit, cur_len, kv_cache)
                cur_len += 1
            return

        assert self.model is not None and torch is not None and F is not None
        rng: Any = None
        if seed is not None:
            rng = torch.Generator()
            rng.manual_seed(seed)

        max_total_len = min(context_bits, n_input_bits + max_new_bits)
        seq_buf = torch.empty((1, max_total_len), dtype=torch.long)
        seq_buf[0, :n_input_bits] = torch.tensor(prompt_bits, dtype=torch.long)

        self.model.eval()
        with torch.inference_mode():
            while True:
                if generated_count >= max_new_bits:
                    yield None, "max_bits"
                    return
                if cur_len >= context_bits:
                    yield None, "context_full"
                    return

                logits = self.model(seq_buf[:, :cur_len])[0, -1]
                if mode == "greedy":
                    next_bit = int(logits.argmax().item())
                else:
                    probs = F.softmax(logits / temperature, dim=-1)
                    next_bit = int(torch.multinomial(probs, 1, generator=rng).item())

                seq_buf[0, cur_len] = next_bit
                cur_len += 1
                generated_count += 1
                yield next_bit, None

    def generate(self, prompt: str, **kwargs: Any) -> dict[str, Any]:
        """Run generation synchronously and return the final 'done' payload."""
        done_payload: dict[str, Any] | None = None
        for event in self.generate_stream(prompt, **kwargs):
            if event["event"] == "done":
                done_payload = event["data"]
        if done_payload is None:
            raise RuntimeError("Generation stream ended without a 'done' event")
        return done_payload
