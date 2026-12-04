"""Configuration dataclasses and JSON helpers for ThinkGBT."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class ModelConfig:
    vocab_size: int = 2
    n_classes: int = 2
    n_layer: int = 2
    n_head: int = 4
    d_model: int = 64
    ff_mult: int = 4
    context_bits: int = 1024
    dropout: float = 0.0

    def __post_init__(self) -> None:
        if self.vocab_size != 2:
            raise ValueError(f"ModelConfig.vocab_size MUST be 2, got {self.vocab_size}")
        if self.n_classes != 2:
            raise ValueError(f"ModelConfig.n_classes MUST be 2, got {self.n_classes}")
        if self.d_model % self.n_head != 0:
            raise ValueError(
                f"d_model ({self.d_model}) must be divisible by n_head ({self.n_head})"
            )


@dataclass
class TrainConfig:
    steps: int = 1500
    batch_size: int = 16
    lr: float = 0.003
    warmup_steps: int = 100
    min_lr_ratio: float = 0.0
    weight_decay: float = 0.01
    betas: tuple[float, float] = (0.9, 0.99)
    grad_clip: float = 1.0
    seed: int = 0
    num_threads: int = 0
    log_every: int = 25
    eval_every: int = 500
    checkpoint_every: int = 500
    early_stop_train_exact: float = 1.0
    max_minutes: float = 30.0

    def __post_init__(self) -> None:
        if isinstance(self.betas, list):
            self.betas = (float(self.betas[0]), float(self.betas[1]))


@dataclass
class FormatConfig:
    prompt_field_bytes: int = 24
    end_marker: str = "<END>"
    user_prefix: str = "USER: "
    bot_prefix: str = "\nGBT: "
    context_bits: int = 1024


@dataclass
class DataConfig:
    train_file: str = "data/raw/thinkgbt_conversations_v0.1.jsonl"
    heldout_file: str = "data/raw/thinkgbt_heldout_v0.1.jsonl"


@dataclass
class ExperimentConfig:
    run_name: str = "default"
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    data: DataConfig = field(default_factory=DataConfig)
    format: FormatConfig = field(default_factory=FormatConfig)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_config(path: str | Path) -> ExperimentConfig:
    """Load an ExperimentConfig from a JSON file."""
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)

    model_dict = dict(raw.get("model", {}))
    model_cfg = ModelConfig(**model_dict)

    train_dict = dict(raw.get("train", {}))
    train_cfg = TrainConfig(**train_dict)

    data_dict = dict(raw.get("data", {}))
    data_cfg = DataConfig(**data_dict)

    fmt_dict = dict(raw.get("format", {}))
    if "context_bits" not in fmt_dict:
        fmt_dict["context_bits"] = model_cfg.context_bits
    fmt_cfg = FormatConfig(**fmt_dict)

    return ExperimentConfig(
        run_name=raw.get("run_name", Path(path).stem),
        model=model_cfg,
        train=train_cfg,
        data=data_cfg,
        format=fmt_cfg,
    )


def save_config(cfg: ExperimentConfig | dict[str, Any], path: str | Path) -> None:
    """Save an ExperimentConfig (or dict) to a JSON file."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    payload = cfg.to_dict() if isinstance(cfg, ExperimentConfig) else cfg
    with open(p, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
        f.write("\n")
