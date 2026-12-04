"""CLI training entry point for ThinkGBT v0.1."""

from __future__ import annotations

import argparse
import csv
import hashlib
import math
import random
import shutil
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from thinkgbt.binary.encoder import text_to_bits
from thinkgbt.binary.serialization import serialize_example, serialize_prompt
from thinkgbt.config import ExperimentConfig, FormatConfig, load_config, save_config
from thinkgbt.data.dataset import BitConversationDataset, collate_fn
from thinkgbt.data.loader import validate_train_and_heldout
from thinkgbt.inference.generator import BitGenerator
from thinkgbt.model.transformer import ThinkGBT


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _peak_ram_mb() -> float | None:
    try:
        import psutil  # optional; not required

        return psutil.Process().memory_info().rss / (1024 * 1024)
    except Exception:
        return None


def _build_in_memory_dataset(
    rows: list[dict[str, Any]], fmt: FormatConfig
) -> BitConversationDataset:
    n = len(rows)
    bits = torch.zeros((n, fmt.context_bits), dtype=torch.uint8)
    lengths = torch.zeros((n,), dtype=torch.int16)
    response_start = torch.zeros((n,), dtype=torch.int16)

    for i, row in enumerate(rows):
        p_bits = text_to_bits(
            serialize_prompt(
                row["prompt"],
                field_bytes=fmt.prompt_field_bytes,
                user_prefix=fmt.user_prefix,
                bot_prefix=fmt.bot_prefix,
            )
        )
        full_bits = text_to_bits(
            serialize_example(
                row["prompt"],
                row["response"],
                field_bytes=fmt.prompt_field_bytes,
                end_marker=fmt.end_marker,
                user_prefix=fmt.user_prefix,
                bot_prefix=fmt.bot_prefix,
            )
        )
        bits[i, : len(full_bits)] = torch.tensor(full_bits, dtype=torch.uint8)
        lengths[i] = len(full_bits)
        response_start[i] = len(p_bits)

    return BitConversationDataset(bits=bits, lengths=lengths, response_start=response_start)


def _evaluate_exact_match(
    model: ThinkGBT,
    fmt: FormatConfig,
    train_rows: list[dict[str, Any]],
    heldout_rows: list[dict[str, Any]],
) -> tuple[int, int]:
    was_training = model.training
    model.eval()
    gen = BitGenerator.from_model(model, format_config=fmt)
    train_ok = sum(
        1 for r in train_rows if gen.generate(r["prompt"], mode="greedy")["response"] == r["response"]
    )
    held_ok = sum(
        1 for r in heldout_rows if gen.generate(r["prompt"], mode="greedy")["response"] == r["response"]
    )
    if was_training:
        model.train()
    return train_ok, held_ok


def _save_checkpoint(
    path: Path,
    model: ThinkGBT,
    cfg: ExperimentConfig,
    *,
    step: int,
    final_loss: float,
    train_exact: int | None,
    heldout_exact: int | None,
    train_seconds: float,
    dataset_sha256: str,
) -> dict[str, Any]:
    path.parent.mkdir(parents=True, exist_ok=True)
    meta = {
        "model_config": asdict(cfg.model),
        "format": {
            "prompt_field_bytes": cfg.format.prompt_field_bytes,
            "end_marker": cfg.format.end_marker,
            "user_prefix": cfg.format.user_prefix,
            "bot_prefix": cfg.format.bot_prefix,
        },
        "train_config": asdict(cfg.train),
        "step": step,
        "final_loss": round(final_loss, 6),
        "train_exact": train_exact,
        "heldout_exact": heldout_exact,
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "train_seconds": round(train_seconds, 2),
        "torch_version": torch.__version__,
        "dataset_sha256": dataset_sha256,
    }
    payload = {"model_state": model.state_dict(), **meta}
    torch.save(payload, path)
    return meta


def train(
    cfg: ExperimentConfig,
    *,
    no_eval: bool = False,
    resume_path: str | Path | None = None,
    checkpoint_root: str | Path = "checkpoints",
    reports_root: str | Path = "reports",
) -> dict[str, Any]:
    """Train a ThinkGBT model from scratch (or resume) and save checkpoints + logs."""
    _seed_everything(cfg.train.seed)
    if cfg.train.num_threads > 0:
        torch.set_num_threads(cfg.train.num_threads)

    train_path = Path(cfg.data.train_file)
    heldout_path = Path(cfg.data.heldout_file)
    train_rows, heldout_rows = validate_train_and_heldout(
        train_path, heldout_path, cfg=cfg.format
    )
    dataset_sha = _sha256_file(train_path)
    dataset = _build_in_memory_dataset(train_rows, cfg.format)

    model = ThinkGBT(cfg.model)
    start_step = 0
    if resume_path is not None:
        ckpt = torch.load(resume_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model_state"])
        start_step = int(ckpt.get("step", 0))

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.train.lr,
        betas=cfg.train.betas,
        weight_decay=cfg.train.weight_decay,
    )

    total_steps = cfg.train.steps
    warmup = cfg.train.warmup_steps
    min_ratio = cfg.train.min_lr_ratio

    def lr_lambda(s: int) -> float:
        s1 = s + 1
        if warmup > 0 and s1 <= warmup:
            return s1 / warmup
        denom = max(1, total_steps - warmup)
        progress = min(1.0, max(0.0, (s1 - warmup) / denom))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_ratio + (1.0 - min_ratio) * cosine

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    for _ in range(start_step):
        scheduler.step()

    run_dir = Path(checkpoint_root) / cfg.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    rep_dir = Path(reports_root)
    rep_dir.mkdir(parents=True, exist_ok=True)

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = rep_dir / f"train_{cfg.run_name}_{stamp}.log"
    csv_path = rep_dir / f"train_{cfg.run_name}_{stamp}.csv"

    header = (
        f"ThinkGBT training run={cfg.run_name} params={model.num_parameters():,} "
        f"layers={cfg.model.n_layer} heads={cfg.model.n_head} d_model={cfg.model.d_model} "
        f"steps={total_steps} batch={cfg.train.batch_size} threads={torch.get_num_threads()}"
    )
    print(header, flush=True)

    rng_gen = torch.Generator().manual_seed(cfg.train.seed)
    t_start = time.perf_counter()
    last_loss = 0.0
    last_train_exact: int | None = None
    last_heldout_exact: int | None = None
    actual_step = start_step

    with (
        open(log_path, "w", encoding="utf-8") as log_f,
        open(csv_path, "w", encoding="utf-8", newline="") as csv_f,
    ):
        log_f.write(header + "\n")
        csv_writer = csv.writer(csv_f)
        csv_writer.writerow(["step", "loss", "bit_acc", "lr", "elapsed_s"])

        model.train()
        for step in range(start_step + 1, total_steps + 1):
            actual_step = step
            batch_idx = torch.randint(
                len(dataset), (cfg.train.batch_size,), generator=rng_gen
            ).tolist()
            x, y, mask = collate_fn([dataset[i] for i in batch_idx])

            logits = model(x)
            ce = F.cross_entropy(logits.view(-1, 2), y.view(-1), reduction="none")
            mask_flat = mask.view(-1)
            loss = (ce * mask_flat).sum() / mask_flat.sum().clamp_min(1.0)

            with torch.no_grad():
                preds = logits.argmax(dim=-1)
                bit_acc = (
                    ((preds == y).float() * mask).sum().item()
                    / mask.sum().clamp_min(1.0).item()
                )

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.train.grad_clip)
            optimizer.step()
            cur_lr = optimizer.param_groups[0]["lr"]
            scheduler.step()

            last_loss = float(loss.item())
            elapsed = time.perf_counter() - t_start

            if step % cfg.train.log_every == 0 or step == 1 or step == total_steps:
                sps = (step - start_step) / elapsed if elapsed > 0 else 0.0
                line = (
                    f"step {step:5d}/{total_steps} | loss {last_loss:.4f} | "
                    f"bit_acc {bit_acc:.4f} | lr {cur_lr:.6f} | "
                    f"elapsed {elapsed:6.1f}s | {sps:.2f} steps/s"
                )
                print(line, flush=True)
                log_f.write(line + "\n")
                log_f.flush()
                csv_writer.writerow(
                    [step, f"{last_loss:.6f}", f"{bit_acc:.6f}", f"{cur_lr:.8f}", f"{elapsed:.2f}"]
                )
                csv_f.flush()

            should_eval = (
                not no_eval
                and cfg.train.eval_every > 0
                and step % cfg.train.eval_every == 0
                and step < total_steps
            )
            if should_eval:
                t_ok, h_ok = _evaluate_exact_match(model, cfg.format, train_rows, heldout_rows)
                last_train_exact = t_ok
                last_heldout_exact = h_ok
                eval_line = (
                    f"  EVAL step {step}: train_exact={t_ok}/{len(train_rows)} "
                    f"heldout_exact={h_ok}/{len(heldout_rows)}"
                )
                print(eval_line, flush=True)
                log_f.write(eval_line + "\n")
                log_f.flush()

                if t_ok / len(train_rows) >= cfg.train.early_stop_train_exact:
                    stop_line = (
                        f"Early stopping at step {step}: train_exact reached "
                        f"{t_ok}/{len(train_rows)}"
                    )
                    print(stop_line, flush=True)
                    log_f.write(stop_line + "\n")
                    break

            if (
                cfg.train.checkpoint_every > 0
                and step % cfg.train.checkpoint_every == 0
            ):
                _save_checkpoint(
                    run_dir / "latest.pt",
                    model,
                    cfg,
                    step=step,
                    final_loss=last_loss,
                    train_exact=last_train_exact,
                    heldout_exact=last_heldout_exact,
                    train_seconds=time.perf_counter() - t_start,
                    dataset_sha256=dataset_sha,
                )

            if cfg.train.max_minutes > 0 and elapsed >= cfg.train.max_minutes * 60.0:
                cap_line = (
                    f"Stopping gracefully at step {step}: max_minutes={cfg.train.max_minutes} reached"
                )
                print(cap_line, flush=True)
                log_f.write(cap_line + "\n")
                break

        train_wall_s = time.perf_counter() - t_start

        # Final exact-match evaluation
        t_ok, h_ok = _evaluate_exact_match(model, cfg.format, train_rows, heldout_rows)
        last_train_exact = t_ok
        last_heldout_exact = h_ok
        final_eval_line = (
            f"FINAL EVAL step {actual_step}: train_exact={t_ok}/{len(train_rows)} "
            f"heldout_exact={h_ok}/{len(heldout_rows)}"
        )
        print(final_eval_line, flush=True)
        log_f.write(final_eval_line + "\n")

        latest_path = run_dir / "latest.pt"
        final_path = run_dir / "final.pt"
        _save_checkpoint(
            latest_path,
            model,
            cfg,
            step=actual_step,
            final_loss=last_loss,
            train_exact=last_train_exact,
            heldout_exact=last_heldout_exact,
            train_seconds=train_wall_s,
            dataset_sha256=dataset_sha,
        )
        meta = _save_checkpoint(
            final_path,
            model,
            cfg,
            step=actual_step,
            final_loss=last_loss,
            train_exact=last_train_exact,
            heldout_exact=last_heldout_exact,
            train_seconds=train_wall_s,
            dataset_sha256=dataset_sha,
        )
        save_config(meta, run_dir / "config.json")

        current_path = Path(checkpoint_root) / "current.pt"
        shutil.copy2(final_path, current_path)

        steps_done = max(1, actual_step - start_step)
        ms_per_step = (train_wall_s / steps_done) * 1000.0
        ram_mb = _peak_ram_mb()

        summary_lines = [
            "",
            "=== Training Summary ===",
            f"Parameters   : {model.num_parameters():,}",
            f"Steps        : {actual_step}",
            f"Train time   : {train_wall_s:.2f}s ({ms_per_step:.1f} ms/step)",
            f"Final loss   : {last_loss:.4f}",
            f"Train exact  : {last_train_exact}/{len(train_rows)}",
            f"Heldout exact: {last_heldout_exact}/{len(heldout_rows)}",
            f"Checkpoint   : {final_path}",
            f"Current link : {current_path}",
            f"Log / CSV    : {log_path} | {csv_path}",
        ]
        if ram_mb is not None:
            summary_lines.append(f"RSS RAM      : {ram_mb:.1f} MB")
        for s_line in summary_lines:
            print(s_line, flush=True)
            log_f.write(s_line + "\n")

    return {
        "run_name": cfg.run_name,
        "params": model.num_parameters(),
        "step": actual_step,
        "train_seconds": round(train_wall_s, 2),
        "ms_per_step": round(ms_per_step, 2),
        "final_loss": round(last_loss, 6),
        "train_exact": last_train_exact,
        "train_total": len(train_rows),
        "heldout_exact": last_heldout_exact,
        "heldout_total": len(heldout_rows),
        "checkpoint": str(final_path),
        "current_checkpoint": str(current_path),
        "log_path": str(log_path),
        "csv_path": str(csv_path),
        "threads": torch.get_num_threads(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train ThinkGBT v0.1 from scratch")
    parser.add_argument("--config", default="configs/default.json")
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--threads", type=int, default=None)
    parser.add_argument("--max-minutes", type=float, default=None)
    parser.add_argument("--no-eval", action="store_true", help="Skip intermediate exact-match evals")
    parser.add_argument("--resume", default=None, help="Optional checkpoint path to resume from")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.steps is not None:
        cfg.train.steps = args.steps
    if args.threads is not None:
        cfg.train.num_threads = args.threads
    if args.max_minutes is not None:
        cfg.train.max_minutes = args.max_minutes

    train(cfg, no_eval=args.no_eval, resume_path=args.resume)


if __name__ == "__main__":
    main()
