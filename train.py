"""CPU-optimized training script for ALM_v0_L on Intel x86_64 macOS.

Features:
- Explicitly sets torch.set_num_threads() to physical CPU cores
- Pure float32 training with contiguous batches streamed from uint16 memmaps
- batch_size=2, gradient_accumulation_steps=8 (6,144 tokens / optimizer step)
- AdamW (lr=6e-4, weight_decay=0.1) with cosine LR decay + linear warmup
- Gradient clipping at 1.0, validation every 50 steps, live tok/s logging
- Atomic checkpointing to checkpoints/best.pt and checkpoints/latest.pt
"""

from __future__ import annotations

import argparse
import math
import os
import platform
import subprocess
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch

# Ensure local imports work regardless of current working directory
BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from model import ALMTransformer, ModelConfig  # noqa: E402

DATA_DIR = BASE_DIR / "data"
TRAIN_BIN_PATH = DATA_DIR / "train.bin"
VAL_BIN_PATH = DATA_DIR / "val.bin"
CHECKPOINT_DIR = BASE_DIR / "checkpoints"
BEST_CKPT_PATH = CHECKPOINT_DIR / "best.pt"
LATEST_CKPT_PATH = CHECKPOINT_DIR / "latest.pt"


def detect_physical_cores() -> int:
    """Detect physical CPU core count on macOS (falling back to os.cpu_count)."""
    if platform.system() == "Darwin":
        try:
            out = subprocess.check_output(
                ["sysctl", "-n", "hw.physicalcpu"],
                text=True,
                stderr=subprocess.DEVNULL,
            ).strip()
            cores = int(out)
            if cores > 0:
                return cores
        except (OSError, ValueError, subprocess.SubprocessError):
            pass
    return max(1, (os.cpu_count() or 2) // 2)


def load_memmap(path: Path) -> np.memmap:
    """Open a uint16 token binary file as a read-only numpy memmap."""
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset binary not found at {path}. Run prepare_data.py first."
        )
    return np.memmap(path, dtype=np.uint16, mode="r")


def get_batch(
    data: np.memmap,
    batch_size: int,
    seq_len: int,
    rng: np.random.Generator,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Sample a random contiguous batch of (x, y) token sequences from memmap."""
    max_start = len(data) - seq_len - 1
    if max_start <= 0:
        raise ValueError(
            f"Dataset too small ({len(data)} tokens) for seq_len={seq_len}."
        )
    starts = rng.integers(0, max_start, size=batch_size)
    x_np = np.stack([data[i : i + seq_len].astype(np.int64) for i in starts])
    y_np = np.stack([data[i + 1 : i + 1 + seq_len].astype(np.int64) for i in starts])
    x = torch.from_numpy(x_np).contiguous()
    y = torch.from_numpy(y_np).contiguous()
    return x, y


def build_optimizer(
    model: ALMTransformer,
    lr: float,
    weight_decay: float,
) -> torch.optim.AdamW:
    """Build AdamW separating decayed matrix weights from non-decayed 1D norm params."""
    decay_params = []
    no_decay_params = []
    seen: set[int] = set()

    for param in model.parameters():
        if not param.requires_grad or id(param) in seen:
            continue
        seen.add(id(param))
        if param.dim() >= 2:
            decay_params.append(param)
        else:
            no_decay_params.append(param)

    param_groups = [
        {"params": decay_params, "weight_decay": weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(
        param_groups,
        lr=lr,
        betas=(0.9, 0.95),
        eps=1e-8,
    )


def get_lr(
    step: int,
    max_steps: int,
    max_lr: float,
    min_lr: float,
    warmup_steps: int,
) -> float:
    """Linear warmup followed by cosine decay down to min_lr."""
    if step <= warmup_steps:
        return max_lr * (step / max(1, warmup_steps))
    if step >= max_steps:
        return min_lr
    progress = (step - warmup_steps) / max(1, max_steps - warmup_steps)
    coeff = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + coeff * (max_lr - min_lr)


@torch.no_grad()
def evaluate_val_loss(
    model: ALMTransformer,
    val_data: np.memmap,
    batch_size: int,
    seq_len: int,
    eval_iters: int,
    seed: int = 1337,
) -> float:
    """Compute average validation loss over deterministic random batches."""
    model.eval()
    eval_rng = np.random.default_rng(seed)
    losses = []
    for _ in range(eval_iters):
        x, y = get_batch(val_data, batch_size, seq_len, eval_rng)
        _, loss = model(x, y)
        assert loss is not None
        losses.append(loss.item())
    model.train()
    return float(sum(losses) / max(1, len(losses)))


def save_checkpoint(
    path: Path,
    model: ALMTransformer,
    optimizer: torch.optim.Optimizer,
    config: ModelConfig,
    step: int,
    val_loss: float | None,
    best_val_loss: float,
) -> None:
    """Atomically save model, optimizer, and metadata checkpoint to disk."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: Dict[str, object] = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "config": asdict(config),
        "step": step,
        "val_loss": val_loss,
        "best_val_loss": best_val_loss,
    }
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp_path)
    os.replace(tmp_path, path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train ALM_v0_L on Intel x86_64 Mac CPU.")
    parser.add_argument(
        "--max-steps",
        type=int,
        default=750,
        help="Total optimizer steps in the training schedule (default: 750).",
    )
    parser.add_argument(
        "--run-steps",
        type=int,
        default=None,
        help="Optional max optimizer steps to execute in this run from current step.",
    )
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Override --max-steps to 12 and print loss on every single step.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=2,
        help="Micro-batch size per forward/backward pass (default: 2).",
    )
    parser.add_argument(
        "--grad-accum",
        type=int,
        default=8,
        help="Gradient accumulation steps (default: 8 -> 6,144 tokens/step).",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=6e-4,
        help="Peak learning rate for AdamW (default: 6e-4).",
    )
    parser.add_argument(
        "--min-lr",
        type=float,
        default=6e-5,
        help="Minimum learning rate after cosine decay (default: 6e-5).",
    )
    parser.add_argument(
        "--weight-decay",
        type=float,
        default=0.1,
        help="AdamW weight decay (default: 0.1).",
    )
    parser.add_argument(
        "--warmup-steps",
        type=int,
        default=40,
        help="Linear warmup steps (clamped automatically for short runs).",
    )
    parser.add_argument(
        "--eval-interval",
        type=int,
        default=50,
        help="Run validation evaluation every N steps (default: 50).",
    )
    parser.add_argument(
        "--eval-iters",
        type=int,
        default=10,
        help="Number of batches averaged per validation pass (default: 10).",
    )
    parser.add_argument(
        "--save-interval",
        type=int,
        default=100,
        help="Save checkpoints/latest.pt every N steps (default: 100).",
    )
    parser.add_argument(
        "--log-interval",
        type=int,
        default=10,
        help="Log training loss and tok/s every N steps (overridden to 1 by --smoke-test).",
    )
    parser.add_argument(
        "--resume",
        type=str,
        default="",
        help="Optional path to a checkpoint to resume from (e.g. checkpoints/latest.pt).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed (default: 42).",
    )
    args = parser.parse_args()
    if args.run_steps is not None and args.run_steps <= 0:
        parser.error("--run-steps must be a positive integer.")
    return args


def main() -> None:
    args = parse_args()

    # Apply smoke-test overrides
    if args.smoke_test:
        args.max_steps = 12
        args.log_interval = 1
        args.eval_iters = min(args.eval_iters, 4)

    # Optimize CPU threading explicitly for physical cores on Intel x86_64 Mac
    physical_cores = detect_physical_cores()
    torch.set_num_threads(physical_cores)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    train_data = load_memmap(TRAIN_BIN_PATH)
    val_data = load_memmap(VAL_BIN_PATH)

    config = ModelConfig()
    model = ALMTransformer(config).to(device="cpu", dtype=torch.float32)
    optimizer = build_optimizer(model, lr=args.lr, weight_decay=args.weight_decay)

    start_step = 0
    best_val_loss = float("inf")
    last_val_loss: float | None = None

    if args.resume:
        resume_path = Path(args.resume)
        if not resume_path.is_absolute():
            resume_path = BASE_DIR / resume_path
        ckpt = torch.load(resume_path, map_location="cpu")
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        start_step = int(ckpt.get("step", 0))
        best_val_loss = float(ckpt.get("best_val_loss", float("inf")))
        last_val_loss = ckpt.get("val_loss", None)
        print(f"Resumed from {resume_path} at step {start_step} (best_val_loss={best_val_loss:.4f})")

    train_rng = np.random.default_rng(args.seed + start_step)
    target_end_step = (
        min(args.max_steps, start_step + args.run_steps)
        if args.run_steps is not None
        else args.max_steps
    )

    tokens_per_step = args.batch_size * args.grad_accum * config.max_seq_len
    warmup_steps = min(args.warmup_steps, max(1, args.max_steps // 4))

    print("=== ALM_v0_L Training Configuration ===")
    print(f"  Arch / Physical cores: {platform.machine()} / {physical_cores} (torch.get_num_threads={torch.get_num_threads()})")
    print(f"  Model parameters:      {model.count_parameters():,} ({model.count_parameters() / 1e6:.2f}M) [float32]")
    print(f"  Dataset tokens:        train={len(train_data):,}, val={len(val_data):,}")
    print(
        f"  Batching:              batch_size={args.batch_size}, grad_accum={args.grad_accum}, "
        f"seq_len={config.max_seq_len} -> {tokens_per_step:,} tokens/step"
    )
    print(
        f"  Schedule:              max_steps={args.max_steps}, warmup={warmup_steps}, "
        f"lr={args.lr:.1e} -> {args.min_lr:.1e}, weight_decay={args.weight_decay}"
    )
    if args.run_steps is not None:
        print(
            f"  Run window:            steps {start_step + 1}..{target_end_step} "
            f"(--run-steps={args.run_steps})"
        )
    if args.smoke_test:
        print("  Mode:                  SMOKE TEST (12 steps, logging every step)")
    print("=======================================\n", flush=True)

    if target_end_step <= start_step:
        print(f"Current step ({start_step}) has already reached max_steps ({args.max_steps}). Exiting.")
        return

    model.train()
    train_start_time = time.perf_counter()
    final_step = start_step

    for step in range(start_step + 1, target_end_step + 1):
        final_step = step
        step_t0 = time.perf_counter()

        # Update cosine-decayed learning rate with linear warmup
        lr = get_lr(step, args.max_steps, args.lr, args.min_lr, warmup_steps)
        for group in optimizer.param_groups:
            group["lr"] = lr

        optimizer.zero_grad(set_to_none=True)
        accum_loss = 0.0

        for _ in range(args.grad_accum):
            x, y = get_batch(train_data, args.batch_size, config.max_seq_len, train_rng)
            _, loss = model(x, y)
            assert loss is not None
            scaled_loss = loss / args.grad_accum
            scaled_loss.backward()
            accum_loss += scaled_loss.item()

        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item()
        optimizer.step()

        step_dt = time.perf_counter() - step_t0
        tok_per_sec = tokens_per_step / max(step_dt, 1e-9)

        if step % args.log_interval == 0 or step == 1 or step == target_end_step:
            print(
                f"step {step:4d}/{args.max_steps} | "
                f"train_loss {accum_loss:.4f} | "
                f"lr {lr:.2e} | "
                f"grad_norm {grad_norm:.3f} | "
                f"{tok_per_sec:6.1f} tok/s | "
                f"{step_dt:.2f}s/step",
                flush=True,
            )

        # Periodic validation loss evaluation
        if step % args.eval_interval == 0:
            val_loss = evaluate_val_loss(
                model,
                val_data,
                batch_size=args.batch_size,
                seq_len=config.max_seq_len,
                eval_iters=args.eval_iters,
            )
            last_val_loss = val_loss
            improved = val_loss < best_val_loss
            if improved:
                best_val_loss = val_loss
                save_checkpoint(
                    BEST_CKPT_PATH,
                    model,
                    optimizer,
                    config,
                    step=step,
                    val_loss=val_loss,
                    best_val_loss=best_val_loss,
                )
            tag = " *NEW BEST -> checkpoints/best.pt*" if improved else ""
            print(f"  [eval @ step {step:4d}] val_loss {val_loss:.4f}{tag}", flush=True)

        # Periodic latest checkpoint save
        if step % args.save_interval == 0:
            save_checkpoint(
                LATEST_CKPT_PATH,
                model,
                optimizer,
                config,
                step=step,
                val_loss=last_val_loss,
                best_val_loss=best_val_loss,
            )
            print(f"  [ckpt @ step {step:4d}] saved -> {LATEST_CKPT_PATH}", flush=True)

    # End-of-run validation (if not just evaluated on final_step) & final checkpoints
    if final_step > start_step:
        if final_step % args.eval_interval != 0:
            val_loss = evaluate_val_loss(
                model,
                val_data,
                batch_size=args.batch_size,
                seq_len=config.max_seq_len,
                eval_iters=args.eval_iters,
            )
            last_val_loss = val_loss
            improved = val_loss < best_val_loss
            if improved:
                best_val_loss = val_loss
                save_checkpoint(
                    BEST_CKPT_PATH,
                    model,
                    optimizer,
                    config,
                    step=final_step,
                    val_loss=val_loss,
                    best_val_loss=best_val_loss,
                )
            tag = " *NEW BEST -> checkpoints/best.pt*" if improved else ""
            print(f"  [final eval @ step {final_step:4d}] val_loss {val_loss:.4f}{tag}", flush=True)

        save_checkpoint(
            LATEST_CKPT_PATH,
            model,
            optimizer,
            config,
            step=final_step,
            val_loss=last_val_loss,
            best_val_loss=best_val_loss,
        )
        total_elapsed = time.perf_counter() - train_start_time
        print(
            f"\nTraining complete in {total_elapsed:.1f}s. "
            f"Saved latest checkpoint -> {LATEST_CKPT_PATH} "
            f"(best_val_loss={best_val_loss:.4f})"
        )


if __name__ == "__main__":
    main()
