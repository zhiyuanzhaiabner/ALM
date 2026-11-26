"""CPU inference and streaming text generation script for ALM_v0_L.

Loads checkpoints/best.pt (falling back to checkpoints/latest.pt) and
tokenizer/bpe_4k.json on CPU, configures torch.set_num_threads() to physical
CPU cores, and runs generation inside torch.inference_mode().
"""

from __future__ import annotations

import argparse
import os
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Optional

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

# Ensure local imports work regardless of current working directory
BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from model import ALMTransformer, ModelConfig  # noqa: E402

CHECKPOINT_DIR = BASE_DIR / "checkpoints"
BEST_CKPT_PATH = CHECKPOINT_DIR / "best.pt"
LATEST_CKPT_PATH = CHECKPOINT_DIR / "latest.pt"
TOKENIZER_PATH = BASE_DIR / "tokenizer" / "bpe_4k.json"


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


def resolve_checkpoint_path() -> Path:
    """Return checkpoints/best.pt if available, otherwise checkpoints/latest.pt."""
    if BEST_CKPT_PATH.exists():
        return BEST_CKPT_PATH
    if LATEST_CKPT_PATH.exists():
        return LATEST_CKPT_PATH
    raise FileNotFoundError(
        f"No checkpoint found at {BEST_CKPT_PATH} or {LATEST_CKPT_PATH}. "
        "Run train.py first to create a checkpoint."
    )


def load_model_and_tokenizer(
    ckpt_path: Path,
    tokenizer_path: Path,
) -> tuple[ALMTransformer, Tokenizer, int]:
    """Load model weights onto CPU (float32) and load local BPE tokenizer."""
    if not tokenizer_path.exists():
        raise FileNotFoundError(
            f"Tokenizer not found at {tokenizer_path}. Run prepare_data.py first."
        )

    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    ckpt = torch.load(ckpt_path, map_location="cpu")

    raw_cfg = ckpt.get("config")
    config = ModelConfig(**raw_cfg) if isinstance(raw_cfg, dict) else ModelConfig()
    model = ALMTransformer(config).to(device="cpu", dtype=torch.float32)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    step = int(ckpt.get("step", 0))
    return model, tokenizer, step


def sample_next_token(
    logits: torch.Tensor,
    temperature: float,
    top_k: int,
    pad_id: Optional[int] = None,
) -> int:
    """Sample next token ID from final-position logits using temperature and top-k."""
    next_logits = logits[:, -1, :].clone()

    if pad_id is not None and 0 <= pad_id < next_logits.size(-1):
        next_logits[:, pad_id] = float("-inf")

    if temperature <= 0.0:
        return int(torch.argmax(next_logits, dim=-1).item())

    next_logits = next_logits / temperature

    if top_k > 0:
        k = min(top_k, next_logits.size(-1))
        top_vals, _ = torch.topk(next_logits, k)
        cutoff = top_vals[:, [-1]]
        next_logits = next_logits.masked_fill(next_logits < cutoff, float("-inf"))

    probs = F.softmax(next_logits, dim=-1)
    next_token = torch.multinomial(probs, num_samples=1)
    return int(next_token.item())


class StreamingSectionPrinter:
    """Streams BPE token IDs cleanly without partial UTF-8 replacement chars."""

    def __init__(self, tokenizer: Tokenizer, use_ansi: bool) -> None:
        self.tokenizer = tokenizer
        self.use_ansi = use_ansi
        self.buffer_ids: list[int] = []
        self.printed_len = 0
        self.in_think = False

    def start_think(self) -> None:
        if self.in_think:
            return
        self.in_think = True
        self.buffer_ids.clear()
        self.printed_len = 0
        if self.use_ansi:
            sys.stdout.write("\033[2m[think]\n")
        else:
            sys.stdout.write("[think]\n")
        sys.stdout.flush()

    def end_think(self) -> None:
        if not self.in_think:
            return
        self.flush()
        self.in_think = False
        self.buffer_ids.clear()
        self.printed_len = 0
        if self.use_ansi:
            sys.stdout.write("\n[/think]\033[0m\n")
        else:
            sys.stdout.write("\n[/think]\n")
        sys.stdout.flush()

    def push_token(self, token_id: int) -> None:
        self.buffer_ids.append(token_id)
        decoded = self.tokenizer.decode(self.buffer_ids, skip_special_tokens=True)
        # Hold back incomplete multi-byte UTF-8 tail if present
        clean = decoded.rstrip("\ufffd")
        if len(clean) > self.printed_len:
            delta = clean[self.printed_len :]
            if not self.in_think and self.printed_len == 0:
                delta = delta.lstrip("\n")
            if delta:
                sys.stdout.write(delta)
                sys.stdout.flush()
            self.printed_len = len(clean)

    def flush(self) -> None:
        decoded = self.tokenizer.decode(self.buffer_ids, skip_special_tokens=True)
        if len(decoded) > self.printed_len:
            delta = decoded[self.printed_len :]
            if not self.in_think and self.printed_len == 0:
                delta = delta.lstrip("\n")
            if delta:
                sys.stdout.write(delta)
                sys.stdout.flush()
            self.printed_len = len(decoded)


@torch.inference_mode()
def generate(
    model: ALMTransformer,
    tokenizer: Tokenizer,
    prompt: str,
    max_tokens: int,
    temperature: float,
    top_k: int,
    plan: bool,
) -> tuple[int, float]:
    """Generate tokens autoregressively on CPU inside torch.inference_mode()."""
    full_prompt = f"{prompt}\n<|think|>\n" if plan else prompt
    prompt_ids = tokenizer.encode(full_prompt).ids
    if not prompt_ids:
        bos_id = tokenizer.token_to_id("<|bos|>")
        prompt_ids = [bos_id if bos_id is not None else 0]

    eos_id = tokenizer.token_to_id("<|eos|>")
    think_id = tokenizer.token_to_id("<|think|>")
    end_think_id = tokenizer.token_to_id("<|/think|>")
    pad_id = tokenizer.token_to_id("<|pad|>")

    max_seq_len = model.config.max_seq_len
    idx = torch.tensor([prompt_ids], dtype=torch.long, device="cpu")

    use_ansi = sys.stdout.isatty()
    printer = StreamingSectionPrinter(tokenizer, use_ansi=use_ansi)

    print(f"Prompt: {prompt}\n", flush=True)
    if plan:
        printer.start_think()

    t0 = time.perf_counter()
    generated_count = 0

    for _ in range(max_tokens):
        idx_cond = idx if idx.size(1) <= max_seq_len else idx[:, -max_seq_len:]
        logits, _ = model(idx_cond)
        next_id = sample_next_token(
            logits,
            temperature=temperature,
            top_k=top_k,
            pad_id=pad_id,
        )

        next_tensor = torch.tensor([[next_id]], dtype=torch.long, device="cpu")
        idx = torch.cat((idx, next_tensor), dim=1)
        generated_count += 1

        if eos_id is not None and next_id == eos_id:
            break
        if think_id is not None and next_id == think_id:
            printer.start_think()
            continue
        if end_think_id is not None and next_id == end_think_id:
            printer.end_think()
            continue

        printer.push_token(next_id)

    if printer.in_think:
        printer.end_think()
    else:
        printer.flush()
        sys.stdout.write("\n")
        sys.stdout.flush()

    elapsed = time.perf_counter() - t0
    return generated_count, elapsed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate text with ALM_v0_L on CPU.")
    parser.add_argument(
        "--prompt",
        type=str,
        default="Prompt: What is the difference between democracy and communism?",
        help="Input prompt text.",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=200,
        help="Maximum number of new tokens to generate (default: 200).",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.8,
        help="Sampling temperature; <= 0 uses greedy decoding (default: 0.8).",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=40,
        help="Top-k sampling cutoff; <= 0 disables top-k filtering (default: 40).",
    )
    parser.add_argument(
        "--plan",
        action="store_true",
        help="Append \\n<|think|>\\n and print the thinking section before the final answer.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    physical_cores = detect_physical_cores()
    torch.set_num_threads(physical_cores)

    ckpt_path = resolve_checkpoint_path()
    model, tokenizer, step = load_model_and_tokenizer(ckpt_path, TOKENIZER_PATH)

    print(
        f"Loaded {ckpt_path.name} (step {step}) | "
        f"threads={torch.get_num_threads()} | "
        f"temp={args.temperature} | top_k={args.top_k} | plan={args.plan}\n",
        flush=True,
    )

    n_tokens, elapsed = generate(
        model=model,
        tokenizer=tokenizer,
        prompt=args.prompt,
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        plan=args.plan,
    )

    tok_per_sec = n_tokens / max(elapsed, 1e-9)
    print(f"\n[Generated {n_tokens} tokens in {elapsed:.2f}s ({tok_per_sec:.1f} tok/s)]")


if __name__ == "__main__":
    main()
