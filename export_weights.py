"""Export inference-only ALM_v0_L weights by stripping AdamW optimizer state.

Loads checkpoints/best.pt, removes optimizer_state_dict and training-only state
so only the 35.15M float32 model weights and ModelConfig remain (~140 MB), and
saves the clean payload to checkpoints/alm_v0_l_35m_weights.pt.
"""

from __future__ import annotations

import argparse
import os
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Optional

import torch

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from model import ALMTransformer, ModelConfig  # noqa: E402

DEFAULT_INPUT = BASE_DIR / "checkpoints" / "best.pt"
FALLBACK_INPUT = BASE_DIR / "checkpoints" / "latest.pt"
DEFAULT_OUTPUT = BASE_DIR / "checkpoints" / "alm_v0_l_35m_weights.pt"


def resolve_input_path(requested: Optional[Path]) -> Path:
    """Use requested checkpoint, or fall back from checkpoints/best.pt to latest.pt."""
    if requested is not None:
        return requested if requested.is_absolute() else BASE_DIR / requested
    if DEFAULT_INPUT.exists():
        return DEFAULT_INPUT
    if FALLBACK_INPUT.exists():
        return FALLBACK_INPUT
    raise FileNotFoundError(
        f"No checkpoint found at {DEFAULT_INPUT} or {FALLBACK_INPUT}. Run train.py first."
    )


def export_weights(input_path: Path, output_path: Path) -> None:
    """Load a training checkpoint, strip optimizer state, and save weights + config."""
    if not input_path.exists():
        raise FileNotFoundError(
            f"Source checkpoint not found at {input_path}. Run train.py first."
        )

    ckpt = torch.load(input_path, map_location="cpu")
    if "model_state_dict" not in ckpt:
        raise KeyError(f"Expected 'model_state_dict' in {input_path}")

    raw_cfg = ckpt.get("config")
    config = ModelConfig(**raw_cfg) if isinstance(raw_cfg, dict) else ModelConfig()

    # Verify weights load cleanly into ALMTransformer and stay float32
    model = ALMTransformer(config).to(device="cpu", dtype=torch.float32)
    model.load_state_dict(ckpt["model_state_dict"])
    param_count = model.count_parameters()

    export_payload = {
        "model_state_dict": {
            k: v.detach().cpu().to(dtype=torch.float32)
            for k, v in model.state_dict().items()
        },
        "config": asdict(config),
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_suffix(output_path.suffix + ".tmp")
    torch.save(export_payload, tmp_path)
    os.replace(tmp_path, output_path)

    src_mb = input_path.stat().st_size / (1024 * 1024)
    dst_mb = output_path.stat().st_size / (1024 * 1024)
    print(f"Source checkpoint: {input_path} ({src_mb:.2f} MB)")
    print(f"Exported weights:  {output_path} ({dst_mb:.2f} MB)")
    print(f"Model parameters:  {param_count:,} ({param_count / 1e6:.2f}M) [float32]")
    print(f"Exported keys:     {list(export_payload.keys())}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Strip AdamW optimizer state from checkpoints/best.pt (or latest.pt)."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=None,
        help="Path to source training checkpoint (default: checkpoints/best.pt, fallback checkpoints/latest.pt).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="Path for exported weights (default: checkpoints/alm_v0_l_35m_weights.pt).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_path = resolve_input_path(args.input)
    output_path = args.output if args.output.is_absolute() else BASE_DIR / args.output
    export_weights(input_path, output_path)


if __name__ == "__main__":
    main()
