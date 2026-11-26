# ALM_v0_L

An open-source, open-weight **35.15M-parameter** reasoning Transformer trained **100% from scratch in PyTorch** with explicit `<|think|> ... <|/think|>` planning.

Built with zero external pretrained weights or downloads, `ALM_v0_L` implements a modern decoder-only Transformer architecture and full local training/inference pipeline optimized for `float32` CPU execution (including Intel `x86_64` macOS with AVX2/MKL).

## Release Status (Version 0 Family)

- **`v0.0.5` (Current Pre-Release):** Trained for **50 optimizer steps** (`307,200` tokens) as an early pre-release checkpoint in the version 0 family.
- **`v0.7.5` (First Mature Target):** Planned at **750 optimizer steps** (`4.61M` tokens) across the full cosine learning rate schedule.

---

## Architecture

Implemented from scratch in [`model.py`](model.py):

- **Parameters:** `35,151,840` (`35.15M`) with weight tying between input token embeddings and the output LM head
- **Tokenizer:** Custom local 4,096-vocab Byte-Level BPE (`tokenizer/bpe_4k.json`) with dedicated special tokens `<|pad|>`, `<|bos|>`, `<|eos|>`, `<|unk|>`, `<|think|>`, `<|/think|>`
- **Layers & Dimensions:** `n_layers = 8`, `dim = 480`, `n_heads = 8` (`head_dim = 60`), `ffn_dim = 2240`, `max_seq_len = 384`, `dropout = 0.1`
- **Core Components:**
  - Pre-norm **RMSNorm**
  - **Rotary Position Embeddings (RoPE)** in `float32`
  - **SwiGLU** feed-forward layers (fused gate/up projection)
  - Multi-head causal self-attention with fused QKV projection

---

## Repository Layout

```text
ALM_v0_L/
├── .gitignore
├── requirements.txt
├── README.md
├── prepare_data.py         # Trains local BPE tokenizer & builds train.bin / val.bin
├── model.py                # 35.15M Transformer architecture & CPU fwd/bwd benchmark
├── train.py                # CPU-optimized AdamW training loop with resume & --run-steps
├── export_weights.py       # Strips AdamW optimizer state into alm_v0_l_35m_weights.pt
├── generate.py             # Streaming CPU inference with --plan (<|think|>) support
├── tokenizer/
│   └── bpe_4k.json         # Trained 4,096-token Byte-Level BPE tokenizer
├── data/
│   └── raw_text/           # Place articles.txt and my_writing.txt here (gitignored)
└── checkpoints/            # Training & exported .pt checkpoints (gitignored)
```

---

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

---

## Usage

### 1. Prepare Tokenizer & Binary Dataset
Place your corpus files in `data/raw_text/articles.txt` and `data/raw_text/my_writing.txt`, then run:

```bash
python prepare_data.py
```

This trains `tokenizer/bpe_4k.json` locally, repeats `my_writing.txt` 25× so `<|think|>` reasoning examples account for roughly 25% of the compiled corpus, and writes `uint16` memory-mapped arrays to `data/train.bin` (90%) and `data/val.bin` (10%).

### 2. Verify Model & Benchmark CPU Throughput
```bash
python model.py
```

### 3. Train from Scratch
```bash
# Quick 12-step smoke test (logs every step)
python train.py --smoke-test

# Full 750-step training run (batch_size=2, grad_accum=8 -> 6,144 tokens/step)
python train.py --max-steps 750

# Or train in chunks while preserving the 750-step cosine schedule
python train.py --run-steps 50
python train.py --resume checkpoints/latest.pt --run-steps 50
```

`train.py` sets `torch.set_num_threads()` to physical CPU cores, evaluates validation loss every 50 steps, and saves `checkpoints/best.pt` and `checkpoints/latest.pt`.

### 4. Export Inference-Only Weights (~140 MB)
Strip out the AdamW optimizer state from `checkpoints/best.pt` so only the `35.15M` model weights and `ModelConfig` remain:

```bash
python export_weights.py
# Output: checkpoints/alm_v0_l_35m_weights.pt
```

### 5. Generate Text with `<|think|>` Planning
```bash
python generate.py \
  --prompt "Prompt: What is the difference between democracy and communism?" \
  --plan \
  --max-tokens 200 \
  --temperature 0.8 \
  --top-k 40
```

Passing `--plan` appends `\n<|think|>\n` to the prompt, prints the model's reasoning outline in bracketed/dim text (`[think] ... [/think]`), and streams the final answer after `<|/think|>`. `generate.py` loads `checkpoints/best.pt` automatically (falling back to `checkpoints/latest.pt`).
