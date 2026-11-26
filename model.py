"""Modern decoder-only Transformer (ALM_v0_L) implemented from scratch in PyTorch.

Architecture highlights:
- Pre-norm RMSNorm
- Rotary Position Embeddings (RoPE) in pure float32
- SwiGLU feed-forward network (multiple-of-64 hidden dim for AVX2/MKL alignment)
- Weight tying between token embeddings and LM output head
- Contiguous float32 tensor layouts optimized for x86_64 CPU execution
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class ModelConfig:
    """Hyperparameters for ALM_v0_L (~35.15M parameters by default)."""

    vocab_size: int = 4096
    dim: int = 480
    n_layers: int = 8
    n_heads: int = 8
    ffn_dim: int = 2240  # 35 * 64 (AVX2-aligned), lands total params at ~35.15M
    max_seq_len: int = 384
    dropout: float = 0.1
    norm_eps: float = 1e-6
    rope_theta: float = 10000.0

    def __post_init__(self) -> None:
        if self.dim % self.n_heads != 0:
            raise ValueError(f"dim ({self.dim}) must be divisible by n_heads ({self.n_heads})")
        head_dim = self.dim // self.n_heads
        if head_dim % 2 != 0:
            raise ValueError(f"head_dim ({head_dim}) must be even for RoPE")

    @property
    def head_dim(self) -> int:
        return self.dim // self.n_heads


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization in float32."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Keep normalization numerically stable in float32
        rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x * rms) * self.weight


def precompute_rope_cache(
    max_seq_len: int,
    head_dim: int,
    theta: float = 10000.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Precompute float32 RoPE cos and sin tables of shape (1, 1, max_seq_len, head_dim // 2)."""
    half_dim = head_dim // 2
    inv_freq = 1.0 / (theta ** (torch.arange(0, half_dim, dtype=torch.float32) * 2.0 / head_dim))
    positions = torch.arange(max_seq_len, dtype=torch.float32)
    freqs = torch.outer(positions, inv_freq)  # (T, head_dim // 2)
    cos = freqs.cos().unsqueeze(0).unsqueeze(0).contiguous()  # (1, 1, T, half_dim)
    sin = freqs.sin().unsqueeze(0).unsqueeze(0).contiguous()  # (1, 1, T, half_dim)
    return cos, sin


def apply_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Apply Rotary Position Embeddings to q and k of shape (B, n_heads, T, head_dim)."""
    # Split into even/odd halves along the last dimension (pure real float32 ops)
    q1, q2 = q.chunk(2, dim=-1)
    k1, k2 = k.chunk(2, dim=-1)

    q_rot = torch.cat((q1 * cos - q2 * sin, q1 * sin + q2 * cos), dim=-1).contiguous()
    k_rot = torch.cat((k1 * cos - k2 * sin, k1 * sin + k2 * cos), dim=-1).contiguous()
    return q_rot, k_rot


class CausalSelfAttention(nn.Module):
    """Multi-head causal self-attention with RoPE and contiguous float32 layout."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.n_heads = config.n_heads
        self.head_dim = config.head_dim
        self.dim = config.dim
        self.dropout = config.dropout

        # Fused QKV projection for better x86 CPU BLAS/MKL GEMM utilization
        self.wqkv = nn.Linear(config.dim, 3 * config.dim, bias=False)
        self.wo = nn.Linear(config.dim, config.dim, bias=False)
        self.resid_dropout = nn.Dropout(config.dropout)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> torch.Tensor:
        bsz, seq_len, _ = x.shape

        qkv = self.wqkv(x)
        q, k, v = qkv.split(self.dim, dim=-1)

        # Reshape to (B, n_heads, T, head_dim) with contiguous layout
        q = q.view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2).contiguous()
        k = k.view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2).contiguous()
        v = v.view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2).contiguous()

        q, k = apply_rope(q, k, cos, sin)

        attn_dropout = self.dropout if self.training else 0.0
        out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=None,
            dropout_p=attn_dropout,
            is_causal=True,
        )

        # Merge heads back to contiguous (B, T, dim)
        out = out.transpose(1, 2).contiguous().view(bsz, seq_len, self.dim)
        out = self.resid_dropout(self.wo(out))
        return out


class SwiGLU(nn.Module):
    """SwiGLU feed-forward block: W_down(SiLU(W_gate(x)) * W_up(x))."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        # Fuse gate and up projections into one larger GEMM for faster CPU matmul
        self.w_gate_up = nn.Linear(config.dim, 2 * config.ffn_dim, bias=False)
        self.w_down = nn.Linear(config.ffn_dim, config.dim, bias=False)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = self.w_gate_up(x).chunk(2, dim=-1)
        hidden = (F.silu(gate) * up).contiguous()
        return self.dropout(self.w_down(hidden))


class TransformerBlock(nn.Module):
    """Pre-norm decoder block with RMSNorm, RoPE attention, and SwiGLU FFN."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.attn_norm = RMSNorm(config.dim, eps=config.norm_eps)
        self.attn = CausalSelfAttention(config)
        self.ffn_norm = RMSNorm(config.dim, eps=config.norm_eps)
        self.ffn = SwiGLU(config)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> torch.Tensor:
        x = x + self.attn(self.attn_norm(x), cos, sin)
        x = x + self.ffn(self.ffn_norm(x))
        return x


class ALMTransformer(nn.Module):
    """ALM_v0_L decoder-only Transformer with weight-tied embeddings and LM head."""

    def __init__(self, config: Optional[ModelConfig] = None) -> None:
        super().__init__()
        self.config = config or ModelConfig()

        self.tok_embeddings = nn.Embedding(self.config.vocab_size, self.config.dim)
        self.emb_dropout = nn.Dropout(self.config.dropout)
        self.layers = nn.ModuleList(
            [TransformerBlock(self.config) for _ in range(self.config.n_layers)]
        )
        self.final_norm = RMSNorm(self.config.dim, eps=self.config.norm_eps)
        self.lm_head = nn.Linear(self.config.dim, self.config.vocab_size, bias=False)

        # Precompute float32 RoPE buffers (non-persistent so checkpoints stay lean)
        cos, sin = precompute_rope_cache(
            self.config.max_seq_len,
            self.config.head_dim,
            self.config.rope_theta,
        )
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

        # Initialize weights before tying output head to input embeddings
        self.apply(self._init_weights)
        self._scale_residual_projections()
        self.lm_head.weight = self.tok_embeddings.weight

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def _scale_residual_projections(self) -> None:
        # GPT-2 style residual scaling for stable optimization across n_layers
        resid_std = 0.02 / math.sqrt(2.0 * self.config.n_layers)
        for block in self.layers:
            nn.init.normal_(block.attn.wo.weight, mean=0.0, std=resid_std)
            nn.init.normal_(block.ffn.w_down.weight, mean=0.0, std=resid_std)

    def count_parameters(self, trainable_only: bool = True) -> int:
        """Return exact unique parameter count (respecting weight tying)."""
        params = self.parameters() if not trainable_only else (p for p in self.parameters() if p.requires_grad)
        seen: set[int] = set()
        total = 0
        for p in params:
            if id(p) not in seen:
                seen.add(id(p))
                total += p.numel()
        return total

    def forward(
        self,
        idx: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        _, seq_len = idx.shape
        if seq_len > self.config.max_seq_len:
            raise ValueError(
                f"Input sequence length ({seq_len}) exceeds max_seq_len ({self.config.max_seq_len})"
            )

        x = self.emb_dropout(self.tok_embeddings(idx)).contiguous()
        cos = self.rope_cos[:, :, :seq_len, :]
        sin = self.rope_sin[:, :, :seq_len, :]

        for layer in self.layers:
            x = layer(x, cos, sin)

        x = self.final_norm(x).contiguous()
        logits = self.lm_head(x)

        loss: Optional[torch.Tensor] = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                targets.reshape(-1),
            )

        return logits, loss


if __name__ == "__main__":
    torch.manual_seed(42)
    cfg = ModelConfig()
    model = ALMTransformer(cfg).to(dtype=torch.float32)

    # Confirm weight tying and float32 dtype
    assert model.lm_head.weight is model.tok_embeddings.weight, "Weight tying failed!"
    assert all(p.dtype == torch.float32 for p in model.parameters()), "All params must be float32!"

    n_params = model.count_parameters()
    print("ALM_v0_L Model Configuration:")
    print(
        f"  vocab_size={cfg.vocab_size}, dim={cfg.dim}, n_layers={cfg.n_layers}, "
        f"n_heads={cfg.n_heads} (head_dim={cfg.head_dim}), ffn_dim={cfg.ffn_dim}, "
        f"max_seq_len={cfg.max_seq_len}, dropout={cfg.dropout}"
    )
    print(f"  Exact parameter count: {n_params:,} ({n_params / 1e6:.2f}M)")
    print(f"  Weight tying active:   {model.lm_head.weight is model.tok_embeddings.weight}")

    # Benchmark one forward + backward pass on CPU (float32)
    batch_size = 2
    seq_len = cfg.max_seq_len
    x = torch.randint(0, cfg.vocab_size, (batch_size, seq_len), dtype=torch.long)
    y = torch.randint(0, cfg.vocab_size, (batch_size, seq_len), dtype=torch.long)

    # Warmup pass so thread pools / MKL kernels are initialized before timing
    model.train()
    _, warm_loss = model(x, y)
    warm_loss.backward()
    model.zero_grad(set_to_none=True)

    # Timed forward + backward pass
    t0 = time.perf_counter()
    logits, loss = model(x, y)
    t1 = time.perf_counter()
    assert loss is not None
    loss.backward()
    t2 = time.perf_counter()

    fwd_ms = (t1 - t0) * 1000.0
    bwd_ms = (t2 - t1) * 1000.0
    total_ms = (t2 - t0) * 1000.0

    print(f"\nBenchmark (batch_size={batch_size}, seq_len={seq_len}, dtype=float32, device=cpu):")
    print(f"  Output logits shape: {tuple(logits.shape)} (dtype={logits.dtype})")
    print(f"  Initial loss:        {loss.item():.4f} (expected ~ln({cfg.vocab_size})={math.log(cfg.vocab_size):.4f})")
    print(f"  Forward pass:        {fwd_ms:.1f} ms")
    print(f"  Backward pass:       {bwd_ms:.1f} ms")
    print(f"  Total (fwd + bwd):   {total_ms:.1f} ms")
