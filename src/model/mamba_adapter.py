"""MambaContextAdapter: Linear-time State Space context compressor.

Compresses a context sequence (B, L_ctx, D) into a compact fixed set of memory vectors
(B, num_memory_tokens, D) for injection into the Transformer backbone.

Backends (strictly configured, NO silent fallback):
- "pytorch_ssm": Faithful pure-PyTorch selective SSM (Mamba-1 S6) for local Windows smoke tests.
- "mamba_ssm": Fast CUDA kernel backend from `mamba_ssm` package for Colab Linux training.
"""

from __future__ import annotations

import math
from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F

from .bitlinear import RMSNorm


class PurePyTorchMambaBlock(nn.Module):
    """Faithful pure-PyTorch Mamba-1 selective state space block (S6)."""

    def __init__(
        self,
        d_model: int,
        d_state: int = 16,
        d_conv: int = 4,
        expand: int = 2,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.d_conv = d_conv
        self.d_inner = d_model * expand
        self.dt_rank = max(1, math.ceil(d_model / 16))

        self.in_proj = nn.Linear(d_model, self.d_inner * 2, bias=False)
        self.conv1d = nn.Conv1d(
            in_channels=self.d_inner,
            out_channels=self.d_inner,
            kernel_size=d_conv,
            groups=self.d_inner,
            bias=True,
        )
        self.x_proj = nn.Linear(self.d_inner, self.dt_rank + 2 * d_state, bias=False)
        self.dt_proj = nn.Linear(self.dt_rank, self.d_inner, bias=True)

        # HiPPO-like diagonal initialization for A_log
        a_init = torch.arange(1, d_state + 1, dtype=torch.float32).repeat(self.d_inner, 1)
        self.A_log = nn.Parameter(torch.log(a_init))
        self.D = nn.Parameter(torch.ones(self.d_inner, dtype=torch.float32))
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)

        # Initialize dt_proj bias so softplus(dt) starts in a sensible positive range [0.001, 0.1]
        with torch.no_grad():
            dt = torch.exp(
                torch.rand(self.d_inner) * (math.log(0.1) - math.log(0.001)) + math.log(0.001)
            )
            inv_softplus = dt + torch.log(-torch.expm1(-dt))
            self.dt_proj.bias.copy_(inv_softplus)

    def _selective_scan(
        self,
        u: torch.Tensor,
        dt: torch.Tensor,
        A: torch.Tensor,
        B: torch.Tensor,
        C: torch.Tensor,
    ) -> torch.Tensor:
        """Run selective SSM recurrence in FP32 for numerical stability."""
        bsz, seq_len, d_inner = u.shape
        d_state = A.shape[1]

        u_f = u.float()
        dt_f = dt.float()
        B_f = B.float()
        C_f = C.float()

        # Precompute discretized transitions: dA (B, L, d_inner, N), dB_u (B, L, d_inner, N)
        dA = torch.exp(dt_f.unsqueeze(-1) * A.unsqueeze(0).unsqueeze(0))
        dB_u = dt_f.unsqueeze(-1) * B_f.unsqueeze(2) * u_f.unsqueeze(-1)

        h = torch.zeros((bsz, d_inner, d_state), device=u.device, dtype=torch.float32)
        ys: list[torch.Tensor] = []
        for t in range(seq_len):
            h = dA[:, t] * h + dB_u[:, t]
            y_t = (h * C_f[:, t].unsqueeze(1)).sum(dim=-1)
            ys.append(y_t)

        return torch.stack(ys, dim=1)  # (B, L, d_inner) in FP32

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        _, seq_len, _ = x.shape

        xz = self.in_proj(x)
        x_branch, z_branch = xz.chunk(2, dim=-1)

        # Strictly causal depthwise 1D convolution
        x_conv = F.pad(x_branch.transpose(1, 2), (self.d_conv - 1, 0))
        x_conv = F.silu(self.conv1d(x_conv)[..., :seq_len]).transpose(1, 2)

        x_dbl = self.x_proj(x_conv)
        dt_raw, B_sel, C_sel = torch.split(
            x_dbl, [self.dt_rank, self.d_state, self.d_state], dim=-1
        )
        dt = F.softplus(self.dt_proj(dt_raw))
        A = -torch.exp(self.A_log.float())

        y_fp32 = self._selective_scan(x_conv, dt, A, B_sel, C_sel)
        y = (y_fp32 + x_conv.float() * self.D.float()).to(orig_dtype)
        y = y * F.silu(z_branch)
        return self.out_proj(y)


def _build_mamba_block(
    backend: Literal["pytorch_ssm", "mamba_ssm"],
    d_model: int,
    d_state: int,
    d_conv: int,
    expand: int,
) -> nn.Module:
    if backend == "pytorch_ssm":
        return PurePyTorchMambaBlock(
            d_model=d_model,
            d_state=d_state,
            d_conv=d_conv,
            expand=expand,
        )
    if backend == "mamba_ssm":
        try:
            from mamba_ssm import Mamba  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "Config requested model.mamba_adapter.backend='mamba_ssm', but 'mamba_ssm' is not "
                "installed in this environment. Refusing silent fallback per project rules."
            ) from exc
        return Mamba(d_model=d_model, d_state=d_state, d_conv=d_conv, expand=expand)
    raise ValueError(f"Unsupported Mamba backend '{backend}'. Expected 'pytorch_ssm' or 'mamba_ssm'.")


class MambaContextAdapter(nn.Module):
    """Compresses arbitrary-length context embeddings into fixed compact memory vectors."""

    def __init__(
        self,
        hidden_size: int,
        num_layers: int = 2,
        d_state: int = 16,
        d_conv: int = 4,
        expand: int = 2,
        num_memory_tokens: int = 16,
        backend: Literal["pytorch_ssm", "mamba_ssm"] = "pytorch_ssm",
        rms_norm_eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.num_memory_tokens = num_memory_tokens
        self.backend = backend

        self.layers = nn.ModuleList(
            [
                nn.ModuleDict(
                    {
                        "norm": RMSNorm(hidden_size, eps=rms_norm_eps),
                        "mamba": _build_mamba_block(
                            backend=backend,
                            d_model=hidden_size,
                            d_state=d_state,
                            d_conv=d_conv,
                            expand=expand,
                        ),
                    }
                )
                for _ in range(num_layers)
            ]
        )
        self.final_norm = RMSNorm(hidden_size, eps=rms_norm_eps)

        # Learned memory queries compress (B, L_ctx, D) -> (B, num_memory_tokens, D)
        self.memory_queries = nn.Parameter(
            torch.randn(1, num_memory_tokens, hidden_size, dtype=torch.float32) * 0.02
        )
        self.q_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.k_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.v_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.out_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.out_norm = RMSNorm(hidden_size, eps=rms_norm_eps)
        self.pool_heads = max(1, min(4, hidden_size // 64))
        if hidden_size % self.pool_heads != 0:
            self.pool_heads = 1

    def forward(self, context_hidden: torch.Tensor) -> torch.Tensor:
        """Compress context_hidden (B, L_ctx, D) into memory vectors (B, num_memory_tokens, D)."""
        h = context_hidden
        for layer in self.layers:
            h = h + layer["mamba"](layer["norm"](h))
        h = self.final_norm(h)

        bsz, ctx_len, dim = h.shape
        head_dim = dim // self.pool_heads

        queries = self.memory_queries.expand(bsz, -1, -1)
        if not torch.is_autocast_enabled() and queries.dtype != h.dtype:
            queries = queries.to(h.dtype)

        q = self.q_proj(queries).view(bsz, self.num_memory_tokens, self.pool_heads, head_dim).transpose(1, 2)
        k = self.k_proj(h).view(bsz, ctx_len, self.pool_heads, head_dim).transpose(1, 2)
        v = self.v_proj(h).view(bsz, ctx_len, self.pool_heads, head_dim).transpose(1, 2)

        pooled = F.scaled_dot_product_attention(q, k, v, is_causal=False)
        pooled = pooled.transpose(1, 2).contiguous().view(bsz, self.num_memory_tokens, dim)
        return self.out_norm(self.out_proj(pooled))
