"""Low-precision training optimizer with exact IEEE-754 FP32 -> BF16 Stochastic Rounding.

Phase 1 (Doktrin-Wechsel: Low-Precision-Training):
- Eliminates persistent FP32 master weights: model parameters and gradients live purely in BF16
  (2B weight + 2B grad instead of 4B + 4B).
- Computes decoupled AdamW updates transiently in FP32 registers per parameter tensor and writes
  back to BF16 using either:
    * Stochastic Rounding (stochastic_rounding=True): unbiased bit-level IEEE-754 rounding so
      sub-ULP STE updates never freeze or underflow.
    * Deterministic Round-to-Nearest-Even (stochastic_rounding=False): clean control baseline
      to quantify naive BF16 update underflow.
- Explicitly decouples optimizer moment storage (state_dtype: 'fp32' | 'bf16') from master-weight
  precision so Phase 1 isolates master weights cleanly before Phase 2 adds 8-bit optimizer states.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from typing import Any, Literal

import torch

ALLOWED_STATE_DTYPES: dict[str, torch.dtype] = {
    "fp32": torch.float32,
    "bf16": torch.bfloat16,
}


@torch.no_grad()
def stochastic_round_fp32_to_bf16(
    x_fp32: torch.Tensor,
    *,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Unbiased IEEE-754 bit-level stochastic rounding from FP32 to BF16.

    BF16 shares the exact sign bit (bit 31), 8 exponent bits (bits 30..23), and upper 7 mantissa
    bits (bits 22..16) of FP32, truncating only the lower 16 mantissa bits (bits 15..0).
    Adding a uniform 16-bit integer r in [0, 65535] to the int32 bit pattern before masking off
    the lower 16 bits carries into bit 16 with exact probability (bits & 0xFFFF) / 65536:
      - Unbiased expectation E[SR(x)] == x for both positive and negative numbers.
      - Automatically handles carry across power-of-2 exponent boundaries.
      - Exact BF16 grid points (lower 16 bits == 0) have carry probability 0 (zero perturbation).
      - Preserves +/-0.0 and +/-Inf.
    """
    if x_fp32.dtype != torch.float32:
        raise TypeError(
            f"stochastic_round_fp32_to_bf16 expects torch.float32 input, got {x_fp32.dtype}."
        )
    x_contig = x_fp32.contiguous()
    bits = x_contig.view(torch.int32)
    rand_16 = torch.randint(
        0,
        65536,
        bits.shape,
        device=bits.device,
        dtype=torch.int32,
        generator=generator,
    )
    rounded_bits = (bits + rand_16) & -65536  # -65536 == 0xFFFF0000 in two's complement int32
    return rounded_bits.view(torch.float32).to(torch.bfloat16)


def estimate_static_bytes_per_param(
    *,
    master_dtype: str,
    optimizer: str,
    optimizer_state_dtype: str = "fp32",
) -> float:
    """Return theoretical static training memory in Bytes/Parameter (weights + grads + Adam states)."""
    weight_bytes = 4.0 if master_dtype == "fp32" else 2.0
    grad_bytes = 4.0 if master_dtype == "fp32" else 2.0
    if optimizer == "adamw8bit":
        state_bytes = 2.0  # 1B m_t + 1B v_t
    elif master_dtype == "bf16":
        state_bytes = 8.0 if optimizer_state_dtype == "fp32" else 4.0
    else:
        state_bytes = 8.0  # 4B m_t + 4B v_t in FP32 AdamW
    return weight_bytes + grad_bytes + state_bytes


class BF16MasterAdamW(torch.optim.Optimizer):
    """Decoupled AdamW operating directly on BF16 master weights with optional Stochastic Rounding."""

    def __init__(
        self,
        params: Iterable[torch.Tensor] | Iterable[dict[str, Any]],
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
        *,
        stochastic_rounding: bool = True,
        state_dtype: Literal["fp32", "bf16"] = "fp32",
        sr_seed: int | None = None,
    ) -> None:
        if lr < 0.0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if eps < 0.0:
            raise ValueError(f"Invalid epsilon value: {eps}")
        if not (0.0 <= betas[0] < 1.0) or not (0.0 <= betas[1] < 1.0):
            raise ValueError(f"Invalid betas: {betas}")
        if weight_decay < 0.0:
            raise ValueError(f"Invalid weight_decay: {weight_decay}")
        if state_dtype not in ALLOWED_STATE_DTYPES:
            raise ValueError(
                f"Invalid state_dtype='{state_dtype}'. Allowed: {sorted(ALLOWED_STATE_DTYPES)}"
            )

        self.stochastic_rounding = bool(stochastic_rounding)
        self.state_dtype_name = state_dtype
        self.state_torch_dtype = ALLOWED_STATE_DTYPES[state_dtype]
        self._sr_seed = sr_seed
        self._generators: dict[torch.device, torch.Generator] = {}

        defaults = {
            "lr": lr,
            "betas": betas,
            "eps": eps,
            "weight_decay": weight_decay,
        }
        super().__init__(params, defaults)

    def _get_generator(self, device: torch.device) -> torch.Generator | None:
        if self._sr_seed is None:
            return None
        gen = self._generators.get(device)
        if gen is None:
            gen = torch.Generator(device=device)
            gen.manual_seed(self._sr_seed)
            self._generators[device] = gen
        return gen

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        """Restore optimizer state while preserving exact state_dtype (prevents PyTorch casting FP32->BF16)."""
        orig_states: dict[Any, dict[str, Any]] = {}
        for k, v in state_dict.get("state", {}).items():
            if isinstance(v, dict):
                orig_states[k] = {
                    sk: (sv.clone() if isinstance(sv, torch.Tensor) else sv)
                    for sk, sv in v.items()
                }
        super().load_state_dict(state_dict)

        saved_groups = state_dict.get("param_groups", [])
        for group, saved_group in zip(self.param_groups, saved_groups):
            for p, p_id in zip(group["params"], saved_group["params"]):
                if p_id in orig_states and p in self.state:
                    for sk, sv in orig_states[p_id].items():
                        if isinstance(sv, torch.Tensor) and sv.is_floating_point():
                            self.state[p][sk] = sv.to(
                                device=p.device, dtype=self.state_torch_dtype
                            )

    @torch.no_grad()
    def step(self, closure: Any | None = None) -> torch.Tensor | None:
        """Perform a single decoupled AdamW optimization step on BF16 master weights."""
        loss: torch.Tensor | None = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        use_sr = self.stochastic_rounding
        state_dtype = self.state_torch_dtype

        for group in self.param_groups:
            lr = float(group["lr"])
            beta1, beta2 = group["betas"]
            eps = float(group["eps"])
            weight_decay = float(group["weight_decay"])
            decay_factor = 1.0 - lr * weight_decay

            for p in group["params"]:
                if p.grad is None:
                    continue
                if p.dtype != torch.bfloat16:
                    raise TypeError(
                        f"BF16MasterAdamW requires torch.bfloat16 parameters, got {p.dtype}. "
                        "Refusing silent dtype conversion per AGENTS.md."
                    )
                if p.grad.is_sparse:
                    raise RuntimeError("BF16MasterAdamW does not support sparse gradients.")

                state = self.state[p]
                if len(state) == 0:
                    state["step"] = 0
                    state["exp_avg"] = torch.zeros(
                        p.shape, device=p.device, dtype=state_dtype
                    )
                    state["exp_avg_sq"] = torch.zeros(
                        p.shape, device=p.device, dtype=state_dtype
                    )

                state["step"] += 1
                step_val = int(state["step"])
                exp_avg: torch.Tensor = state["exp_avg"]
                exp_avg_sq: torch.Tensor = state["exp_avg_sq"]

                bias_correction1 = 1.0 - (beta1**step_val)
                bias_correction2 = 1.0 - (beta2**step_val)
                step_size = lr / bias_correction1
                inv_sqrt_bc2 = 1.0 / math.sqrt(bias_correction2)

                grad_fp32 = p.grad.float()
                gen = self._get_generator(p.device) if use_sr else None

                if state_dtype == torch.float32:
                    exp_avg.mul_(beta1).add_(grad_fp32, alpha=1.0 - beta1)
                    exp_avg_sq.mul_(beta2).addcmul_(grad_fp32, grad_fp32, value=1.0 - beta2)
                    denom = exp_avg_sq.sqrt().mul_(inv_sqrt_bc2).add_(eps)
                    w_fp32 = p.float()
                    if weight_decay != 0.0:
                        w_fp32.mul_(decay_factor)
                    w_fp32.addcdiv_(exp_avg, denom, value=-step_size)
                else:
                    m_fp32 = exp_avg.float().mul_(beta1).add_(grad_fp32, alpha=1.0 - beta1)
                    v_fp32 = exp_avg_sq.float().mul_(beta2).addcmul_(
                        grad_fp32, grad_fp32, value=1.0 - beta2
                    )
                    if use_sr:
                        exp_avg.copy_(stochastic_round_fp32_to_bf16(m_fp32, generator=gen))
                    else:
                        exp_avg.copy_(m_fp32.to(torch.bfloat16))
                    exp_avg_sq.copy_(v_fp32.to(torch.bfloat16))
                    denom = v_fp32.sqrt().mul_(inv_sqrt_bc2).add_(eps)
                    w_fp32 = p.float()
                    if weight_decay != 0.0:
                        w_fp32.mul_(decay_factor)
                    w_fp32.addcdiv_(m_fp32, denom, value=-step_size)

                if use_sr:
                    p.copy_(stochastic_round_fp32_to_bf16(w_fp32, generator=gen))
                else:
                    p.copy_(w_fp32.to(torch.bfloat16))

        return loss
