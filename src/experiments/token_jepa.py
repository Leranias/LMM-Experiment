"""Spur E (Token-Value Multiplier): Multi-Depth Soft Self-Distillation & Causal LLM-JEPA.

Two strictly isolated, strictly causal, 0-extra-inference-byte ablations designed for the
40M MLA + 0.64-Bit LowRankBitLinear (Edge 1.58-Bit) + Engram proxy under BF16+SR+int8_mSR:

1. ``e2a_self_distill_deep`` — Deep Supervision + Exact Chunked Full-Vocab Soft Self-Distillation:
   - Attaches a forward hook at exact midpoint layer ``L // 2 - 1`` (layer 5 of 12, right after
     Engram #2) and projects ``h_mid`` through the EXISTING ``norm``, ``embed_out_proj``, and
     ``lm_head`` with **detached head weights** (0 extra parameters, 0 inference bytes, 0
     calibration drift on the final readout head, and 0 ``grad_w`` accumulation into ``lm_head``).
   - Uses a single-pass, zero-recompute custom autograd function ``ChunkedSelfDistillCEKLFn``
     (``chunk_size=128``, ~223 MiB peak transient VRAM on ``V=151,936``, only ``[N, D]`` saved
     for backward) to compute BOTH exact FP32 hard intermediate CE and exact FP32 temperature-
     scaled soft KL distillation ``T^2 * KL(softmax(z_final.detach() W^T / T) || softmax(z_mid W^T / T))``
     (``T = 2.0``) with a linear warmup ramp on the KL term so step-0 noise never distills.

2. ``e2b_latent_jepa`` — Causal Multi-Horizon Latent JEPA + VICReg Anti-Collapse:
   - Adds a lightweight pointwise training-only predictor MLP ``P(h_t)`` (``512 -> 256 -> 512``,
     tagged ``training_only_for_inference = True`` -> 0.00 MB extra inference bytes!) operating
     in full ``model.norm`` hidden space (``512-d``, strictly disjoint from ``128-d`` logit space).
   - Trains ``P(h_t)`` to predict the stop-grad, document-boundary-safe multi-horizon future
     latent target ``target_t = LayerNorm(mean(h_{t+1 .. t+H}.detach()))`` (``H = 4``) via
     scale-invariant cosine prediction loss + VICReg variance & off-diagonal covariance
     regularization to prevent dimensional collapse in 0.64-Bit LowRankBitLinear blocks.

All experiments obey AGENTS.md: zero modifications to base model/training/config files,
strict causality (no future token ever enters ``h_t`` or ``P(h_t)``), and 0 extra inference bytes.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from src.experiments import ExperimentSpec
except ImportError:  # Standalone worktree fallback before merging into lab branch

    @dataclass
    class ExperimentSpec:  # type: ignore[no-redef]
        name: str
        track: str
        description: str
        patch_model: Callable[[nn.Module, Any], dict[str, Any] | None] | None = None
        build_optimizer: Callable[[nn.Module, Any], torch.optim.Optimizer] | None = None
        compute_loss: (
            Callable[
                [nn.Module, dict[str, torch.Tensor], dict[str, torch.Tensor], int],
                torch.Tensor,
            ]
            | None
        ) = None
        collect_diagnostics: Callable[[nn.Module], dict[str, float]] | None = None
        transform_batch: Callable[[dict[str, Any], int, nn.Module], dict[str, Any]] | None = None
        after_step: (
            Callable[[nn.Module, dict[str, Any], dict[str, torch.Tensor], int], None] | None
        ) = None
        needs_logits: bool | None = None


# ---------------------------------------------------------------------------
# Shared Helpers (Detached Head Reuse, Boundary Masking, Effective Rank)
# ---------------------------------------------------------------------------


def _base_training_loss(base_out: dict[str, torch.Tensor]) -> torch.Tensor:
    loss = base_out["loss"]
    aux = base_out.get("aux_loss")
    if aux is not None:
        loss = loss + aux
    return loss


def _detached_rms_norm(x: torch.Tensor, norm_mod: nn.Module) -> torch.Tensor:
    """Apply an existing RMSNorm with detached weight so final readout norm stays unperturbed."""
    w = norm_mod.weight.detach()
    if w.dtype != x.dtype:
        w = w.to(x.dtype)
    eps = float(getattr(norm_mod, "eps", 1e-6))
    if x.is_cuda and torch.is_autocast_enabled():
        ac_dtype = torch.get_autocast_dtype(x.device.type)
        if x.dtype == ac_dtype and ac_dtype in (torch.bfloat16, torch.float16):
            with torch.amp.autocast(device_type=x.device.type, enabled=False):
                return F.rms_norm(x, (x.shape[-1],), w, eps)
    return F.rms_norm(x, (x.shape[-1],), w, eps)


def _detached_linear(x: torch.Tensor, lin_mod: nn.Linear) -> torch.Tensor:
    """Apply an existing nn.Linear with detached weights/bias (0 parameter corruption)."""
    w = lin_mod.weight.detach()
    b = lin_mod.bias.detach() if lin_mod.bias is not None else None
    if not torch.is_autocast_enabled():
        if w.dtype != x.dtype:
            w = w.to(x.dtype)
        if b is not None and b.dtype != x.dtype:
            b = b.to(x.dtype)
    return F.linear(x, w, b)


def _resolve_target_labels(
    batch: dict[str, Any],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Extract (target_ids, labels, ignore_index) of shape [B, T] cleanly from a batch dict."""
    input_ids = batch["input_ids"]
    labels = batch.get("labels", input_ids)
    if labels is None:
        labels = input_ids
    ignore_index = int(batch.get("ignore_index", -100))
    if input_ids.device != device:
        input_ids = input_ids.to(device)
    if labels.device != device:
        labels = labels.to(device)
    return input_ids, labels, ignore_index


def _resolve_eos_token_id(model: nn.Module, batch: dict[str, Any]) -> int | None:
    eos_val = batch.get("eos_token_id")
    if eos_val is not None:
        if isinstance(eos_val, torch.Tensor):
            return int(eos_val.item())
        return int(eos_val)
    cached_eos = getattr(model, "_jepa_eos_token_id", None)
    if cached_eos is not None:
        return int(cached_eos)
    cfg = getattr(model, "cfg", None)
    if cfg is not None and getattr(cfg, "vocab_size", None) == 151936:
        # Qwen2.5 default <|endoftext|> token ID
        return 151643
    return None


@torch.no_grad()
def compute_shannon_effective_rank_from_cov(cov_fp32: torch.Tensor, eps: float = 1e-12) -> float:
    """Compute exact Shannon entropy effective rank exp(H(sigma)) from a [D, D] covariance matrix.

    Given eigenvalues lambda_i >= 0 of Cov(h), singular values of centered H scale as
    sigma_i = sqrt(lambda_i). Normalizing p_i = sigma_i / sum(sigma) yields
    effective rank in [1.0, D] measuring true representation dimensionality (anti-collapse).
    """
    if cov_fp32.ndim != 2 or cov_fp32.shape[0] != cov_fp32.shape[1] or cov_fp32.shape[0] == 0:
        return 0.0
    cov_f64 = cov_fp32.to(torch.float64)
    sym = 0.5 * (cov_f64 + cov_f64.t())
    eigvals = torch.linalg.eigvalsh(sym)
    max_eig = float(eigvals.max().item())
    if not math.isfinite(max_eig) or max_eig <= eps:
        return 0.0
    # Zero out numerical roundoff eigenvalues (e.g. ~1e-15 on exact rank-1 matrices)
    eigvals = torch.where(eigvals > max_eig * 1e-10, eigvals, torch.zeros_like(eigvals))
    sigmas = torch.sqrt(eigvals)
    total = float(sigmas.sum().item())
    if not math.isfinite(total) or total <= eps:
        return 0.0
    probs = sigmas / total
    nonzero = probs[probs > eps]
    entropy = float(-(nonzero * nonzero.log()).sum().item())
    if not math.isfinite(entropy):
        return 0.0
    return float(math.exp(entropy))


def strip_training_only_modules(model: nn.Module) -> list[str]:
    """Remove all training-only submodules & hooks attached by token_jepa for clean deployment.

    Returns the list of removed attribute names. After calling this helper, ``model.state_dict()``
    and inference behavior are bit-identical to the unmodified baseline model.
    """
    removed: list[str] = []
    for state_attr in ("_e2a_state", "_e2b_state"):
        state = getattr(model, state_attr, None)
        if state is not None:
            for handle in getattr(state, "hook_handles", ()):
                handle.remove()
            delattr(model, state_attr)
            removed.append(state_attr)

    to_delete = [
        name
        for name, child in list(model.named_children())
        if getattr(child, "training_only_for_inference", False)
        or getattr(child, "_is_training_only", False)
    ]
    for name in to_delete:
        delattr(model, name)
        removed.append(name)
    return removed


# ---------------------------------------------------------------------------
# Ablation E2A: Deep Supervision + Exact Chunked Full-Vocab Soft Self-Distillation
# ---------------------------------------------------------------------------


class ChunkedSelfDistillCEKLFn(torch.autograd.Function):
    """Single-pass, zero-recompute chunked CE + temperature-scaled soft-KL self-distillation.

    Memory profile for ``V = 151,936`` and ``chunk_size = 128``:
    - At most 3 transient ``[chunk_size, V]`` FP32 tensors alive simultaneously (~223 MiB),
      allocated and freed inside ``forward()``.
    - Saves ONLY ``grad_student`` of shape ``[N, D]`` (~0.5 MiB for ``N=2040, D=128``) for
      ``backward()``.
    - Strictly treats ``teacher_hidden_2d``, ``lm_weight``, and ``lm_bias`` as detached
      (returns ``None`` gradients for them) -> zero perturbation of the final readout head
      and zero ``grad_w`` GEMM overhead on ``[V, D]``.
    """

    @staticmethod
    def forward(
        ctx: torch.autograd.function.FunctionCtx,
        student_hidden_2d: torch.Tensor,
        teacher_hidden_2d: torch.Tensor,
        lm_weight: torch.Tensor,
        labels_1d: torch.Tensor,
        lm_bias: torch.Tensor | None,
        temperature: float,
        ce_weight: float,
        kl_weight: float,
        chunk_size: int,
        ignore_index: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if student_hidden_2d.ndim != 2 or teacher_hidden_2d.ndim != 2:
            raise ValueError(
                "ChunkedSelfDistillCEKLFn expects 2D [N, D] student and teacher hidden states, "
                f"got {tuple(student_hidden_2d.shape)} and {tuple(teacher_hidden_2d.shape)}."
            )
        if student_hidden_2d.shape != teacher_hidden_2d.shape:
            raise ValueError(
                f"Student shape {tuple(student_hidden_2d.shape)} != teacher shape "
                f"{tuple(teacher_hidden_2d.shape)}."
            )
        if lm_weight.ndim != 2 or lm_weight.shape[1] != student_hidden_2d.shape[1]:
            raise ValueError(
                f"lm_weight shape {tuple(lm_weight.shape)} incompatible with D={student_hidden_2d.shape[1]}."
            )
        if labels_1d.ndim != 1 or labels_1d.shape[0] != student_hidden_2d.shape[0]:
            raise ValueError(
                f"labels_1d shape {tuple(labels_1d.shape)} incompatible with N={student_hidden_2d.shape[0]}."
            )
        if temperature <= 0.0:
            raise ValueError(f"temperature must be > 0, got {temperature}.")
        if ce_weight < 0.0 or kl_weight < 0.0:
            raise ValueError(
                f"ce_weight ({ce_weight}) and kl_weight ({kl_weight}) must be >= 0."
            )
        if chunk_size < 1:
            raise ValueError(f"chunk_size must be >= 1, got {chunk_size}.")

        n_tokens, hidden_dim = student_hidden_2d.shape
        if torch.is_autocast_enabled():
            compute_dtype = torch.get_autocast_dtype(student_hidden_2d.device.type)
        else:
            compute_dtype = student_hidden_2d.dtype
        acc_dtype = torch.float64 if compute_dtype == torch.float64 else torch.float32

        need_s_grad = bool(ctx.needs_input_grad[0])
        ctx.s_dtype = student_hidden_2d.dtype

        zero_scalar = student_hidden_2d.new_zeros((), dtype=acc_dtype)
        if n_tokens == 0 or (ce_weight == 0.0 and kl_weight == 0.0):
            grad_s = (
                torch.zeros(
                    (n_tokens, hidden_dim),
                    device=student_hidden_2d.device,
                    dtype=compute_dtype,
                )
                if need_s_grad
                else None
            )
            ctx.save_for_backward(grad_s)
            ce_out = zero_scalar.detach().clone()
            kl_out = zero_scalar.detach().clone()
            ctx.mark_non_differentiable(ce_out, kl_out)
            return zero_scalar, ce_out, kl_out

        s_comp = student_hidden_2d.detach().to(compute_dtype)
        t_comp = teacher_hidden_2d.detach().to(compute_dtype)
        w_comp = lm_weight.detach().to(compute_dtype)
        b_comp = lm_bias.detach().to(compute_dtype) if lm_bias is not None else None
        labels_long = labels_1d.to(torch.long)

        valid_mask = labels_long != ignore_index
        valid_count = valid_mask.sum()
        if int(valid_count.item()) == 0:
            grad_s = (
                torch.zeros(
                    (n_tokens, hidden_dim),
                    device=student_hidden_2d.device,
                    dtype=compute_dtype,
                )
                if need_s_grad
                else None
            )
            ctx.save_for_backward(grad_s)
            ce_out = zero_scalar.detach().clone()
            kl_out = zero_scalar.detach().clone()
            ctx.mark_non_differentiable(ce_out, kl_out)
            return zero_scalar, ce_out, kl_out

        inv_valid = 1.0 / valid_count.to(acc_dtype)
        inv_T = 1.0 / float(temperature)
        t_sq = float(temperature) * float(temperature)

        ce_sum = student_hidden_2d.new_zeros((), dtype=acc_dtype)
        kl_sum = student_hidden_2d.new_zeros((), dtype=acc_dtype)
        grad_s = torch.empty_like(s_comp) if need_s_grad else None

        for start in range(0, n_tokens, chunk_size):
            end = min(start + chunk_size, n_tokens)
            c = end - start
            sc = s_comp[start:end]
            yc = labels_long[start:end]
            mc = valid_mask[start:end]
            mc_f = mc.to(acc_dtype)
            safe_yc = torch.where(mc, yc, 0)

            p_t: torch.Tensor | None = None
            teacher_neg_ent: torch.Tensor | None = None
            if kl_weight > 0.0:
                tc = t_comp[start:end]
                t_logits = F.linear(tc, w_comp, b_comp).to(acc_dtype)
                t_logits.mul_(inv_T)
                t_logits.sub_(torch.logsumexp(t_logits, dim=-1, keepdim=True))  # in-place log p_t
                p_t = t_logits.exp()
                t_logits.mul_(p_t)  # in-place p_t * log p_t (0 extra [c, V] temp)
                teacher_neg_ent = t_logits.sum(dim=-1)
                del t_logits

            s_logits = F.linear(sc, w_comp, b_comp).to(acc_dtype)
            grad_buf: torch.Tensor | None = None

            if ce_weight > 0.0:
                s_lse1 = torch.logsumexp(s_logits, dim=-1, keepdim=True)
                s_log_p1 = s_logits - s_lse1
                nll_row = -s_log_p1.gather(dim=-1, index=safe_yc.unsqueeze(-1)).squeeze(-1)
                ce_sum = ce_sum + (nll_row * mc_f).sum()

                if need_s_grad:
                    grad_buf = s_log_p1.exp_()
                    grad_buf.scatter_add_(
                        dim=-1,
                        index=safe_yc.unsqueeze(-1),
                        src=(-mc_f).unsqueeze(-1),
                    )
                    grad_buf.mul_(ce_weight)
                else:
                    del s_log_p1

            if kl_weight > 0.0:
                assert p_t is not None and teacher_neg_ent is not None
                # Transform s_logits in-place into log q_T = log_softmax(s_logits / T)
                s_logits.mul_(inv_T)
                s_logits.sub_(torch.logsumexp(s_logits, dim=-1, keepdim=True))
                # Row-wise dot product sum_v p_t * log q_T with ZERO [c, V] intermediate allocation
                cross_dot = torch.bmm(
                    p_t.unsqueeze(1), s_logits.unsqueeze(2)
                ).reshape(c)
                kl_row = (teacher_neg_ent - cross_dot).clamp(min=0.0)
                kl_sum = kl_sum + (kl_row * mc_f).sum()

                if need_s_grad:
                    # Analytical gradient of (kl_weight * T^2 * KL(p_t || q_T)) w.r.t. s_logits:
                    # d/ds = kl_weight * T * (q_T - p_t)
                    s_logits.exp_()
                    s_logits.sub_(p_t)
                    if grad_buf is None:
                        s_logits.mul_(kl_weight * float(temperature))
                        grad_buf = s_logits
                    else:
                        grad_buf.add_(s_logits, alpha=kl_weight * float(temperature))
                        del s_logits
                else:
                    del s_logits
                del p_t
            else:
                del s_logits

            if need_s_grad and grad_buf is not None:
                assert grad_s is not None
                grad_buf.mul_((mc_f * inv_valid).unsqueeze(-1))
                dlogits = grad_buf.to(compute_dtype)
                del grad_buf
                grad_s[start:end] = dlogits @ w_comp
                del dlogits

        ce_mean = ce_sum * inv_valid
        kl_mean = kl_sum * inv_valid
        combined = ce_mean * float(ce_weight) + kl_mean * (float(kl_weight) * t_sq)

        ctx.save_for_backward(grad_s)
        ce_diag = ce_mean.detach()
        kl_diag = kl_mean.detach()
        ctx.mark_non_differentiable(ce_diag, kl_diag)
        return combined, ce_diag, kl_diag

    @staticmethod
    def backward(
        ctx: torch.autograd.function.FunctionCtx,
        grad_combined: torch.Tensor,
        _grad_ce: torch.Tensor | None,
        _grad_kl: torch.Tensor | None,
    ) -> tuple[
        torch.Tensor | None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
    ]:
        (grad_s,) = ctx.saved_tensors
        out_s: torch.Tensor | None = None
        if grad_s is not None:
            out_s = (grad_s * grad_combined.to(grad_s.dtype)).to(ctx.s_dtype)
        return out_s, None, None, None, None, None, None, None, None, None


def chunked_self_distill_ce_kl(
    student_hidden: torch.Tensor,
    teacher_hidden: torch.Tensor,
    lm_weight: torch.Tensor,
    labels: torch.Tensor,
    *,
    lm_bias: torch.Tensor | None = None,
    temperature: float = 2.0,
    ce_weight: float = 0.15,
    kl_weight: float = 0.25,
    chunk_size: int = 128,
    ignore_index: int = -100,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute exact chunked intermediate CE + T^2 * KL self-distillation loss."""
    s_2d = student_hidden.reshape(-1, student_hidden.shape[-1])
    t_2d = teacher_hidden.detach().reshape(-1, teacher_hidden.shape[-1])
    y_1d = labels.reshape(-1)
    return ChunkedSelfDistillCEKLFn.apply(
        s_2d,
        t_2d,
        lm_weight.detach(),
        y_1d,
        lm_bias.detach() if lm_bias is not None else None,
        float(temperature),
        float(ce_weight),
        float(kl_weight),
        int(chunk_size),
        int(ignore_index),
    )


@dataclass
class _E2ASelfDistillState:
    mid_layer_idx: int
    temperature: float = 2.0
    ce_weight: float = 0.15
    kl_weight: float = 0.25
    kl_warmup_steps: int = 100
    chunk_size: int = 128
    hook_handles: list[Any] = field(default_factory=list)
    captured_h_mid: torch.Tensor | None = None
    captured_z_final: torch.Tensor | None = None
    # Running diagnostics (plain floats, zero VRAM retention)
    steps_seen: int = 0
    last_mid_ce: float = 0.0
    last_mid_kl: float = 0.0
    last_aux_total: float = 0.0
    last_kl_weight: float = 0.0
    last_mid_to_final_cos: float = 0.0
    ema_mid_ce: float = 0.0
    ema_mid_kl: float = 0.0
    ema_mid_to_final_cos: float = 0.0


def patch_model_e2a_self_distill_deep(
    model: nn.Module,
    cfg: Any = None,
    *,
    mid_layer_idx: int | None = None,
    temperature: float = 2.0,
    ce_weight: float = 0.15,
    kl_weight: float = 0.25,
    kl_warmup_steps: int = 100,
    chunk_size: int = 128,
) -> dict[str, Any]:
    """Attach zero-parameter midpoint exit & final-latent hooks for ``e2a_self_distill_deep``."""
    del cfg  # Uses model architecture directly; never modifies config
    layers = getattr(model, "layers", None)
    if layers is None or len(layers) < 2:
        raise ValueError(
            "e2a_self_distill_deep requires model.layers with at least 2 blocks."
        )
    if not hasattr(model, "norm") or not hasattr(model, "lm_head"):
        raise ValueError("e2a_self_distill_deep requires model.norm and model.lm_head.")

    num_layers = len(layers)
    resolved_mid = (
        max(0, (num_layers // 2) - 1) if mid_layer_idx is None else int(mid_layer_idx)
    )
    if not (0 <= resolved_mid < num_layers - 1):
        raise ValueError(
            f"mid_layer_idx={resolved_mid} must satisfy 0 <= mid_layer_idx < num_layers - 1 ({num_layers - 1})."
        )

    # Clean up prior hooks if re-patched
    old_state = getattr(model, "_e2a_state", None)
    if old_state is not None:
        for h in getattr(old_state, "hook_handles", ()):
            h.remove()

    state = _E2ASelfDistillState(
        mid_layer_idx=resolved_mid,
        temperature=float(temperature),
        ce_weight=float(ce_weight),
        kl_weight=float(kl_weight),
        kl_warmup_steps=int(kl_warmup_steps),
        chunk_size=int(chunk_size),
    )

    def _hook_mid(_mod: nn.Module, _inp: tuple[Any, ...], out: Any) -> None:
        if model.training and torch.is_grad_enabled():
            tensor_out = out[0] if isinstance(out, tuple) else out
            if isinstance(tensor_out, torch.Tensor):
                state.captured_h_mid = tensor_out

    def _hook_final(_mod: nn.Module, _inp: tuple[Any, ...], out: Any) -> None:
        if model.training and torch.is_grad_enabled():
            tensor_out = out[0] if isinstance(out, tuple) else out
            if isinstance(tensor_out, torch.Tensor):
                state.captured_z_final = tensor_out.detach()

    h1 = layers[resolved_mid].register_forward_hook(_hook_mid)
    final_hook_mod = (
        model.embed_out_proj
        if getattr(model, "embed_out_proj", None) is not None
        else model.norm
    )
    h2 = final_hook_mod.register_forward_hook(_hook_final)
    state.hook_handles.extend([h1, h2])
    model._e2a_state = state  # type: ignore[attr-defined]

    return {
        "mid_layer_idx": resolved_mid,
        "num_layers": num_layers,
        "temperature": float(temperature),
        "ce_weight": float(ce_weight),
        "kl_weight": float(kl_weight),
        "kl_warmup_steps": int(kl_warmup_steps),
        "chunk_size": int(chunk_size),
        "extra_params": 0,
    }


def compute_loss_e2a_self_distill_deep(
    model: nn.Module,
    batch: dict[str, Any],
    base_out: dict[str, torch.Tensor],
    step: int,
) -> torch.Tensor:
    """Primary CE loss + intermediate L//2 hard CE & soft KL self-distillation (0 extra params)."""
    base_loss = _base_training_loss(base_out)
    state: _E2ASelfDistillState | None = getattr(model, "_e2a_state", None)
    if state is None:
        raise RuntimeError(
            "e2a_self_distill_deep state missing: call patch_model before compute_loss."
        )

    h_mid = state.captured_h_mid
    z_final = state.captured_z_final
    # Always release activation references immediately so VRAM is never pinned across steps
    state.captured_h_mid = None
    state.captured_z_final = None

    if not model.training or not torch.is_grad_enabled():
        return base_loss
    if h_mid is None or z_final is None:
        raise RuntimeError(
            "e2a_self_distill_deep hooks did not capture intermediate/final activations. "
            "Ensure model.forward() ran in train mode with gradients enabled (and without "
            "gradient checkpointing suppressing layer hooks)."
        )

    _, labels, ignore_index = _resolve_target_labels(batch, h_mid.device)
    target_len = int(labels.shape[1])
    if target_len < 2:
        return base_loss

    # Align h_mid and z_final to target slice (strips any MLA context prefix or Mamba mem prefix)
    h_mid_target = h_mid[:, -target_len:, :]
    z_final_target = z_final[:, -target_len:, :]

    # Reuse EXISTING norm & embed_out_proj with detached weights (0 extra params, 0 head drift)
    h_mid_norm = _detached_rms_norm(h_mid_target, model.norm)
    embed_out_proj = getattr(model, "embed_out_proj", None)
    if embed_out_proj is not None:
        z_mid_target = _detached_linear(h_mid_norm, embed_out_proj)
    else:
        z_mid_target = h_mid_norm

    shift_z_mid = z_mid_target[:, :-1, :].contiguous()
    shift_z_final = z_final_target[:, :-1, :].contiguous()
    shift_labels = labels[:, 1:].contiguous()

    # Smooth warmup ramp on KL distillation so early random teacher logits never pollute layers 0..L//2
    if state.kl_warmup_steps > 0:
        eff_step = max(1, int(step))
        kl_ramp = min(1.0, float(eff_step) / float(state.kl_warmup_steps))
    else:
        kl_ramp = 1.0
    eff_kl_weight = state.kl_weight * kl_ramp

    aux_loss, ce_diag, kl_diag = chunked_self_distill_ce_kl(
        shift_z_mid,
        shift_z_final,
        model.lm_head.weight,
        shift_labels,
        lm_bias=model.lm_head.bias,
        temperature=state.temperature,
        ce_weight=state.ce_weight,
        kl_weight=eff_kl_weight,
        chunk_size=state.chunk_size,
        ignore_index=ignore_index,
    )

    with torch.no_grad():
        mid_ce_f = float(ce_diag.item())
        mid_kl_f = float(kl_diag.item())
        aux_f = float(aux_loss.detach().item())
        cos_f = float(
            F.cosine_similarity(
                shift_z_mid.detach().float().reshape(-1, shift_z_mid.shape[-1]),
                shift_z_final.detach().float().reshape(-1, shift_z_final.shape[-1]),
                dim=-1,
                eps=1e-6,
            )
            .mean()
            .item()
        )
        state.steps_seen += 1
        state.last_mid_ce = mid_ce_f
        state.last_mid_kl = mid_kl_f
        state.last_aux_total = aux_f
        state.last_kl_weight = float(eff_kl_weight)
        state.last_mid_to_final_cos = cos_f
        beta = 0.9 if state.steps_seen > 1 else 0.0
        state.ema_mid_ce = beta * state.ema_mid_ce + (1.0 - beta) * mid_ce_f
        state.ema_mid_kl = beta * state.ema_mid_kl + (1.0 - beta) * mid_kl_f
        state.ema_mid_to_final_cos = beta * state.ema_mid_to_final_cos + (1.0 - beta) * cos_f

    return base_loss + aux_loss.to(base_loss.dtype)


def collect_diagnostics_e2a_self_distill_deep(model: nn.Module) -> dict[str, float]:
    state: _E2ASelfDistillState | None = getattr(model, "_e2a_state", None)
    if state is None:
        return {}
    return {
        "e2a_mid_layer_idx": float(state.mid_layer_idx),
        "e2a_steps_seen": float(state.steps_seen),
        "e2a_mid_ce_last": round(state.last_mid_ce, 5),
        "e2a_mid_ce_ema": round(state.ema_mid_ce, 5),
        "e2a_mid_kl_last": round(state.last_mid_kl, 5),
        "e2a_mid_kl_ema": round(state.ema_mid_kl, 5),
        "e2a_aux_loss_last": round(state.last_aux_total, 5),
        "e2a_eff_kl_weight_last": round(state.last_kl_weight, 5),
        "e2a_mid_to_final_cos_last": round(state.last_mid_to_final_cos, 5),
        "e2a_mid_to_final_cos_ema": round(state.ema_mid_to_final_cos, 5),
        "e2a_extra_inference_bytes": 0.0,
    }


# ---------------------------------------------------------------------------
# Ablation E2B: Causal LLM-JEPA (Multi-Horizon Latent Predictive Objective + VICReg)
# ---------------------------------------------------------------------------


class CausalJEPAPredictor(nn.Module):
    """Pointwise training-only MLP predictor P(h_t) for Causal LLM-JEPA (0 inference bytes).

    Strictly pointwise across sequence positions (LayerNorm -> Linear -> LayerNorm -> SiLU -> Linear
    along the hidden dimension only), guaranteeing zero future-token mixing. Discarded completely
    at inference/eval (marked ``training_only_for_inference = True``).
    """

    training_only_for_inference: bool = True
    _is_training_only: bool = True

    def __init__(
        self,
        hidden_size: int,
        bottleneck_dim: int | None = None,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.bottleneck_dim = (
            max(32, self.hidden_size // 2) if bottleneck_dim is None else int(bottleneck_dim)
        )
        self.training_only_for_inference = True
        self._is_training_only = True

        self.in_norm = nn.LayerNorm(self.hidden_size, eps=eps)
        self.fc1 = nn.Linear(self.hidden_size, self.bottleneck_dim, bias=False)
        self.mid_norm = nn.LayerNorm(self.bottleneck_dim, eps=eps)
        self.fc2 = nn.Linear(self.bottleneck_dim, self.hidden_size, bias=True)
        self.reset_parameters()
        for sub in self.modules():
            sub.training_only_for_inference = True  # type: ignore[attr-defined]
            sub._is_training_only = True  # type: ignore[attr-defined]

    def reset_parameters(self) -> None:
        # Kaiming SiLU gain (~sqrt(2/fan_in)) keeps P(h_t) near unit scale for smooth VICReg start
        nn.init.normal_(self.fc1.weight, mean=0.0, std=math.sqrt(2.0 / self.hidden_size))
        nn.init.normal_(self.fc2.weight, mean=0.0, std=math.sqrt(2.0 / self.bottleneck_dim))
        nn.init.zeros_(self.fc2.bias)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        if not torch.is_autocast_enabled() and h.dtype != self.fc1.weight.dtype:
            h = h.to(self.fc1.weight.dtype)
        x = self.in_norm(h)
        x = self.fc1(x)
        x = F.silu(self.mid_norm(x))
        return self.fc2(x)


def compute_document_ids(
    input_ids: torch.Tensor,
    labels: torch.Tensor | None = None,
    *,
    eos_token_id: int | None = None,
    ignore_index: int = -100,
) -> torch.Tensor:
    """Assign monotonic per-sequence document IDs preventing cross-document or pad leakage.

    Works consistently for:
    - Packed EOS-delimited windows with ``mask_doc_boundaries=True`` (``labels[p+1] == -100``).
    - Packed EOS-delimited windows with ``eos_token_id`` directly on ``input_ids``.
    - Trailing/masked padding where consecutive positions have ``labels == ignore_index``
      (each consecutive pad gets its own unique doc_id so zero pairs ever cross into pads).
    """
    bsz, seq_len = input_ids.shape
    device = input_ids.device
    is_new_doc = torch.zeros((bsz, seq_len), dtype=torch.bool, device=device)

    if seq_len > 1:
        if eos_token_id is not None:
            is_new_doc[:, 1:] |= input_ids[:, :-1] == int(eos_token_id)
        if labels is not None:
            is_new_doc[:, 1:] |= labels[:, 1:] == int(ignore_index)

    return is_new_doc.to(torch.int32).cumsum(dim=1)


def build_causal_jepa_targets(
    h_target: torch.Tensor,
    doc_ids: torch.Tensor,
    *,
    horizon: int = 4,
    eps: float = 1e-5,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build stop-grad multi-horizon targets ``LayerNorm(mean(h_{t+1..t+H}))`` strictly within doc.

    Returns:
        valid_anchors: Bool tensor ``[B, T - 1]`` where position ``t`` has >= 1 valid in-doc
            future token in ``t+1 .. min(t+H, T-1)``.
        targets_flat: Detached FP32 tensor ``[N_valid, D]`` of LayerNorm-standardized future means.
        valid_counts: Float tensor ``[B, T - 1]`` of how many future tokens contributed per anchor.
    """
    bsz, seq_len, hidden_dim = h_target.shape
    if seq_len < 2 or horizon < 1:
        empty_mask = torch.zeros((bsz, max(0, seq_len - 1)), dtype=torch.bool, device=h_target.device)
        empty_targets = h_target.new_zeros((0, hidden_dim), dtype=torch.float32)
        empty_counts = h_target.new_zeros((bsz, max(0, seq_len - 1)), dtype=torch.float32)
        return empty_mask, empty_targets, empty_counts

    eff_h = min(int(horizon), seq_len - 1)
    h_det = h_target.detach().float()
    pred_len = seq_len - 1

    target_sum = torch.zeros((bsz, pred_len, hidden_dim), dtype=torch.float32, device=h_target.device)
    target_cnt = torch.zeros((bsz, pred_len), dtype=torch.float32, device=h_target.device)

    for k in range(1, eff_h + 1):
        span = seq_len - k
        same_doc = doc_ids[:, :span] == doc_ids[:, k:]
        same_f = same_doc.to(torch.float32)
        target_sum[:, :span, :].add_(h_det[:, k:, :] * same_f.unsqueeze(-1))
        target_cnt[:, :span].add_(same_f)

    valid_anchors = target_cnt > 0.0
    if not bool(valid_anchors.any().item()):
        empty_targets = h_target.new_zeros((0, hidden_dim), dtype=torch.float32)
        return valid_anchors, empty_targets, target_cnt

    mean_future = target_sum[valid_anchors] / target_cnt[valid_anchors].unsqueeze(-1)
    targets_flat = F.layer_norm(mean_future, (hidden_dim,), eps=eps).detach()
    return valid_anchors, targets_flat, target_cnt


def compute_vicreg_jepa_loss(
    pred_flat: torch.Tensor,
    target_flat: torch.Tensor,
    *,
    var_weight: float = 0.15,
    cov_weight: float = 0.25,
    var_gamma: float = 1.0,
    eps: float = 1e-4,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute scale-invariant Cosine prediction loss + dimension-invariant VICReg regularization."""
    n_valid, dim = pred_flat.shape
    pred_fp = pred_flat.float()
    tgt_fp = target_flat.detach().float()

    if n_valid == 0:
        zero = pred_fp.sum() * 0.0
        return zero, {
            "cos_sim": 0.0,
            "pred_loss": 0.0,
            "var_loss": 0.0,
            "cov_loss": 0.0,
            "pred_std_mean": 0.0,
            "pred_std_min": 0.0,
        }

    cos_sim = F.cosine_similarity(pred_fp, tgt_fp, dim=-1, eps=1e-6)
    loss_pred = (1.0 - cos_sim).mean()

    if n_valid >= 2 and dim >= 2:
        # Variance hinge across tokens for each hidden channel (prevents constant collapse)
        pred_centered = pred_fp - pred_fp.mean(dim=0, keepdim=True)
        var_per_dim = pred_centered.pow(2).mean(dim=0)
        std_per_dim = torch.sqrt(var_per_dim + eps)
        loss_var = F.relu(float(var_gamma) - std_per_dim).mean()

        # Dimension-invariant mean squared off-diagonal covariance (O(1) across any hidden_size D)
        cov = (pred_centered.t() @ pred_centered) / float(n_valid - 1)
        off_diag_sq = cov.pow(2).sum() - cov.diagonal().pow(2).sum()
        loss_cov = off_diag_sq / float(dim * (dim - 1))
    else:
        std_per_dim = pred_fp.new_zeros((dim,))
        loss_var = pred_fp.new_zeros(())
        loss_cov = pred_fp.new_zeros(())

    total_jepa = loss_pred + float(var_weight) * loss_var + float(cov_weight) * loss_cov

    with torch.no_grad():
        stats = {
            "cos_sim": float(cos_sim.mean().item()),
            "pred_loss": float(loss_pred.item()),
            "var_loss": float(loss_var.item()),
            "cov_loss": float(loss_cov.item()),
            "pred_std_mean": float(std_per_dim.mean().item()) if n_valid >= 2 else 0.0,
            "pred_std_min": float(std_per_dim.min().item()) if n_valid >= 2 else 0.0,
        }
    return total_jepa, stats


@dataclass
class _E2BLatentJEPAState:
    horizon: int = 4
    jepa_weight: float = 0.10
    jepa_warmup_steps: int = 50
    var_weight: float = 0.15
    cov_weight: float = 0.25
    bottleneck_dim: int = 256
    hook_handles: list[Any] = field(default_factory=list)
    captured_h_norm: torch.Tensor | None = None
    # Tiny detached [D, D] covariance snapshot for lazy effective-rank computation in diagnostics
    last_h_cov_cpu: torch.Tensor | None = None
    steps_seen: int = 0
    last_cos_sim: float = 0.0
    last_pred_loss: float = 0.0
    last_var_loss: float = 0.0
    last_cov_loss: float = 0.0
    last_total_weighted: float = 0.0
    last_pred_std_mean: float = 0.0
    last_pred_std_min: float = 0.0
    last_valid_anchor_frac: float = 0.0
    ema_cos_sim: float = 0.0
    ema_pred_loss: float = 0.0


def patch_model_e2b_latent_jepa(
    model: nn.Module,
    cfg: Any = None,
    *,
    horizon: int = 4,
    jepa_weight: float = 0.10,
    jepa_warmup_steps: int = 50,
    var_weight: float = 0.15,
    cov_weight: float = 0.25,
    bottleneck_dim: int | None = None,
) -> dict[str, Any]:
    """Attach training-only pointwise predictor MLP & final-norm hook for ``e2b_latent_jepa``."""
    del cfg  # Uses model dimensions directly; never modifies config
    if not hasattr(model, "norm"):
        raise ValueError("e2b_latent_jepa requires model.norm.")

    hidden_size = int(getattr(getattr(model, "cfg", None), "hidden_size", model.norm.weight.numel()))
    eps = float(getattr(model.norm, "eps", 1e-6))
    resolved_bottleneck = (
        min(256, max(32, hidden_size // 2)) if bottleneck_dim is None else int(bottleneck_dim)
    )

    old_state = getattr(model, "_e2b_state", None)
    if old_state is not None:
        for h in getattr(old_state, "hook_handles", ()):
            h.remove()

    predictor = CausalJEPAPredictor(
        hidden_size=hidden_size,
        bottleneck_dim=resolved_bottleneck,
        eps=eps,
    )
    # Match current model device/dtype (handles both pre-cast CPU and already-cast BF16 models)
    ref_param = next(model.parameters(), None)
    if ref_param is not None:
        predictor.to(device=ref_param.device, dtype=ref_param.dtype)

    model._train_only_jepa_predictor = predictor  # type: ignore[attr-defined]

    state = _E2BLatentJEPAState(
        horizon=int(horizon),
        jepa_weight=float(jepa_weight),
        jepa_warmup_steps=int(jepa_warmup_steps),
        var_weight=float(var_weight),
        cov_weight=float(cov_weight),
        bottleneck_dim=resolved_bottleneck,
    )

    def _hook_norm(_mod: nn.Module, _inp: tuple[Any, ...], out: Any) -> None:
        if model.training and torch.is_grad_enabled():
            tensor_out = out[0] if isinstance(out, tuple) else out
            if isinstance(tensor_out, torch.Tensor):
                state.captured_h_norm = tensor_out

    handle = model.norm.register_forward_hook(_hook_norm)
    state.hook_handles.append(handle)
    model._e2b_state = state  # type: ignore[attr-defined]

    train_only_params = sum(int(p.numel()) for p in predictor.parameters())
    return {
        "horizon": int(horizon),
        "hidden_size": hidden_size,
        "bottleneck_dim": resolved_bottleneck,
        "jepa_weight": float(jepa_weight),
        "jepa_warmup_steps": int(jepa_warmup_steps),
        "var_weight": float(var_weight),
        "cov_weight": float(cov_weight),
        "training_only_params": train_only_params,
        "extra_inference_bytes": 0,
    }


def compute_loss_e2b_latent_jepa(
    model: nn.Module,
    batch: dict[str, Any],
    base_out: dict[str, torch.Tensor],
    step: int,
) -> torch.Tensor:
    """Primary CE loss + Causal Multi-Horizon Latent JEPA + VICReg loss (0 extra inference bytes)."""
    base_loss = _base_training_loss(base_out)
    state: _E2BLatentJEPAState | None = getattr(model, "_e2b_state", None)
    predictor: CausalJEPAPredictor | None = getattr(model, "_train_only_jepa_predictor", None)
    if state is None or predictor is None:
        raise RuntimeError(
            "e2b_latent_jepa state/predictor missing: call patch_model before compute_loss."
        )

    h_norm = state.captured_h_norm
    state.captured_h_norm = None

    if not model.training or not torch.is_grad_enabled():
        return base_loss
    if h_norm is None:
        raise RuntimeError(
            "e2b_latent_jepa hook on model.norm did not capture hidden states during forward."
        )

    input_ids, labels, ignore_index = _resolve_target_labels(batch, h_norm.device)
    target_len = int(input_ids.shape[1])
    if target_len < 2:
        return base_loss

    h_target = h_norm[:, -target_len:, :]
    eos_id = _resolve_eos_token_id(model, batch)
    doc_ids = compute_document_ids(
        input_ids,
        labels,
        eos_token_id=eos_id,
        ignore_index=ignore_index,
    )

    valid_anchors, targets_flat, _ = build_causal_jepa_targets(
        h_target,
        doc_ids,
        horizon=state.horizon,
        eps=1e-5,
    )
    if targets_flat.shape[0] == 0:
        return base_loss

    # Pointwise predictor P(h_t) runs ONLY on valid anchor positions (strictly causal: <= t)
    anchor_h = h_target[:, :-1, :][valid_anchors]
    pred_flat = predictor(anchor_h)

    raw_jepa_loss, stats = compute_vicreg_jepa_loss(
        pred_flat,
        targets_flat,
        var_weight=state.var_weight,
        cov_weight=state.cov_weight,
        var_gamma=1.0,
        eps=1e-4,
    )

    if state.jepa_warmup_steps > 0:
        eff_step = max(1, int(step))
        jepa_ramp = min(1.0, float(eff_step) / float(state.jepa_warmup_steps))
    else:
        jepa_ramp = 1.0
    eff_weight = state.jepa_weight * jepa_ramp
    weighted_jepa = raw_jepa_loss * float(eff_weight)

    with torch.no_grad():
        state.steps_seen += 1
        state.last_cos_sim = stats["cos_sim"]
        state.last_pred_loss = stats["pred_loss"]
        state.last_var_loss = stats["var_loss"]
        state.last_cov_loss = stats["cov_loss"]
        state.last_total_weighted = float(weighted_jepa.detach().item())
        state.last_pred_std_mean = stats["pred_std_mean"]
        state.last_pred_std_min = stats["pred_std_min"]
        state.last_valid_anchor_frac = float(valid_anchors.float().mean().item())

        beta = 0.9 if state.steps_seen > 1 else 0.0
        state.ema_cos_sim = beta * state.ema_cos_sim + (1.0 - beta) * stats["cos_sim"]
        state.ema_pred_loss = beta * state.ema_pred_loss + (1.0 - beta) * stats["pred_loss"]

        # Lightweight [D, D] detached covariance snapshot (only updated on step 1 or every 25 steps
        # to keep training overhead negligible while always giving a fresh end-of-run effective rank)
        if state.steps_seen == 1 or (int(step) % 25 == 0):
            h_flat = anchor_h.detach().float()
            if h_flat.shape[0] >= 2:
                h_c = h_flat - h_flat.mean(dim=0, keepdim=True)
                cov_h = (h_c.t() @ h_c) / float(h_flat.shape[0] - 1)
                state.last_h_cov_cpu = cov_h.detach().cpu()

    return base_loss + weighted_jepa.to(base_loss.dtype)


def collect_diagnostics_e2b_latent_jepa(model: nn.Module) -> dict[str, float]:
    state: _E2BLatentJEPAState | None = getattr(model, "_e2b_state", None)
    predictor: CausalJEPAPredictor | None = getattr(model, "_train_only_jepa_predictor", None)
    if state is None:
        return {}
    eff_rank = (
        compute_shannon_effective_rank_from_cov(state.last_h_cov_cpu)
        if state.last_h_cov_cpu is not None
        else 0.0
    )
    train_params = (
        sum(int(p.numel()) for p in predictor.parameters()) if predictor is not None else 0
    )
    return {
        "jepa_horizon": float(state.horizon),
        "jepa_steps_seen": float(state.steps_seen),
        "jepa_cos_sim_last": round(state.last_cos_sim, 5),
        "jepa_cos_sim_ema": round(state.ema_cos_sim, 5),
        "jepa_pred_loss_last": round(state.last_pred_loss, 5),
        "jepa_pred_loss_ema": round(state.ema_pred_loss, 5),
        "jepa_var_loss_last": round(state.last_var_loss, 5),
        "jepa_cov_loss_last": round(state.last_cov_loss, 5),
        "jepa_weighted_loss_last": round(state.last_total_weighted, 5),
        "jepa_pred_std_mean": round(state.last_pred_std_mean, 5),
        "jepa_pred_std_min": round(state.last_pred_std_min, 5),
        "jepa_valid_anchor_frac": round(state.last_valid_anchor_frac, 5),
        "jepa_hidden_eff_rank": round(eff_rank, 3),
        "jepa_predictor_train_params": float(train_params),
        "jepa_extra_inference_bytes": 0.0,
    }


# ---------------------------------------------------------------------------
# ExperimentSpec Registry
# ---------------------------------------------------------------------------


def get_experiments() -> dict[str, ExperimentSpec]:
    """Return the two strictly isolated Spur E2 Token-Value Multiplier experiments."""
    e2a = ExperimentSpec(
        name="e2a_self_distill_deep",
        track="spur_e",
        description=(
            "Deep Supervision + Exact Chunked Full-Vocab Soft Self-Distillation (T=2.0) at layer "
            "L//2 reusing detached norm/embed_out_proj/lm_head (0 extra params & 0 inference bytes)."
        ),
        patch_model=patch_model_e2a_self_distill_deep,
        build_optimizer=None,
        compute_loss=compute_loss_e2a_self_distill_deep,
        collect_diagnostics=collect_diagnostics_e2a_self_distill_deep,
        needs_logits=False,
    )
    e2b = ExperimentSpec(
        name="e2b_latent_jepa",
        track="spur_e",
        description=(
            "Causal Multi-Horizon LLM-JEPA (H=4) + VICReg anti-collapse in 512-d hidden space via "
            "pointwise training-only predictor MLP (discarded at inference -> 0 extra inference bytes)."
        ),
        patch_model=patch_model_e2b_latent_jepa,
        build_optimizer=None,
        compute_loss=compute_loss_e2b_latent_jepa,
        collect_diagnostics=collect_diagnostics_e2b_latent_jepa,
        needs_logits=False,
    )
    return {
        e2a.name: e2a,
        e2b.name: e2b,
    }


EXPERIMENTS: dict[str, ExperimentSpec] = get_experiments()


__all__ = [
    "CausalJEPAPredictor",
    "ChunkedSelfDistillCEKLFn",
    "EXPERIMENTS",
    "ExperimentSpec",
    "build_causal_jepa_targets",
    "chunked_self_distill_ce_kl",
    "collect_diagnostics_e2a_self_distill_deep",
    "collect_diagnostics_e2b_latent_jepa",
    "compute_document_ids",
    "compute_loss_e2a_self_distill_deep",
    "compute_loss_e2b_latent_jepa",
    "compute_shannon_effective_rank_from_cov",
    "compute_vicreg_jepa_loss",
    "get_experiments",
    "patch_model_e2a_self_distill_deep",
    "patch_model_e2b_latent_jepa",
    "strip_training_only_modules",
]
