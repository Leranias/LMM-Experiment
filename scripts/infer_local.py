"""Local diagnostic & inference script for 1B/sub-1-bit MLA+Engram checkpoints on 12 GB GPUs (RTX 3060).

Features:
- Loads checkpoint directly in BF16 (~1.84 GiB VRAM for 1B model, zero torch.compile overhead).
- Built-in Sanity Check: compares Top-5 next-token probabilities on a normal uncached forward pass
  at raw pos 0..P vs. trained MLA context regime (neutral document + <|endoftext|> primer at pos 256+)
  AND verifies 1:1 KV-cache parity (use_cache=False vs. use_cache=True).
- Clean text generation with temperature, top-k, top-p, repetition_penalty, and optional interactive REPL.

Example:
  python scripts/infer_local.py ^
    --checkpoint checkpoints/checkpoint.pt ^
    --config configs/p3b_1b_l4_tier2.yaml ^
    --sanity-check --prompt "The history of science shows that"
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import TrainExperimentConfig, load_train_config, parse_train_config
from src.data.sft_streaming import format_chatml_prompt, resolve_chatml_stop_token_ids
from src.model import HybridBitMambaEngramModel
from src.model.dummy_model import build_mla_context_primer_ids
from src.model.packed import (
    PACKED_FORMAT_VERSION,
    EngramDevice,
    enable_packed_decode_graphs,
    load_packed_checkpoint,
)
from src.training.checkpoint import _strip_compiled_prefix

DEFAULT_CHECKPOINT = "checkpoints/checkpoint.pt"
DEFAULT_CONFIG = "configs/p3b_1b_l4_tier2.yaml"


def _load_tokenizer(tokenizer_name: str, expected_vocab: int) -> Any:
    from transformers import AutoTokenizer

    try:
        tok = AutoTokenizer.from_pretrained(tokenizer_name, use_fast=True, local_files_only=True)
    except Exception:
        tok = AutoTokenizer.from_pretrained(tokenizer_name, use_fast=True)
    tok.model_max_length = 10**9
    if tok.eos_token_id is None:
        raise ValueError(f"Tokenizer '{tokenizer_name}' does not define eos_token_id.")
    if len(tok) > expected_vocab:
        raise ValueError(
            f"Tokenizer vocab ({len(tok)}) exceeds model.vocab_size ({expected_vocab})."
        )
    return tok


def _build_primer_ids(tok: Any, primer_len: int) -> list[int]:
    """Return exactly `primer_len` neutral English tokens ending with EOS (new-document boundary)."""
    return build_mla_context_primer_ids(tok, primer_len)


def _format_top_k(tok: Any, logits_1d: torch.Tensor, k: int = 5) -> list[tuple[str, int, float]]:
    probs = F.softmax(logits_1d.float(), dim=-1)
    vals, idxs = torch.topk(probs, k)
    return [
        (repr(tok.decode([int(i)])), int(i), float(v))
        for v, i in zip(vals.tolist(), idxs.tolist())
    ]


def _print_top5(label: str, tok: Any, logits_1d: torch.Tensor) -> None:
    print(f"\n[{label}]")
    for rank, (txt, tid, prob) in enumerate(_format_top_k(tok, logits_1d, k=5), start=1):
        print(f"  #{rank}: {txt:<16s} (id={tid:6d}) | p={prob * 100:6.2f}%")


def _load_any_config(config_path: str | Path) -> TrainExperimentConfig:
    """Load either a standard pretraining YAML or an SFT YAML (configs/sft_1b.yaml) cleanly."""
    import yaml

    raw = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    if isinstance(raw, dict) and "data" not in raw and "sft" in raw:
        sft = raw["sft"]
        src0 = (sft.get("sources") or [{}])[0]
        raw = dict(raw)
        raw["data"] = {
            "dataset_name": src0.get("dataset_name", "HuggingFaceTB/smoltalk2"),
            "dataset_config": src0.get("dataset_config"),
            "split": src0.get("split", "train"),
            "text_column": "messages",
            "tokenizer_name": sft["tokenizer_name"],
            "streaming": True,
            "shuffle_buffer_size": int(sft.get("shuffle_buffer_size", 1000)),
            "context_len": 1,
            "target_len": max(2, int(sft.get("seq_len", 1024)) - 1),
        }
        return parse_train_config(raw)
    return load_train_config(config_path)


def load_model_for_inference(
    checkpoint_path: str | Path,
    config_path: str | Path | None,
    device: torch.device,
    weight_dtype: torch.dtype = torch.bfloat16,
    engram_device_override: EngramDevice | None = None,
) -> tuple[HybridBitMambaEngramModel, TrainExperimentConfig, dict[str, Any]]:
    ckpt_file = Path(checkpoint_path)
    if ckpt_file.is_dir():
        ckpt_file = ckpt_file / "checkpoint.pt"
    if not ckpt_file.is_file():
        raise FileNotFoundError(f"Checkpoint file not found: {ckpt_file}")

    t0 = time.perf_counter()
    file_size_mb = ckpt_file.stat().st_size / (1024.0**2)

    # Fast path 1: packed .safetensors checkpoint
    if ckpt_file.suffix.lower() == ".safetensors":
        model, cfg, meta = load_packed_checkpoint(
            ckpt_file,
            device=device,
            config_path=config_path,
            engram_device_override=engram_device_override,
        )
        meta["load_sec"] = time.perf_counter() - t0
        meta["file_size_mb"] = round(file_size_mb, 2)
        return model, cfg, meta

    payload = torch.load(ckpt_file, map_location="cpu", weights_only=False)

    # Fast path 2: packed .pt checkpoint (lmm_packed_v1)
    if payload.get("format") == PACKED_FORMAT_VERSION:
        del payload
        model, cfg, meta = load_packed_checkpoint(
            ckpt_file,
            device=device,
            config_path=config_path,
            engram_device_override=engram_device_override,
        )
        meta["load_sec"] = time.perf_counter() - t0
        meta["file_size_mb"] = round(file_size_mb, 2)
        return model, cfg, meta

    # Standard unpacked training checkpoint (.pt)
    if config_path is None:
        raise ValueError("--config is required when loading an unpacked training checkpoint.")
    cfg = _load_any_config(config_path)
    model = HybridBitMambaEngramModel(cfg.model)
    for param in model.parameters():
        param.data = param.data.to(dtype=weight_dtype)

    state_dict = _strip_compiled_prefix(payload["model_state_dict"])
    model.load_state_dict(state_dict, strict=True)
    del state_dict
    model = model.to(device).eval()

    mtp_head_obj: Any = None
    aux_sd = payload.get("aux_modules_state_dict")
    if isinstance(aux_sd, dict) and isinstance(aux_sd.get("mtp_t2_head"), dict):
        from src.training.aux_losses import LightweightMTPHead

        mtp_head_obj = LightweightMTPHead(
            hidden_size=cfg.model.hidden_size, rms_norm_eps=cfg.model.rms_norm_eps
        )
        mtp_head_obj.load_state_dict(_strip_compiled_prefix(aux_sd["mtp_t2_head"]), strict=True)
        mtp_head_obj = mtp_head_obj.to(device=device, dtype=weight_dtype).eval()

    meta = {
        "packed": False,
        "step": payload.get("step"),
        "extra_state": payload.get("extra_state", {}),
        "mtp_t2_head": mtp_head_obj,
        "load_sec": time.perf_counter() - t0,
        "file_size_mb": round(file_size_mb, 2),
    }
    return model, cfg, meta


@torch.no_grad()
def run_sanity_check(
    model: HybridBitMambaEngramModel,
    cfg: TrainExperimentConfig,
    tok: Any,
    prompt: str,
    device: torch.device,
    autocast_dtype: torch.dtype | None,
    primer_len: int,
) -> None:
    print("\n================ SANITY CHECK (Normal Forward + KV-Cache Parity) ================")
    prompt_ids = tok.encode(prompt, add_special_tokens=False)
    x_raw = torch.tensor([prompt_ids], dtype=torch.long, device=device)

    amp_ctx = (
        torch.amp.autocast(device_type=device.type, dtype=autocast_dtype)
        if autocast_dtype is not None
        else nullcontext()
    )
    with amp_ctx:
        # 1. Raw short prompt at pos 0..P-1 (uncached)
        logits_raw = model(input_ids=x_raw)["logits"][0, -1]
        _print_top5(
            f"1. Uncached Forward | raw prompt (len={len(prompt_ids)}, pos 0..{len(prompt_ids)-1})",
            tok,
            logits_raw,
        )

        # 2. Same prompt with neutral EOS-terminated primer (pos primer_len..primer_len+P-1)
        primer_ids = _build_primer_ids(tok, primer_len)
        ctx_tensor = torch.tensor([primer_ids], dtype=torch.long, device=device)
        logits_primed = model(input_ids=x_raw, context_ids=ctx_tensor)["logits"][0, -1]
        _print_top5(
            f"2. Uncached Forward | WITH {primer_len}-tok neutral+EOS primer "
            f"(trained pos {primer_len}..{primer_len + len(prompt_ids) - 1})",
            tok,
            logits_primed,
        )

        # 3. Cached vs. Uncached logit & greedy parity in the primed regime
        full_in = torch.cat([ctx_tensor, x_raw], dim=1)
        logits_u1 = model(input_ids=full_in, return_logits=True)["logits"]
        t1 = logits_u1[:, -1, :].argmax(dim=-1, keepdim=True)
        full_in2 = torch.cat([full_in, t1], dim=1)
        logits_u2 = model(input_ids=full_in2, return_logits=True)["logits"]

        logits_c1, kv_c, eng_c = model.forward_with_kv_cache(full_in, full_input_ids=full_in)
        logits_c2, _, _ = model.forward_with_kv_cache(
            t1, full_input_ids=full_in2, kv_caches=kv_c, engram_caches=eng_c
        )
        step1_max_diff = (logits_u1[:, -1, :].float() - logits_c1[:, -1, :].float()).abs().max().item()
        step2_diff = (logits_u2[:, -1, :].float() - logits_c2[:, -1, :].float()).abs()
        step2_max_diff = step2_diff.max().item()
        step2_mean_diff = step2_diff.mean().item()

        t0 = time.perf_counter()
        g_uncached = model.generate(
            full_in,
            max_new_tokens=24,
            temperature=0.0,
            use_cache=False,
            autocast_dtype=autocast_dtype,
        )[0][primer_len:].tolist()
        dt_unc = time.perf_counter() - t0

        t1_clk = time.perf_counter()
        g_cached = model.generate(
            full_in,
            max_new_tokens=24,
            temperature=0.0,
            use_cache=True,
            autocast_dtype=autocast_dtype,
        )[0][primer_len:].tolist()
        dt_c = time.perf_counter() - t1_clk

    exact_match = g_uncached == g_cached
    print("\n[3. KV-Cache Parity Check (Logit Diff + 24 Greedy Tokens, Primed)]")
    print(
        f"  Logit Diff:         step1_max={step1_max_diff:.6f} | "
        f"step2_max={step2_max_diff:.6f} | step2_mean={step2_mean_diff:.6f}"
    )
    print(f"  Exact Token Match:  {exact_match} (uncached={dt_unc:.2f}s vs cached={dt_c:.2f}s, {dt_unc/max(dt_c,1e-6):.2f}x faster)")
    print(f"  Uncached Greedy:    {tok.decode(g_uncached, skip_special_tokens=True)}")
    print(f"  Cached   Greedy:    {tok.decode(g_cached, skip_special_tokens=True)}")


@torch.no_grad()
def generate_text(
    model: HybridBitMambaEngramModel,
    tok: Any,
    prompt: str,
    device: torch.device,
    *,
    max_new_tokens: int,
    temperature: float,
    top_k: int,
    top_p: float,
    repetition_penalty: float,
    use_cache: bool,
    autocast_dtype: torch.dtype | None,
    primer_len: int,
    seed: int | None,
) -> tuple[str, float, int]:
    prompt_ids = tok.encode(prompt, add_special_tokens=False)
    primer_ids = _build_primer_ids(tok, primer_len) if primer_len > 0 else []
    full_ids = primer_ids + prompt_ids
    inp = torch.tensor([full_ids], dtype=torch.long, device=device)

    t0 = time.perf_counter()
    out_ids = model.generate(
        prompt_ids=inp,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        repetition_penalty=repetition_penalty,
        repetition_penalty_start_idx=len(primer_ids),
        eos_token_id=tok.eos_token_id,
        autocast_dtype=autocast_dtype,
        seed=seed,
        use_cache=use_cache,
    )[0].tolist()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    dt = max(time.perf_counter() - t0, 1e-6)

    gen_only = out_ids[len(primer_ids) :]
    new_tok_count = max(0, len(out_ids) - len(full_ids))
    return tok.decode(gen_only, skip_special_tokens=True), new_tok_count / dt, new_tok_count


@torch.no_grad()
def generate_chat_reply(
    model: HybridBitMambaEngramModel,
    cfg: TrainExperimentConfig,
    tok: Any,
    messages: list[dict[str, str]],
    device: torch.device,
    *,
    max_new_tokens: int,
    temperature: float,
    top_k: int,
    top_p: float,
    repetition_penalty: float,
    use_cache: bool,
    autocast_dtype: torch.dtype | None,
    primer_len: int = 0,
    seed: int | None = None,
) -> tuple[str, float, int]:
    """Format `messages` with ChatML, stop cleanly at <|im_end|>, and return (reply, tok/s, n_tok)."""
    stop_ids = resolve_chatml_stop_token_ids(tok)
    primer_ids = _build_primer_ids(tok, primer_len) if primer_len > 0 else []

    # Trim oldest non-system (user, assistant) turn pairs if prompt approaches max_seq_len
    trimmed = list(messages)
    budget = max(32, cfg.model.max_seq_len - max_new_tokens - len(primer_ids))
    while True:
        prompt_text = format_chatml_prompt(trimmed, add_generation_prompt=True)
        prompt_ids = tok.encode(prompt_text, add_special_tokens=False)
        if len(prompt_ids) <= budget or len(trimmed) <= 2:
            if len(prompt_ids) > budget:
                prompt_ids = prompt_ids[-budget:]
            break
        # Drop oldest non-system message pair (keep system prompt at index 0 if present)
        drop_idx = 1 if (trimmed and trimmed[0].get("role") == "system") else 0
        if drop_idx + 1 < len(trimmed) - 1:
            trimmed.pop(drop_idx)
            trimmed.pop(drop_idx)
        else:
            trimmed.pop(drop_idx)

    full_ids = primer_ids + prompt_ids
    inp = torch.tensor([full_ids], dtype=torch.long, device=device)

    t0 = time.perf_counter()
    out_ids = model.generate(
        prompt_ids=inp,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        repetition_penalty=repetition_penalty,
        repetition_penalty_start_idx=len(primer_ids),
        stop_token_ids=stop_ids,
        autocast_dtype=autocast_dtype,
        seed=seed,
        use_cache=use_cache,
    )[0].tolist()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    dt = max(time.perf_counter() - t0, 1e-6)

    reply_ids = out_ids[len(full_ids) :]
    n_tok = len(reply_ids)
    if reply_ids and reply_ids[-1] in stop_ids:
        reply_ids = reply_ids[:-1]
    reply = tok.decode(reply_ids, skip_special_tokens=True).strip()
    return reply, n_tok / dt, n_tok


def run_chat_loop(
    *,
    model: HybridBitMambaEngramModel,
    cfg: TrainExperimentConfig,
    tok: Any,
    device: torch.device,
    autocast_dtype: torch.dtype | None,
    system_prompt: str,
    max_new_tokens: int,
    temperature: float,
    top_k: int,
    top_p: float,
    repetition_penalty: float,
    use_cache: bool,
    primer_len: int,
) -> None:
    """Interactive ChatML multi-turn REPL (stops cleanly at <|im_end|>)."""
    messages: list[dict[str, str]] = [{"role": "system", "content": system_prompt}]
    print(
        f"\n================ CHATML MODE (primer_len={primer_len} | cache={use_cache} | "
        f"temp={temperature} | top_p={top_p} | rep_pen={repetition_penalty}) ================"
    )
    print("Commands: '/reset' to clear history, '/system <text>' to change system prompt, 'quit' to exit.")

    while True:
        try:
            user_text = input("\nYou> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not user_text:
            continue
        if user_text.lower() in ("quit", "exit"):
            break
        if user_text == "/reset":
            messages = [{"role": "system", "content": system_prompt}]
            print("[Chat] History cleared.")
            continue
        if user_text.startswith("/system "):
            system_prompt = user_text[len("/system ") :].strip()
            messages[0] = {"role": "system", "content": system_prompt}
            print(f"[Chat] System prompt updated: {system_prompt}")
            continue

        messages.append({"role": "user", "content": user_text})
        reply, tps, n_tok = generate_chat_reply(
            model=model,
            cfg=cfg,
            tok=tok,
            messages=messages,
            device=device,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
            use_cache=use_cache,
            autocast_dtype=autocast_dtype,
            primer_len=primer_len,
            seed=None,
        )
        messages.append({"role": "assistant", "content": reply})
        print(f"\nAssistant ({n_tok} tok @ {tps:.1f} tok/s)> {reply}")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Local RTX 3060 (12 GB) diagnostics & inference for MLA+LowRankBitLinear+Engram checkpoints."
    )
    parser.add_argument("--checkpoint", type=str, default=DEFAULT_CHECKPOINT, help="Path to checkpoint .pt or directory.")
    parser.add_argument("--config", type=str, default=DEFAULT_CONFIG, help="Matching YAML model config.")
    parser.add_argument("--prompt", type=str, default="The history of science shows that", help="Prompt text.")
    parser.add_argument("--max-new-tokens", type=int, default=100, help="Number of new tokens to generate.")
    parser.add_argument("--temperature", type=float, default=0.75, help="Sampling temperature (0 = greedy).")
    parser.add_argument("--top-k", type=int, default=40, help="Top-k sampling cutoff (0 = disabled).")
    parser.add_argument("--top-p", type=float, default=0.90, help="Nucleus top-p sampling cutoff.")
    parser.add_argument("--repetition-penalty", type=float, default=1.15, help="Repetition penalty (>= 1.0).")
    parser.add_argument("--seed", type=int, default=42, help="Sampling RNG seed.")
    parser.add_argument("--no-cache", action="store_true", help="Disable MLA KV-cache during free generation.")
    parser.add_argument(
        "--primer-len",
        type=int,
        default=None,
        help="Neutral EOS-terminated context primer length (default: auto = cfg.data.context_len for short MLA prompts; 0 disables).",
    )
    parser.add_argument("--no-sanity-check", action="store_true", help="Skip initial Top-5 & KV-cache sanity check.")
    parser.add_argument("--interactive", action="store_true", help="Start interactive raw-prompt loop after initial run.")
    parser.add_argument(
        "--chat",
        action="store_true",
        help="Start interactive ChatML multi-turn chat mode (stops cleanly at <|im_end|>, primer_len=0 for SFT).",
    )
    parser.add_argument(
        "--system-prompt",
        type=str,
        default="You are a helpful, concise assistant.",
        help="System prompt used in --chat mode.",
    )
    parser.add_argument("--device", type=str, default="cuda", help="Inference device ('cuda' or 'cpu').")
    parser.add_argument(
        "--engram-device",
        type=str,
        choices=("auto", "cuda", "cpu"),
        default="auto",
        help="Override Engram table device for packed checkpoints (cpu = zero-VRAM offload).",
    )
    parser.add_argument(
        "--no-cuda-graph",
        action="store_true",
        help="Disable single-token CUDA Graph capture for packed CUDA inference.",
    )
    parser.add_argument(
        "--speculative-mtp",
        action="store_true",
        help="Use trained LightweightMTPHead for bit-exact greedy M=2 self-speculative decoding (requires MTP-2 head in checkpoint).",
    )
    args = parser.parse_args()

    device = torch.device(args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu")
    autocast_dtype = torch.bfloat16 if device.type == "cuda" else None
    weight_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    engram_override: EngramDevice | None = (
        None if args.engram_device == "auto" else args.engram_device
    )

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        gpu_name = torch.cuda.get_device_name(device)
    else:
        gpu_name = "cpu"

    print(f"[Load] Config: {args.config} | Checkpoint: {args.checkpoint}")
    model, cfg, meta = load_model_for_inference(
        args.checkpoint,
        args.config,
        device,
        weight_dtype=weight_dtype,
        engram_device_override=engram_override,
    )
    if meta.get("packed") and device.type == "cuda" and not args.no_cuda_graph:
        n_graphs = enable_packed_decode_graphs(model, device=device, dtype=torch.bfloat16)
        meta["cuda_graphs"] = n_graphs
    tok = _load_tokenizer(cfg.data.tokenizer_name, expected_vocab=cfg.model.vocab_size)
    counts = model.parameter_breakdown()
    q_stats = model.quantization_stats()
    alloc_mb = torch.cuda.memory_allocated(device) / (1024.0**2) if device.type == "cuda" else 0.0

    pack_str = ""
    if meta.get("packed"):
        pm = meta["pack_meta"]
        pack_str = (
            f" | PACKED 2-bit (engram={pm['engram_dtype']}@{pm['engram_device']}, "
            f"file={meta['file_size_mb']:.1f} MiB)"
        )
    else:
        pack_str = f" | UNPACKED (file={meta['file_size_mb']:.1f} MiB)"

    print(
        f"[Ready] Device={gpu_name} | Loaded step={meta['step']} in {meta['load_sec']:.1f}s | "
        f"Virt={q_stats['virtual_total_params']/1e6:.2f}M, "
        f"EffBits={q_stats['effective_bits_per_param']:.4f} | VRAM={alloc_mb:.0f} MiB{pack_str}"
    )
    if meta["extra_state"]:
        ex = meta["extra_state"]
        print(
            f"[Ckpt]  loss={ex.get('loss')} | tokens_seen={ex.get('total_tokens_seen', 0):,} | "
            f"docs_consumed={ex.get('docs_consumed', 0):,}"
        )

    is_sft_ckpt = bool((meta.get("extra_state") or {}).get("sft", False))
    if is_sft_ckpt:
        print("[SFT]   Detected SFT checkpoint -> automatically using primer_len=0 (positions 0..255 healed).")

    default_primer = 0 if (is_sft_ckpt or cfg.model.backend != "mla") else cfg.data.context_len
    primer_len = default_primer if args.primer_len is None else max(0, int(args.primer_len))

    if args.chat:
        run_chat_loop(
            model=model,
            cfg=cfg,
            tok=tok,
            device=device,
            autocast_dtype=autocast_dtype,
            system_prompt=args.system_prompt,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
            repetition_penalty=args.repetition_penalty,
            use_cache=(not args.no_cache),
            primer_len=(0 if (is_sft_ckpt and args.primer_len is None) else primer_len),
        )
        return 0

    if not args.no_sanity_check:
        run_sanity_check(
            model,
            cfg,
            tok,
            args.prompt,
            device,
            autocast_dtype=autocast_dtype,
            primer_len=max(primer_len, 256 if cfg.model.backend == "mla" else 0),
        )

    print("\n================ FREE GENERATION ================")
    use_cache = not args.no_cache
    prompt_len = len(tok.encode(args.prompt, add_special_tokens=False))
    eff_primer = primer_len if (args.primer_len is not None or prompt_len < 24) else 0
    print(
        f"[Settings] cache={use_cache} | primer_len={eff_primer} | temp={args.temperature} | "
        f"top_k={args.top_k} | top_p={args.top_p} | rep_pen={args.repetition_penalty}"
    )

    if args.speculative_mtp:
        mtp_head_obj = meta.get("mtp_t2_head")
        if mtp_head_obj is None:
            raise RuntimeError(
                "--speculative-mtp requires a checkpoint containing mtp_t2_head "
                "(export with --include-mtp or load an unpacked training checkpoint with mtp_t2_weight > 0)."
            )
        p_ids = tok.encode(args.prompt, add_special_tokens=False)
        prim = _build_primer_ids(tok, eff_primer) if eff_primer > 0 else []
        in_t = torch.tensor([prim + p_ids], dtype=torch.long, device=device)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t_spec = time.perf_counter()
        out_ids, spec_stats = model.generate_speculative_mtp(
            prompt_ids=in_t,
            max_new_tokens=args.max_new_tokens,
            mtp_head=mtp_head_obj,
            eos_token_id=tok.eos_token_id,
            autocast_dtype=autocast_dtype,
        )
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        dt_spec = max(1e-6, time.perf_counter() - t_spec)
        n_tok = int(out_ids.shape[1] - in_t.shape[1])
        tps = n_tok / dt_spec
        text = tok.decode(out_ids[0, len(prim) :].tolist(), skip_special_tokens=False)
        peak_mb = torch.cuda.max_memory_allocated(device) / (1024.0**2) if device.type == "cuda" else 0.0
        print(
            f"\n--- Speculative MTP-2 Greedy Output ({n_tok} new tok @ {tps:.1f} tok/s | "
            f"alpha={spec_stats['acceptance_rate']*100:.1f}% ({spec_stats['tokens_per_step']:.2f} tok/step) | "
            f"Peak VRAM {peak_mb:.0f} MiB) ---"
        )
        print(text)
    else:
        text, tps, n_tok = generate_text(
            model,
            tok,
            args.prompt,
            device,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
            repetition_penalty=args.repetition_penalty,
            use_cache=use_cache,
            autocast_dtype=autocast_dtype,
            primer_len=eff_primer,
            seed=args.seed,
        )
        peak_mb = torch.cuda.max_memory_allocated(device) / (1024.0**2) if device.type == "cuda" else 0.0
        print(f"\n--- Output ({n_tok} new tokens @ {tps:.1f} tok/s | Peak VRAM {peak_mb:.0f} MiB) ---")
        print(text)

    if args.interactive:
        print("\n[Interactive Mode] Type a prompt (or 'quit' to exit):")
        while True:
            try:
                user_prompt = input("\nPrompt> ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not user_prompt or user_prompt.lower() in ("quit", "exit"):
                break
            p_len = len(tok.encode(user_prompt, add_special_tokens=False))
            e_primer = primer_len if (args.primer_len is not None or p_len < 24) else 0
            out_txt, tps_i, n_i = generate_text(
                model,
                tok,
                user_prompt,
                device,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                top_k=args.top_k,
                top_p=args.top_p,
                repetition_penalty=args.repetition_penalty,
                use_cache=use_cache,
                autocast_dtype=autocast_dtype,
                primer_len=e_primer,
                seed=None,
            )
            print(f"\n[{n_i} tok @ {tps_i:.1f} tok/s]\n{out_txt}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
