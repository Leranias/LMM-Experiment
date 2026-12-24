"""Zero-dependency local streaming Web UI for the 1B Sub-1-Bit MLA + Engram model (RTX 3060).

Features:
- Real-time token-by-token streaming over Server-Sent Events (SSE) using the 2-bit packed model
  + single-token CUDA Graph decode (~15-16 tok/s, ~1.2 GiB VRAM on RTX 3060).
- Supports BOTH Base-Model Completion mode (with automatic neutral+EOS primer for short MLA prompts)
  AND ChatML Multi-Turn mode (for SFT checkpoints, stopping cleanly at <|im_end|>).
- Live checkpoint & Engram device switcher (GPU vs. CPU zero-VRAM offload ~676 MiB) + live VRAM / tok/s HUD.
- Pure Python stdlib HTTP server (no gradio/fastapi/flask installation required).

Usage:
  python scripts/web_ui.py --checkpoint checkpoints/1b_40k_packed_bf16.safetensors --port 7860
"""

from __future__ import annotations

import argparse
from collections.abc import Iterator
from contextlib import nullcontext
import gc
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import sys
import threading
import time
from typing import Any
import webbrowser

import torch
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.infer_local import (
    DEFAULT_CHECKPOINT as RAW_DEFAULT_CHECKPOINT,
    DEFAULT_CONFIG,
    _build_primer_ids,
    _load_tokenizer,
    load_model_for_inference,
)
from src.data.sft_streaming import format_chatml_prompt, resolve_chatml_stop_token_ids
from src.model.packed import EngramDevice, enable_packed_decode_graphs

DEFAULT_WEB_CHECKPOINT = "checkpoints/1b_40k_packed_bf16.safetensors"


def _discover_checkpoints() -> list[dict[str, str]]:
    found: list[dict[str, str]] = []
    seen: set[str] = set()

    def _add(p: Path, label: str | None = None) -> None:
        if not p.is_file():
            return
        key = str(p.resolve()).lower()
        if key in seen:
            return
        seen.add(key)
        size_mb = p.stat().st_size / (1024.0**2)
        name = label or p.name
        found.append({"path": str(p), "label": f"{name} ({size_mb:,.0f} MiB)"})

    ckpt_dir = PROJECT_ROOT / "checkpoints"
    if ckpt_dir.is_dir():
        for ext in ("*.safetensors", "*.pt"):
            for p in sorted(ckpt_dir.rglob(ext)):
                rel = p.relative_to(PROJECT_ROOT)
                _add(p, str(rel))

    raw_dl = Path(RAW_DEFAULT_CHECKPOINT)
    if raw_dl.is_file():
        _add(raw_dl, f"Downloads/{raw_dl.name} (Unpacked BF16)")

    return found


class ModelEngine:
    """Thread-safe holder for the loaded model, tokenizer, and streaming token generator."""

    def __init__(self, device_str: str = "cuda", use_cuda_graph: bool = True) -> None:
        self.device = torch.device(
            device_str if (device_str == "cpu" or torch.cuda.is_available()) else "cpu"
        )
        self.autocast_dtype = torch.bfloat16 if self.device.type == "cuda" else None
        self.weight_dtype = torch.bfloat16 if self.device.type == "cuda" else torch.float32
        self.use_cuda_graph = bool(use_cuda_graph)
        self._lock = threading.Lock()

        self.model: Any = None
        self.cfg: Any = None
        self.tok: Any = None
        self.meta: dict[str, Any] = {}
        self.checkpoint_path: str = ""
        self.config_path: str | None = DEFAULT_CONFIG
        self.engram_device: EngramDevice = "cuda" if self.device.type == "cuda" else "cpu"
        self.gpu_name = (
            torch.cuda.get_device_name(self.device) if self.device.type == "cuda" else "CPU"
        )

    def load(
        self,
        checkpoint_path: str | Path,
        config_path: str | Path | None = DEFAULT_CONFIG,
        engram_device: EngramDevice | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            if self.model is not None:
                del self.model
                self.model = None
                gc.collect()
                if self.device.type == "cuda":
                    torch.cuda.empty_cache()

            if self.device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(self.device)

            eff_eng: EngramDevice | None = (
                "cpu" if self.device.type == "cpu" else engram_device
            )
            model, cfg, meta = load_model_for_inference(
                checkpoint_path,
                config_path,
                self.device,
                weight_dtype=self.weight_dtype,
                engram_device_override=eff_eng,
            )
            if meta.get("packed") and self.device.type == "cuda" and self.use_cuda_graph:
                meta["cuda_graphs"] = enable_packed_decode_graphs(
                    model, device=self.device, dtype=torch.bfloat16
                )

            if self.tok is None:
                self.tok = _load_tokenizer(cfg.data.tokenizer_name, cfg.model.vocab_size)

            self.model = model
            self.cfg = cfg
            self.meta = meta
            self.checkpoint_path = str(checkpoint_path)
            self.config_path = str(config_path) if config_path is not None else None
            if meta.get("packed"):
                self.engram_device = meta["pack_meta"].get("engram_device", "cuda")
            else:
                self.engram_device = "cuda" if self.device.type == "cuda" else "cpu"
            return self.status()

    def status(self) -> dict[str, Any]:
        vram_alloc = (
            round(torch.cuda.memory_allocated(self.device) / (1024.0**2), 1)
            if self.device.type == "cuda"
            else 0.0
        )
        vram_peak = (
            round(torch.cuda.max_memory_allocated(self.device) / (1024.0**2), 1)
            if self.device.type == "cuda"
            else 0.0
        )
        q_stats = self.model.quantization_stats() if self.model is not None else {}
        is_sft = bool((self.meta.get("extra_state") or {}).get("sft", False))
        return {
            "gpu_name": self.gpu_name,
            "checkpoint": self.checkpoint_path,
            "step": self.meta.get("step"),
            "packed": bool(self.meta.get("packed", False)),
            "pack_meta": self.meta.get("pack_meta"),
            "file_size_mb": self.meta.get("file_size_mb"),
            "load_sec": round(float(self.meta.get("load_sec", 0.0)), 2),
            "eff_bits": q_stats.get("effective_bits_per_param"),
            "engram_device": self.engram_device,
            "is_sft": is_sft,
            "vram_allocated_mb": vram_alloc,
            "vram_peak_mb": vram_peak,
            "available_checkpoints": _discover_checkpoints(),
        }

    @torch.no_grad()
    def stream_generate(
        self,
        *,
        mode: str,
        prompt: str,
        messages: list[dict[str, str]] | None,
        max_new_tokens: int,
        temperature: float,
        top_k: int,
        top_p: float,
        repetition_penalty: float,
        primer_mode: str,
    ) -> Iterator[dict[str, Any]]:
        """Yield incremental decoded text chunks + live tok/s & VRAM stats."""
        with self._lock:
            if self.model is None or self.tok is None or self.cfg is None:
                raise RuntimeError("No model is loaded.")

            model = self.model
            tok = self.tok
            cfg = self.cfg
            device = self.device
            is_sft = bool((self.meta.get("extra_state") or {}).get("sft", False))

            if mode == "chat":
                chat_msgs = list(messages or [])
                if not chat_msgs or chat_msgs[-1].get("role") != "user":
                    chat_msgs.append({"role": "user", "content": prompt})
                stop_ids = set(resolve_chatml_stop_token_ids(tok))
                default_primer = 0 if is_sft else (cfg.data.context_len if cfg.model.backend == "mla" else 0)
                primer_len = 0 if primer_mode == "off" else (default_primer if primer_mode == "auto" else cfg.data.context_len)
                primer_ids = _build_primer_ids(tok, primer_len) if primer_len > 0 else []

                budget = max(32, cfg.model.max_seq_len - max_new_tokens - len(primer_ids))
                while True:
                    text_in = format_chatml_prompt(chat_msgs, add_generation_prompt=True)
                    prompt_ids = tok.encode(text_in, add_special_tokens=False)
                    if len(prompt_ids) <= budget or len(chat_msgs) <= 2:
                        prompt_ids = prompt_ids[-budget:]
                        break
                    drop_idx = 1 if (chat_msgs and chat_msgs[0].get("role") == "system") else 0
                    chat_msgs.pop(drop_idx)
                    if drop_idx < len(chat_msgs) - 1:
                        chat_msgs.pop(drop_idx)
            else:
                stop_ids = {int(tok.eos_token_id)} if tok.eos_token_id is not None else set()
                prompt_ids = tok.encode(prompt, add_special_tokens=False)
                if primer_mode == "off":
                    primer_len = 0
                elif primer_mode == "on":
                    primer_len = cfg.data.context_len if cfg.model.backend == "mla" else 0
                else:  # auto
                    primer_len = (
                        cfg.data.context_len
                        if (cfg.model.backend == "mla" and not is_sft and len(prompt_ids) < 24)
                        else 0
                    )
                primer_ids = _build_primer_ids(tok, primer_len) if primer_len > 0 else []

            max_in = max(1, cfg.model.max_seq_len - max_new_tokens)
            full_ids = (primer_ids + prompt_ids)[-max_in:]
            rep_start = max(0, len(full_ids) - len(prompt_ids))

            generated = torch.tensor([full_ids], dtype=torch.long, device=device)
            use_mla_cache = cfg.model.backend == "mla"
            kv_caches: Any = None
            engram_caches: Any = None
            step_ids = generated

            new_token_ids: list[int] = []
            prev_text = ""
            t_start = time.perf_counter()
            t_decode_start: float | None = None

            yield {
                "type": "meta",
                "primer_len": len(primer_ids),
                "prompt_tokens": len(prompt_ids),
                "mode": mode,
            }

            for idx in range(max_new_tokens):
                amp_ctx = (
                    torch.amp.autocast(device_type=device.type, dtype=self.autocast_dtype)
                    if self.autocast_dtype is not None
                    else nullcontext()
                )
                with amp_ctx:
                    if use_mla_cache:
                        step_logits, kv_out, engram_caches = model.forward_with_kv_cache(
                            step_input_ids=step_ids,
                            full_input_ids=generated,
                            kv_caches=kv_caches,
                            engram_caches=engram_caches,
                        )
                        kv_caches = list(kv_out)
                        next_logits = step_logits[:, -1, :].float()
                    else:
                        out = model(input_ids=generated, return_logits=True)
                        next_logits = out["logits"][:, -1, :].float()

                # Repetition penalty (excluding primer tokens)
                if repetition_penalty != 1.0:
                    pen_slice = generated[0, rep_start:]
                    if pen_slice.numel() > 0:
                        unique_ids = torch.unique(pen_slice)
                        scores = next_logits[0, unique_ids]
                        next_logits[0, unique_ids] = torch.where(
                            scores > 0, scores / repetition_penalty, scores * repetition_penalty
                        )

                if temperature <= 0.0:
                    next_tok = next_logits.argmax(dim=-1, keepdim=True)
                else:
                    scaled = next_logits / temperature
                    if top_k > 0 and top_k < scaled.shape[-1]:
                        top_vals, _ = torch.topk(scaled, top_k, dim=-1)
                        scaled = scaled.masked_fill(scaled < top_vals[:, -1:], float("-inf"))
                    if top_p < 1.0:
                        sorted_logits, sorted_indices = torch.sort(scaled, descending=True, dim=-1)
                        sorted_probs = F.softmax(sorted_logits, dim=-1)
                        cum_probs = torch.cumsum(sorted_probs, dim=-1)
                        remove_mask = cum_probs > top_p
                        remove_mask[:, 1:] = remove_mask[:, :-1].clone()
                        remove_mask[:, 0] = False
                        scatter_mask = torch.zeros_like(remove_mask).scatter(
                            1, sorted_indices, remove_mask
                        )
                        scaled = scaled.masked_fill(scatter_mask, float("-inf"))
                    probs = F.softmax(scaled, dim=-1)
                    next_tok = torch.multinomial(probs, num_samples=1)

                tid = int(next_tok.item())
                if tid in stop_ids:
                    break

                if idx == 0:
                    t_decode_start = time.perf_counter()

                generated = torch.cat([generated, next_tok], dim=1)
                step_ids = next_tok
                new_token_ids.append(tid)

                full_decoded = tok.decode(new_token_ids, skip_special_tokens=True)
                delta = full_decoded[len(prev_text) :]
                prev_text = full_decoded

                now = time.perf_counter()
                elapsed = max(now - t_start, 1e-6)
                decode_tps = (
                    (len(new_token_ids) - 1) / max(now - t_decode_start, 1e-6)
                    if (t_decode_start is not None and len(new_token_ids) > 1)
                    else len(new_token_ids) / elapsed
                )
                yield {
                    "type": "token",
                    "delta": delta,
                    "tokens": len(new_token_ids),
                    "tok_per_sec": round(decode_tps, 1),
                }

                if generated.shape[1] >= cfg.model.max_seq_len:
                    break

            if device.type == "cuda":
                torch.cuda.synchronize(device)
                vram_peak = round(torch.cuda.max_memory_allocated(device) / (1024.0**2), 1)
            else:
                vram_peak = 0.0
            total_dt = max(time.perf_counter() - t_start, 1e-6)
            yield {
                "type": "done",
                "tokens": len(new_token_ids),
                "tok_per_sec": round(len(new_token_ids) / total_dt, 1),
                "elapsed_sec": round(total_dt, 2),
                "vram_peak_mb": vram_peak,
            }


HTML_PAGE = r"""<!DOCTYPE html>
<html lang="de">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>1B Sub-1-Bit MLA + Engram Studio</title>
<style>
  :root {
    --bg: #0c0f16;
    --panel: #141925;
    --panel-2: #1b2232;
    --border: #263046;
    --text: #e6ecf8;
    --muted: #8b9bb8;
    --accent: #38bdf8;
    --accent-2: #10b981;
    --danger: #f43f5e;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; font-family: system-ui, -apple-system, 'Segoe UI', Roboto, sans-serif;
    background: var(--bg); color: var(--text); height: 100vh; display: flex; overflow: hidden;
  }
  aside {
    width: 310px; min-width: 280px; background: var(--panel); border-right: 1px solid var(--border);
    padding: 18px 16px; display: flex; flex-direction: column; gap: 14px; overflow-y: auto;
  }
  h1 { font-size: 16px; margin: 0; font-weight: 700; letter-spacing: 0.2px; display: flex; align-items: center; gap: 8px; }
  .badge {
    font-size: 11px; padding: 2px 7px; border-radius: 999px; font-weight: 600;
    background: rgba(16, 185, 129, 0.14); color: var(--accent-2); border: 1px solid rgba(16, 185, 129, 0.35);
  }
  .card {
    background: var(--panel-2); border: 1px solid var(--border); border-radius: 10px; padding: 11px 12px;
    display: flex; flex-direction: column; gap: 8px;
  }
  .stat-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; }
  .stat { background: rgba(12, 15, 22, 0.55); border-radius: 7px; padding: 7px 9px; }
  .stat-k { font-size: 10px; text-transform: uppercase; color: var(--muted); letter-spacing: 0.5px; }
  .stat-v { font-size: 14px; font-weight: 700; margin-top: 2px; color: var(--text); }
  label { font-size: 12px; color: var(--muted); display: flex; justify-content: space-between; align-items: center; }
  label span.val { color: var(--accent); font-weight: 600; font-variant-numeric: tabular-nums; }
  select, input[type="range"], textarea {
    width: 100%; background: var(--bg); color: var(--text); border: 1px solid var(--border);
    border-radius: 7px; padding: 7px 9px; font-size: 13px; font-family: inherit;
  }
  input[type="range"] { padding: 0; border: none; accent-color: var(--accent); cursor: pointer; }
  .seg { display: grid; grid-template-columns: 1fr 1fr; gap: 6px; }
  .seg button {
    background: var(--bg); color: var(--muted); border: 1px solid var(--border); border-radius: 7px;
    padding: 7px 6px; font-size: 12px; font-weight: 600; cursor: pointer; transition: 0.15s;
  }
  .seg button.active { background: rgba(56, 189, 248, 0.15); color: var(--accent); border-color: var(--accent); }
  .btn {
    border: none; border-radius: 8px; padding: 9px 14px; font-size: 13px; font-weight: 600;
    cursor: pointer; transition: 0.15s;
  }
  .btn-primary { background: var(--accent); color: #08101c; }
  .btn-primary:hover { filter: brightness(1.08); }
  .btn-primary:disabled { opacity: 0.45; cursor: not-allowed; }
  .btn-danger { background: var(--danger); color: white; }
  .btn-ghost { background: var(--panel-2); color: var(--text); border: 1px solid var(--border); }
  .btn-ghost:hover { border-color: var(--accent); }

  main { flex: 1; display: flex; flex-direction: column; min-width: 0; }
  header {
    padding: 13px 22px; border-bottom: 1px solid var(--border); display: flex;
    justify-content: space-between; align-items: center; gap: 12px; background: rgba(20, 25, 37, 0.65);
  }
  .hud { display: flex; gap: 16px; font-size: 12px; color: var(--muted); font-variant-numeric: tabular-nums; }
  .hud b { color: var(--text); }
  #feed {
    flex: 1; overflow-y: auto; padding: 22px 26px; display: flex; flex-direction: column; gap: 16px;
  }
  .empty {
    margin: auto; max-width: 620px; text-align: center; color: var(--muted); line-height: 1.55;
  }
  .chips { display: flex; flex-wrap: wrap; justify-content: center; gap: 8px; margin-top: 14px; }
  .chip {
    background: var(--panel); border: 1px solid var(--border); color: var(--text); border-radius: 999px;
    padding: 7px 13px; font-size: 12px; cursor: pointer; transition: 0.15s;
  }
  .chip:hover { border-color: var(--accent); color: var(--accent); }
  .msg {
    max-width: 820px; padding: 13px 16px; border-radius: 12px; line-height: 1.6;
    white-space: pre-wrap; word-break: break-word; font-size: 14.5px;
  }
  .msg.user { align-self: flex-end; background: rgba(56, 189, 248, 0.13); border: 1px solid rgba(56, 189, 248, 0.3); }
  .msg.assistant { align-self: flex-start; background: var(--panel); border: 1px solid var(--border); width: 100%; }
  .msg .role { font-size: 11px; text-transform: uppercase; letter-spacing: 0.6px; color: var(--muted); margin-bottom: 6px; display: flex; justify-content: space-between; }
  .msg .prompt-echo { color: var(--accent); font-weight: 600; }
  .composer {
    border-top: 1px solid var(--border); padding: 14px 22px; background: var(--panel);
    display: flex; gap: 10px; align-items: flex-end;
  }
  .composer textarea {
    flex: 1; resize: none; min-height: 48px; max-height: 150px; padding: 11px 13px; font-size: 14px; line-height: 1.45;
  }
  .hint { font-size: 11px; color: var(--muted); line-height: 1.4; }
  @media (max-width: 820px) { aside { display: none; } }
</style>
</head>
<body>
  <aside>
    <h1>1B Sub-1-Bit Studio <span class="badge" id="badgeBits">0.64-Bit</span></h1>

    <div class="card">
      <div class="stat-grid">
        <div class="stat"><div class="stat-k">VRAM</div><div class="stat-v" id="stVram">—</div></div>
        <div class="stat"><div class="stat-k">Speed</div><div class="stat-v" id="stSpeed">—</div></div>
        <div class="stat"><div class="stat-k">Datei</div><div class="stat-v" id="stFile">—</div></div>
        <div class="stat"><div class="stat-k">Step</div><div class="stat-v" id="stStep">—</div></div>
      </div>
      <div class="hint" id="stGpu">Lade Modell-Status…</div>
    </div>

    <div class="card">
      <label>Checkpoint</label>
      <select id="selCkpt"></select>
      <label>Engram-Tabelle (235M)</label>
      <div class="seg">
        <button id="engCuda" class="active" onclick="setEngram('cuda')">GPU (schnell)</button>
        <button id="engCpu" onclick="setEngram('cpu')">CPU (676 MiB)</button>
      </div>
      <button class="btn btn-ghost" id="btnReload" onclick="reloadModel()">Modell laden / wechseln</button>
    </div>

    <div class="card">
      <label>Modus</label>
      <div class="seg">
        <button id="modeComp" class="active" onclick="setMode('completion')">Fortsetzung (Base)</button>
        <button id="modeChat" onclick="setMode('chat')">ChatML (SFT)</button>
      </div>
      <div class="hint" id="modeHint">Ideal für deinen 40k-Base-Checkpoint: tippe einen englischen Satzanfang, das Modell schreibt flüssig weiter.</div>
    </div>

    <div class="card">
      <label>Max New Tokens <span class="val" id="vMaxTok">140</span></label>
      <input type="range" id="rMaxTok" min="20" max="400" step="10" value="140" oninput="vMaxTok.textContent=this.value" />
      <label>Temperature <span class="val" id="vTemp">0.75</span></label>
      <input type="range" id="rTemp" min="0" max="1.4" step="0.05" value="0.75" oninput="vTemp.textContent=Number(this.value).toFixed(2)" />
      <label>Top-P <span class="val" id="vTopP">0.90</span></label>
      <input type="range" id="rTopP" min="0.1" max="1.0" step="0.05" value="0.90" oninput="vTopP.textContent=Number(this.value).toFixed(2)" />
      <label>Repetition Penalty <span class="val" id="vRep">1.15</span></label>
      <input type="range" id="rRep" min="1.0" max="1.5" step="0.05" value="1.15" oninput="vRep.textContent=Number(this.value).toFixed(2)" />
      <label>MLA-Primer (pos 256+)</label>
      <select id="selPrimer">
        <option value="auto" selected>Auto (empfohlen)</option>
        <option value="on">Immer aktiv</option>
        <option value="off">Aus (nur lange Prompts / SFT)</option>
      </select>
    </div>
  </aside>

  <main>
    <header>
      <div style="font-weight:600; font-size:14px;" id="hdrTitle">Base-Completion · Live-Stream</div>
      <div class="hud">
        <span>Tokens: <b id="hudTok">0</b></span>
        <span>Live: <b id="hudTps">—</b></span>
        <span>Peak VRAM: <b id="hudPeak">—</b></span>
        <button class="btn btn-ghost" style="padding:5px 10px; font-size:12px;" onclick="clearFeed()">Leeren</button>
      </div>
    </header>

    <div id="feed">
      <div class="empty" id="emptyState">
        <h2 style="color:var(--text); margin:0 0 8px; font-size:20px;">Dein eigenes 1B Sub-1-Bit Modell läuft lokal</h2>
        <div>Tippe unten einen englischen Satzanfang (Base-Modus) oder starte nach einem SFT-Run im ChatML-Modus — alle Tokens werden live in Echtzeit von deiner RTX 3060 gestreamt.</div>
        <div class="chips">
          <button class="chip" onclick="useSample(this.textContent)">The history of science shows that</button>
          <button class="chip" onclick="useSample(this.textContent)">In modern physics, quantum mechanics explains how</button>
          <button class="chip" onclick="useSample(this.textContent)">Throughout the nineteenth century, new inventions transformed</button>
          <button class="chip" onclick="useSample(this.textContent)">Deep beneath the ocean surface, marine ecosystems</button>
        </div>
      </div>
    </div>

    <div class="composer">
      <textarea id="inputBox" rows="2" placeholder="Englischen Satzanfang eingeben… (Enter = Senden, Shift+Enter = Neue Zeile)"></textarea>
      <button class="btn btn-primary" id="btnSend" onclick="send()">Senden</button>
      <button class="btn btn-danger" id="btnStop" style="display:none;" onclick="stopGen()">Stopp</button>
    </div>
  </main>

<script>
let currentMode = 'completion';
let selectedEngram = 'cuda';
let chatHistory = [{ role: 'system', content: 'You are a helpful, concise assistant.' }];
let abortCtrl = null;

function setMode(m) {
  currentMode = m;
  modeComp.classList.toggle('active', m === 'completion');
  modeChat.classList.toggle('active', m === 'chat');
  hdrTitle.textContent = m === 'chat' ? 'ChatML Multi-Turn · Live-Stream' : 'Base-Completion · Live-Stream';
  modeHint.textContent = m === 'chat'
    ? 'ChatML-Format (<|im_start|>user/assistant). Ideal nach einem SFT-Run mit scripts/sft.py.'
    : 'Ideal für deinen 40k-Base-Checkpoint: tippe einen englischen Satzanfang, das Modell schreibt flüssig weiter.';
  inputBox.placeholder = m === 'chat'
    ? 'Nachricht an den Assistenten eingeben… (Enter = Senden)'
    : 'Englischen Satzanfang eingeben… (Enter = Senden, Shift+Enter = Neue Zeile)';
}

function setEngram(dev) {
  selectedEngram = dev;
  engCuda.classList.toggle('active', dev === 'cuda');
  engCpu.classList.toggle('active', dev === 'cpu');
}

function useSample(txt) {
  inputBox.value = txt;
  send();
}

function clearFeed() {
  chatHistory = [{ role: 'system', content: 'You are a helpful, concise assistant.' }];
  feed.innerHTML = '';
  hudTok.textContent = '0';
  hudTps.textContent = '—';
}

async function refreshStatus() {
  const res = await fetch('/api/status');
  const s = await res.json();
  stGpu.textContent = s.gpu_name + (s.packed ? ' · 2-Bit Packed + CUDA Graphs' : ' · Unpacked BF16');
  stVram.textContent = s.vram_allocated_mb ? `${Math.round(s.vram_allocated_mb)} MiB` : 'CPU';
  stFile.textContent = s.file_size_mb ? `${Math.round(s.file_size_mb)} MiB` : '—';
  stStep.textContent = s.step ?? '—';
  hudPeak.textContent = s.vram_peak_mb ? `${Math.round(s.vram_peak_mb)} MiB` : '—';
  if (s.eff_bits) badgeBits.textContent = `${s.eff_bits.toFixed(2)}-Bit`;
  setEngram(s.engram_device || 'cuda');

  selCkpt.innerHTML = '';
  for (const c of (s.available_checkpoints || [])) {
    const opt = document.createElement('option');
    opt.value = c.path;
    opt.textContent = c.label;
    if (c.path.toLowerCase().endsWith(s.checkpoint.replace(/\\/g, '/').split('/').pop().toLowerCase())) {
      opt.selected = true;
    }
    selCkpt.appendChild(opt);
  }
  if (s.is_sft) setMode('chat');
}

async function reloadModel() {
  btnReload.disabled = true;
  btnReload.textContent = 'Lade Modell…';
  try {
    const res = await fetch('/api/load', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ checkpoint: selCkpt.value, engram_device: selectedEngram }),
    });
    if (!res.ok) throw new Error(await res.text());
    await refreshStatus();
  } catch (e) {
    alert('Fehler beim Laden: ' + e.message);
  } finally {
    btnReload.disabled = false;
    btnReload.textContent = 'Modell laden / wechseln';
  }
}

function stopGen() {
  if (abortCtrl) abortCtrl.abort();
}

async function send() {
  const text = inputBox.value.trim();
  if (!text || abortCtrl) return;

  const empty = document.getElementById('emptyState');
  if (empty) empty.remove();
  inputBox.value = '';

  let bodyEl;
  let metaEl;
  if (currentMode === 'chat') {
    const uDiv = document.createElement('div');
    uDiv.className = 'msg user';
    uDiv.textContent = text;
    feed.appendChild(uDiv);
    chatHistory.push({ role: 'user', content: text });

    const aDiv = document.createElement('div');
    aDiv.className = 'msg assistant';
    aDiv.innerHTML = '<div class="role"><span>Assistant</span><span class="m">…</span></div><div class="body"></div>';
    feed.appendChild(aDiv);
    metaEl = aDiv.querySelector('.m');
    bodyEl = aDiv.querySelector('.body');
  } else {
    const aDiv = document.createElement('div');
    aDiv.className = 'msg assistant';
    aDiv.innerHTML = '<div class="role"><span>1B Completion</span><span class="m">…</span></div><div class="body"><span class="prompt-echo"></span><span class="gen"></span></div>';
    aDiv.querySelector('.prompt-echo').textContent = text;
    feed.appendChild(aDiv);
    metaEl = aDiv.querySelector('.m');
    bodyEl = aDiv.querySelector('.gen');
  }
  feed.scrollTop = feed.scrollHeight;

  abortCtrl = new AbortController();
  btnSend.style.display = 'none';
  btnStop.style.display = 'inline-block';

  let fullReply = '';
  try {
    const res = await fetch('/api/generate', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      signal: abortCtrl.signal,
      body: JSON.stringify({
        mode: currentMode,
        prompt: text,
        messages: currentMode === 'chat' ? chatHistory : null,
        max_new_tokens: Number(rMaxTok.value),
        temperature: Number(rTemp.value),
        top_k: 40,
        top_p: Number(rTopP.value),
        repetition_penalty: Number(rRep.value),
        primer_mode: selPrimer.value,
      }),
    });

    const reader = res.body.getReader();
    const dec = new TextDecoder();
    let buf = '';
    let streamEnded = false;

    while (!streamEnded) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += dec.decode(value, { stream: true });
      const lines = buf.split('\n\n');
      buf = lines.pop() || '';
      for (const block of lines) {
        if (!block.startsWith('data: ')) continue;
        const ev = JSON.parse(block.slice(6));
        if (ev.type === 'token') {
          fullReply += ev.delta;
          bodyEl.textContent = fullReply;
          hudTok.textContent = ev.tokens;
          hudTps.textContent = `${ev.tok_per_sec} tok/s`;
          stSpeed.textContent = `${ev.tok_per_sec} tok/s`;
          metaEl.textContent = `${ev.tokens} tok · ${ev.tok_per_sec} tok/s`;
          feed.scrollTop = feed.scrollHeight;
        } else if (ev.type === 'done') {
          hudPeak.textContent = `${Math.round(ev.vram_peak_mb)} MiB`;
          metaEl.textContent = `${ev.tokens} tok · ${ev.tok_per_sec} tok/s · ${ev.elapsed_sec}s`;
          streamEnded = true;
          await reader.cancel().catch(() => {});
          break;
        } else if (ev.type === 'error') {
          bodyEl.textContent += '\n[Fehler: ' + ev.message + ']';
          streamEnded = true;
          await reader.cancel().catch(() => {});
          break;
        }
      }
    }
    if (currentMode === 'chat' && fullReply.trim()) {
      chatHistory.push({ role: 'assistant', content: fullReply.trim() });
    }
  } catch (e) {
    if (e.name !== 'AbortError') {
      bodyEl.textContent += '\n[Verbindungsfehler: ' + e.message + ']';
    } else {
      metaEl.textContent += ' · gestoppt';
    }
  } finally {
    abortCtrl = null;
    btnSend.style.display = 'inline-block';
    btnStop.style.display = 'none';
    inputBox.focus();
  }
}

inputBox.addEventListener('keydown', (e) => {
  if (e.key === 'Enter' && !e.shiftKey) {
    e.preventDefault();
    send();
  }
});

refreshStatus();
</script>
</body>
</html>
"""


def make_handler(engine: ModelEngine) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send_json(self, payload: dict[str, Any], code: int = 200) -> None:
            data = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self) -> None:  # noqa: N802
            if self.path in ("/", "/index.html"):
                body = HTML_PAGE.encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if self.path == "/api/status":
                self._send_json(engine.status())
                return
            self.send_error(HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                req = json.loads(raw.decode("utf-8"))
            except Exception as exc:
                self._send_json({"error": f"Invalid JSON: {exc}"}, code=400)
                return

            if self.path == "/api/load":
                try:
                    ckpt = str(req["checkpoint"])
                    eng_dev = req.get("engram_device")
                    cfg_p = DEFAULT_CONFIG if not ckpt.lower().endswith(".safetensors") else None
                    st = engine.load(ckpt, config_path=cfg_p, engram_device=eng_dev)
                    self._send_json(st)
                except Exception as exc:
                    self._send_json({"error": str(exc)}, code=500)
                return

            if self.path == "/api/generate":
                self.close_connection = True
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.end_headers()
                try:
                    for ev in engine.stream_generate(
                        mode=str(req.get("mode", "completion")),
                        prompt=str(req.get("prompt", "")),
                        messages=req.get("messages"),
                        max_new_tokens=max(1, min(512, int(req.get("max_new_tokens", 140)))),
                        temperature=max(0.0, float(req.get("temperature", 0.75))),
                        top_k=max(0, int(req.get("top_k", 40))),
                        top_p=max(0.05, min(1.0, float(req.get("top_p", 0.9)))),
                        repetition_penalty=max(1.0, float(req.get("repetition_penalty", 1.15))),
                        primer_mode=str(req.get("primer_mode", "auto")),
                    ):
                        chunk = f"data: {json.dumps(ev)}\n\n".encode("utf-8")
                        self.wfile.write(chunk)
                        self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                    return
                except Exception as exc:
                    try:
                        err = f"data: {json.dumps({'type': 'error', 'message': str(exc)})}\n\n".encode("utf-8")
                        self.wfile.write(err)
                        self.wfile.flush()
                    except Exception:
                        pass
                return

            self.send_error(HTTPStatus.NOT_FOUND)

    return Handler


def main() -> int:
    parser = argparse.ArgumentParser(description="Local streaming Web UI for 1B Sub-1-Bit MLA+Engram.")
    parser.add_argument("--checkpoint", type=str, default=DEFAULT_WEB_CHECKPOINT, help="Checkpoint to load at startup.")
    parser.add_argument("--config", type=str, default=DEFAULT_CONFIG, help="Fallback config for unpacked checkpoints.")
    parser.add_argument("--host", type=str, default="127.0.0.1", help="Bind host (default 127.0.0.1).")
    parser.add_argument("--port", type=int, default=7860, help="Bind port (default 7860).")
    parser.add_argument("--engram-device", type=str, choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--no-cuda-graph", action="store_true")
    parser.add_argument("--open", action="store_true", help="Open browser automatically after startup.")
    args = parser.parse_args()

    ckpt = Path(args.checkpoint)
    if not ckpt.is_file():
        ckpt = Path(RAW_DEFAULT_CHECKPOINT)

    engine = ModelEngine(device_str=args.device, use_cuda_graph=(not args.no_cuda_graph))
    eng_override: EngramDevice | None = None if args.engram_device == "auto" else args.engram_device
    print(f"[WebUI] Loading {ckpt} on {engine.gpu_name} ...", flush=True)
    st = engine.load(ckpt, config_path=args.config, engram_device=eng_override)
    url = f"http://{args.host}:{args.port}"
    print(
        f"[WebUI] Ready at {url} | VRAM={st['vram_allocated_mb']:.0f} MiB | "
        f"Packed={st['packed']} | EffBits={st['eff_bits']} | Step={st['step']}",
        flush=True,
    )

    server = ThreadingHTTPServer((args.host, args.port), make_handler(engine))
    if args.open:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[WebUI] Shutting down.", flush=True)
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
