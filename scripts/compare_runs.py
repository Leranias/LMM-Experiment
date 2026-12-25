"""Compare Milestone 2A/2B benchmark runs from runs/*/summary.json.

Outputs a clean comparison table (CLI or Markdown) showing:
- Run Name, Mode, Effective Bit/Param (pure index/factor bitrate), Engram ON/OFF,
  Mean Loss (Last 10), Delta vs. 1.58-Bit Baseline, Codebook Utilization, tok/s, Peak VRAM.
- Automatic Engram-Ablation delta summary comparing matching ON vs. OFF runs.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

TERNARY_BITS = math.log2(3.0)


@dataclass(frozen=True)
class RunRow:
    run_name: str
    mode: str
    master_precision_str: str
    effective_bits: float
    amortized_bits: float
    engram_enabled: bool
    mean_loss_last_10: float
    final_loss: float
    delta_vs_baseline: float | None
    codebook_util_str: str
    tokens_per_sec: float
    peak_vram_mb: float
    generated_samples: dict[str, Any] | None = None
    timestamp_utc: str = ""
    device_name: str = ""


def _extract_master_precision(summary: dict[str, Any]) -> str:
    p_cfg = summary.get("config", {}).get("precision", {})
    t_cfg = summary.get("config", {}).get("training", {})
    master = str(p_cfg.get("master_dtype", "fp32"))
    sr = bool(p_cfg.get("stochastic_rounding", False))
    opt_state = str(p_cfg.get("optimizer_state_dtype", "fp32"))
    opt_sr = bool(p_cfg.get("optimizer_state_stochastic_rounding", False))
    lomo = bool(t_cfg.get("in_backward_step", False))
    lomo_suffix = "+LOMO" if lomo else ""
    if master in ("bf16", "fp8_e4m3"):
        tag = "SR" if sr else "RNE"
        if opt_state != "fp32":
            st_tag = f"{opt_state}+mSR" if opt_sr else opt_state
            return f"{master} ({tag}, {st_tag}{lomo_suffix})"
        return f"{master} ({tag}{lomo_suffix})"
    return master


def _extract_bits(summary: dict[str, Any]) -> tuple[str, float, float]:
    q_stats = summary.get("quantization_stats") or {}
    bl_cfg = summary.get("config", {}).get("model", {}).get("bitlinear", {})
    mode = str(q_stats.get("mode") or bl_cfg.get("mode") or "unknown")

    if "effective_bits_per_param" in q_stats and q_stats["effective_bits_per_param"] is not None:
        eff = float(q_stats["effective_bits_per_param"])
        amort = float(q_stats.get("amortized_bits_per_param", eff))
        return mode, eff, amort

    # Backwards compatibility for Milestone 2A summary.json created before quantization_stats
    if mode == "1.58bit":
        return mode, round(TERNARY_BITS, 4), round(TERNARY_BITS, 4)
    if mode == "1bit":
        return mode, 1.0, 1.0
    if mode == "lowrank_bitlinear":
        tb = float(bl_cfg.get("target_bits", 0.0))
        return mode, tb, tb
    if mode == "codebook":
        k = int(bl_cfg.get("codebook_size", 256))
        b = int(bl_cfg.get("block_size", 16))
        eff = math.log2(k) / float(b)
        return mode, eff, eff
    return mode, 16.0, 16.0


def _format_codebook_util(summary: dict[str, Any]) -> str:
    q_stats = summary.get("quantization_stats") or {}
    active = q_stats.get("codebook_active_mean")
    size = q_stats.get("codebook_size")
    pct = q_stats.get("codebook_utilization_pct")
    if active is None or size is None or pct is None:
        return "-"
    return f"{active:.1f}/{int(size)} ({pct:.1f}%)"


def load_run_rows(
    runs_dir: str | Path,
    baseline_name: str = "m2_local_158bit_baseline",
    prefix: str | None = None,
    run_names: list[str] | None = None,
    sort_by: str = "bitrate",
) -> list[RunRow]:
    """Load summary JSON files in runs_dir (supports both */summary.json and */*_summary.json)."""
    root = Path(runs_dir)
    if not root.exists():
        raise FileNotFoundError(f"Runs directory not found: {root}")

    allowed_names = set(run_names) if run_names else None
    seen_dirs: set[Path] = set()
    candidate_paths: list[Path] = []
    for pattern in ("*/*_summary.json", "*/summary.json"):
        for path in sorted(root.glob(pattern)):
            if path.parent not in seen_dirs:
                seen_dirs.add(path.parent)
                candidate_paths.append(path)
    candidate_paths.sort(key=lambda p: p.parent.name)

    summaries: list[dict[str, Any]] = []
    for path in candidate_paths:
        data = json.loads(path.read_text(encoding="utf-8"))
        name = str(data.get("run_name", ""))
        run_id = str(data.get("run_id", name))
        base_name = str(data.get("base_run_name", name))
        candidates = {name, run_id, base_name}
        if allowed_names is not None and not (candidates & allowed_names):
            continue
        if prefix and not any(c.startswith(prefix) for c in candidates):
            continue
        summaries.append(data)

    if not summaries:
        raise FileNotFoundError(
            f"No matching */summary.json or */*_summary.json files found under {root} "
            f"(prefix={prefix!r}, run_names={run_names!r})"
        )

    baseline_loss: float | None = None
    for s in summaries:
        s_names = {str(s.get("run_name", "")), str(s.get("run_id", "")), str(s.get("base_run_name", ""))}
        if baseline_name in s_names and s.get("mean_loss_last_10") is not None:
            baseline_loss = float(s["mean_loss_last_10"])
            break

    # If filtering by prefix excluded the default baseline, pick the first 1.58bit Engram-ON run,
    # or else the first fp32-master run in scope (e.g. Phase-1 A/B/C precision benchmarks).
    if baseline_loss is None:
        for s in summaries:
            mode, _, _ = _extract_bits(s)
            engram_on = bool(
                s.get("config", {}).get("model", {}).get("engram", {}).get("enabled", False)
            )
            if mode == "1.58bit" and engram_on and s.get("mean_loss_last_10") is not None:
                baseline_loss = float(s["mean_loss_last_10"])
                break
    if baseline_loss is None:
        for s in summaries:
            if (
                str(s.get("config", {}).get("precision", {}).get("master_dtype", "fp32")) == "fp32"
                and s.get("mean_loss_last_10") is not None
            ):
                baseline_loss = float(s["mean_loss_last_10"])
                break

    rows: list[RunRow] = []
    for s in summaries:
        mode, eff_bits, amort_bits = _extract_bits(s)
        engram_on = bool(s.get("config", {}).get("model", {}).get("engram", {}).get("enabled", False))
        mean_last_10 = float(s["mean_loss_last_10"])
        final_loss = float(s["final_loss"])
        delta = (mean_last_10 - baseline_loss) if baseline_loss is not None else None
        rows.append(
            RunRow(
                run_name=str(s["run_name"]),
                mode=mode,
                master_precision_str=_extract_master_precision(s),
                effective_bits=eff_bits,
                amortized_bits=amort_bits,
                engram_enabled=engram_on,
                mean_loss_last_10=mean_last_10,
                final_loss=final_loss,
                delta_vs_baseline=delta,
                codebook_util_str=_format_codebook_util(s),
                tokens_per_sec=float(s["mean_tokens_per_sec"]),
                peak_vram_mb=float(s["peak_vram_mb"]),
                generated_samples=s.get("generated_samples"),
                timestamp_utc=str(s.get("timestamp_utc", "")),
                device_name=str(s.get("device_name", "")),
            )
        )

    if sort_by == "time":
        rows.sort(key=lambda r: (r.timestamp_utc, r.run_name))
    else:
        # Sort: highest effective bitrate first, then Engram ON before OFF, then mode/name
        rows.sort(key=lambda r: (-round(r.effective_bits, 2), not r.engram_enabled, r.mode, r.run_name))
    return rows


def format_table(rows: list[RunRow], markdown: bool = False, show_samples: bool = False) -> str:
    """Format RunRows as an aligned ASCII or GitHub Markdown table plus Engram ablation summary."""
    headers = [
        "Run-Name",
        "Modus",
        "Master / SR",
        "Eff. Bit/Param",
        "Engram",
        "Mean Loss (L10)",
        "Delta vs Ref",
        "Codebook Util",
        "tok/s",
        "Peak VRAM (MiB)",
    ]

    data_rows: list[list[str]] = []
    for r in rows:
        delta_str = (
            "0.0000 (ref)"
            if r.delta_vs_baseline is not None and abs(r.delta_vs_baseline) < 1e-9
            else (f"{r.delta_vs_baseline:+.4f}" if r.delta_vs_baseline is not None else "-")
        )
        data_rows.append(
            [
                r.run_name,
                r.mode,
                r.master_precision_str,
                f"{r.effective_bits:.2f}",
                "AN" if r.engram_enabled else "AUS",
                f"{r.mean_loss_last_10:.4f}",
                delta_str,
                r.codebook_util_str,
                f"{r.tokens_per_sec:,.0f}",
                f"{r.peak_vram_mb:.1f}",
            ]
        )

    widths = [max(len(headers[i]), *(len(row[i]) for row in data_rows)) for i in range(len(headers))]

    lines: list[str] = []
    if markdown:
        lines.append("| " + " | ".join(headers[i].ljust(widths[i]) for i in range(len(headers))) + " |")
        lines.append("| " + " | ".join("-" * widths[i] for i in range(len(headers))) + " |")
        for row in data_rows:
            lines.append("| " + " | ".join(row[i].ljust(widths[i]) for i in range(len(headers))) + " |")
    else:
        sep = "+-" + "-+-".join("-" * w for w in widths) + "-+"
        lines.append(sep)
        lines.append("| " + " | ".join(headers[i].ljust(widths[i]) for i in range(len(headers))) + " |")
        lines.append(sep)
        for row in data_rows:
            lines.append("| " + " | ".join(row[i].ljust(widths[i]) for i in range(len(headers))) + " |")
        lines.append(sep)

    # Engram ablation summary for matching (mode, rounded_bits) pairs
    grouped: dict[tuple[str, float], dict[bool, RunRow]] = {}
    for r in rows:
        key = (r.mode, round(r.effective_bits, 2))
        grouped.setdefault(key, {})[r.engram_enabled] = r

    ablation_lines: list[str] = []
    for (mode, bits), pair in sorted(grouped.items(), key=lambda item: (-item[0][1], item[0][0])):
        if True in pair and False in pair:
            on_r, off_r = pair[True], pair[False]
            saved = off_r.mean_loss_last_10 - on_r.mean_loss_last_10
            ablation_lines.append(
                f"  - {mode} ({bits:.2f} Bit): Engram AN={on_r.mean_loss_last_10:.4f} vs. "
                f"AUS={off_r.mean_loss_last_10:.4f} -> Engram-Gewinn = {saved:+.4f} Loss"
            )

    if ablation_lines:
        lines.append("")
        lines.append("Engram-Ablation (positiver Wert = Verlust, den die Engram-Tabelle abfängt):")
        lines.extend(ablation_lines)

    if show_samples:
        sample_rows = [r for r in rows if r.generated_samples]
        if sample_rows:
            lines.append("")
            lines.append("Generierte Text-Samples:")
            for r in sample_rows:
                gs = r.generated_samples or {}
                lines.append(
                    f"\n[{r.run_name}] ({r.mode}, {r.effective_bits:.2f} Bit, "
                    f"Engram={'AN' if r.engram_enabled else 'AUS'})"
                )
                lines.append(f"  Greedy:          {gs.get('greedy', '')}")
                lines.append(f"  Sample (T={gs.get('temperature')}): {gs.get('sampled', '')}")

    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Compare benchmark runs in runs/*/summary.json.")
    parser.add_argument("--runs-dir", type=str, default="runs", help="Directory containing run folders.")
    parser.add_argument(
        "--baseline",
        type=str,
        default="m2_local_158bit_baseline",
        help="Run name used as 1.58-bit reference baseline.",
    )
    parser.add_argument(
        "--prefix",
        type=str,
        default=None,
        help="Optional run_name prefix filter (e.g. 'm2c_').",
    )
    parser.add_argument(
        "--runs",
        type=str,
        nargs="+",
        default=None,
        help="Optional explicit list of run names to compare.",
    )
    parser.add_argument("--markdown", action="store_true", help="Emit GitHub-flavored Markdown table.")
    parser.add_argument(
        "--show-samples",
        action="store_true",
        help="Also print generated text samples stored in summary.json.",
    )
    parser.add_argument(
        "--sort",
        type=str,
        choices=("bitrate", "time"),
        default="bitrate",
        help="Sort order: 'bitrate' (default) or 'time' (chronological hierarchy).",
    )
    args = parser.parse_args()

    rows = load_run_rows(
        args.runs_dir,
        baseline_name=args.baseline,
        prefix=args.prefix,
        run_names=args.runs,
        sort_by=args.sort,
    )
    print(format_table(rows, markdown=args.markdown, show_samples=args.show_samples))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
