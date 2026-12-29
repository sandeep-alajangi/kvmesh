#!/usr/bin/env python3
"""Generate publication-grade high-DPI matplotlib PNG charts from real kvmesh summary.json."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def configure_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "#0d1117",
            "axes.facecolor": "#161b22",
            "axes.edgecolor": "#30363d",
            "axes.labelcolor": "#e6edf3",
            "text.color": "#e6edf3",
            "xtick.color": "#c9d1d9",
            "ytick.color": "#c9d1d9",
            "grid.color": "#30363d",
            "grid.alpha": 0.55,
            "font.family": "DejaVu Sans",
            "font.size": 10.5,
            "axes.titlesize": 12.5,
            "axes.titleweight": "bold",
        }
    )


def plot_pipelined_and_tiers(data: dict, out_dir: Path) -> None:
    pipe = data["pipelined_transfer"]
    tier = data["tiered_kv_store"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.8), dpi=200)
    fig.subplots_adjust(wspace=0.28, top=0.84, bottom=0.17, left=0.07, right=0.97)
    fig.suptitle(
        "kvmesh Data Plane on Apple M5 Pro: Layer-Wise P→D Overlap & 3-Tier NVMe Prefetch",
        fontsize=13.5,
        fontweight="bold",
        color="#f0f6fc",
    )

    # Panel 1: Bulk vs. Layer-Wise Pipelined TTFT Breakdown
    labels = ["Bulk Post-Prefill\nCopy (0% overlap)", "Layer-Wise Pipelined\n(96.1% overlap)"]
    prefill_vals = [
        pipe["bulk_wall_ms"] - pipe["bulk_exposed_transfer_ms"],
        pipe["pipelined_wall_ms"] - pipe["pipelined_exposed_transfer_ms"],
    ]
    exposed_vals = [pipe["bulk_exposed_transfer_ms"], pipe["pipelined_exposed_transfer_ms"]]

    x = np.arange(len(labels))
    w = 0.52
    ax1.bar(x, prefill_vals, width=w, label="Prefill Compute (28 layers)", color="#388bfd")
    ax1.bar(
        x,
        exposed_vals,
        width=w,
        bottom=prefill_vals,
        label="Exposed KV Transfer",
        color="#f85149",
    )
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylabel("End-to-End Prefill + Transfer Time (ms)")
    ax1.set_title("Qwen2.5-1.5B (28 Layers, 14 MiB KV)")
    ax1.set_ylim(0, max(pipe["bulk_wall_ms"], pipe["pipelined_wall_ms"]) * 1.22)
    ax1.grid(axis="y", linestyle="--")
    ax1.legend(loc="upper right", frameon=True, facecolor="#0d1117", edgecolor="#30363d")

    ax1.text(
        0,
        pipe["bulk_wall_ms"] + 2.2,
        f'{pipe["bulk_wall_ms"]:.1f} ms\n(exposed: {pipe["bulk_exposed_transfer_ms"]:.1f} ms)',
        ha="center",
        va="bottom",
        fontsize=9.5,
        color="#ffa198",
        fontweight="bold",
    )
    ax1.text(
        1,
        pipe["pipelined_wall_ms"] + 2.2,
        f'{pipe["pipelined_wall_ms"]:.1f} ms (-{pipe["ttft_reduction_pct"]:.1f}%)\n'
        f'(exposed: {pipe["pipelined_exposed_transfer_ms"]:.2f} ms)',
        ha="center",
        va="bottom",
        fontsize=9.5,
        color="#56d364",
        fontweight="bold",
    )

    # Panel 2: 3-Tier KV Store Latency (log scale)
    tier_labels = [
        "Tier 0\nDevice Arena",
        "Tier 1\nHost RAM",
        "Tier 2 NVMe\n(F_NOCACHE)",
        "Async Prefetch\n(Tier 2→0)",
    ]
    p50_vals = [
        tier["tier0_device_p50_us"],
        tier["tier1_host_ram_p50_us"],
        tier["tier2_nvme_nocache_p50_us"],
        tier["prefetched_tier0_p50_us"],
    ]
    colors = ["#58a6ff", "#a371f7", "#f85149", "#3fb950"]
    x2 = np.arange(len(tier_labels))
    bars = ax2.bar(x2, p50_vals, width=0.55, color=colors)
    ax2.set_yscale("log")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(tier_labels)
    ax2.set_ylabel("p50 Fetch Latency (µs, log scale)")
    ax2.set_title("256 KiB KV Block Fetch Latency (F_NOCACHE NVMe)")
    ax2.set_ylim(1.0, max(p50_vals) * 3.8)
    ax2.grid(axis="y", linestyle="--")

    for idx, (bar, val) in enumerate(zip(bars, p50_vals)):
        extra = f"\n({tier['prefetch_speedup_x']:.1f}x faster)" if idx == 3 else ""
        ax2.text(
            bar.get_x() + bar.get_width() / 2.0,
            val * 1.20,
            f"{val:.2f} µs{extra}",
            ha="center",
            va="bottom",
            fontsize=9.3,
            fontweight="bold",
            color="#56d364" if idx == 3 else "#e6edf3",
        )

    out_path = out_dir / "pipelined_vs_bulk_and_tiers.png"
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_routing_and_disagg(data: dict, out_dir: Path) -> None:
    sim = data["fleet_sim_256gpu"]
    configs = [
        ("Colocated\nRound-Robin", sim["colocated_round_robin"], "#6e7681"),
        ("Colocated\nLocality", sim["colocated_prefix_locality"], "#d29922"),
        ("Disagg\nRound-Robin", sim["disagg_96p_160d_round_robin"], "#f85149"),
        ("Disagg\nP2C", sim["disagg_96p_160d_p2c"], "#db6d28"),
        ("Disagg\nLocality\n(kvmesh)", sim["disagg_96p_160d_prefix_locality"], "#3fb950"),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.1), dpi=200)
    fig.subplots_adjust(wspace=0.28, top=0.83, bottom=0.21, left=0.07, right=0.94)
    fig.suptitle(
        "256-GPU H100 Fleet Simulation (96P:160D Disagg vs. Colocated, 3,200 RPS Agentic Trace)",
        fontsize=12.8,
        fontweight="bold",
        color="#f0f6fc",
    )

    labels = [c[0] for c in configs]
    goodput = [c[1]["goodput_rps"] for c in configs]
    slo_pct = [c[1]["slo_attainment_pct"] for c in configs]
    colors = [c[2] for c in configs]

    x = np.arange(len(configs))
    bars = ax1.bar(x, goodput, width=0.56, color=colors)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=9.2)
    ax1.set_ylabel("SLO-Compliant Goodput (req/sec)")
    ax1.set_title("Fleet Goodput & SLO Attainment (%)")
    ax1.set_ylim(0, max(goodput) * 1.25)
    ax1.grid(axis="y", linestyle="--")

    for bar, gp, slo in zip(bars, goodput, slo_pct):
        ax1.text(
            bar.get_x() + bar.get_width() / 2.0,
            gp + 75,
            f"{gp:,.0f} rps\n({slo:.1f}% SLO)",
            ha="center",
            va="bottom",
            fontsize=8.8,
            fontweight="bold",
            color="#56d364" if slo > 95 else "#e6edf3",
        )

    # Panel 2: p99 TPOT & Prefix Cache Hit Rate
    tpot_p99 = [c[1]["tpot_p99_ms"] for c in configs]
    hit_pct = [c[1]["prefix_hit_pct"] for c in configs]
    w = 0.36
    ax2.bar(x - w / 2, tpot_p99, width=w, label="p99 TPOT (ms)", color="#f0883e")
    ax2.axhline(14.0, color="#f85149", linestyle="--", linewidth=1.6, label="TPOT SLO (14 ms)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=9.2)
    ax2.set_ylabel("p99 Inter-Token Latency / TPOT (ms)", color="#f0883e")
    ax2.set_ylim(0, 118)
    ax2.grid(axis="y", linestyle="--")
    ax2.set_title("Decode Interference (p99 TPOT) vs. Prefix Cache Hit Rate")

    ax2b = ax2.twinx()
    ax2b.plot(
        x,
        hit_pct,
        color="#58a6ff",
        marker="o",
        linewidth=2.3,
        markersize=7,
        label="Prefix Cache Hit Rate (%)",
    )
    ax2b.set_ylabel("Prefix Cache Hit Rate (%)", color="#58a6ff")
    ax2b.set_ylim(0, 122)
    ax2b.tick_params(axis="y", colors="#58a6ff")
    for xi, hp in zip(x, hit_pct):
        dy = -9.5 if xi == 0 else 4.0
        ax2b.text(xi, hp + dy, f"{hp:.1f}%", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color="#79c0ff")

    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2b.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="upper center", ncol=3, frameon=True, facecolor="#0d1117", edgecolor="#30363d", fontsize=8.0)

    out_path = out_dir / "routing_and_disagg_comparison.png"
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_pd_ratio_sweep(data: dict, out_dir: Path) -> None:
    sweep = data["fleet_sim_256gpu"]["pd_ratio_sweep"]
    ratios = [f'{r["prefill_gpus"]}P:{r["decode_gpus"]}D' for r in sweep]
    gp_dollar = [r["goodput_per_gpu_dollar"] for r in sweep]
    ttft_p99 = [r["ttft_p99_ms"] for r in sweep]
    tpot_p99 = [r["tpot_p99_ms"] for r in sweep]
    x = np.arange(len(sweep))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 4.8), dpi=200)
    fig.subplots_adjust(wspace=0.27, top=0.83, bottom=0.18, left=0.08, right=0.95)
    fig.suptitle(
        "256-GPU Disaggregated P:D Replica Ratio Sweep (Prefix-Locality Routing, $4.00/GPU-hr)",
        fontsize=13.2,
        fontweight="bold",
        color="#f0f6fc",
    )

    # Panel 1: Inverted-U Goodput per GPU-$ curve
    bar_colors = ["#f85149", "#d29922", "#3fb950", "#2ea043", "#2ea043", "#d29922", "#f85149"]
    bars = ax1.bar(x, gp_dollar, width=0.58, color=bar_colors)
    ax1.set_xticks(x)
    ax1.set_xticklabels(ratios, rotation=18, ha="right")
    ax1.set_ylabel("Goodput per GPU-Dollar (req / GPU-$)")
    ax1.set_title("Cost Efficiency Optimum (Goodput / GPU-$)")
    ax1.set_ylim(0, max(gp_dollar) * 1.28)
    ax1.grid(axis="y", linestyle="--")

    for bar, val in zip(bars, gp_dollar):
        ax1.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + 260,
            f"{val:,.0f}",
            ha="center",
            va="bottom",
            fontsize=8.8,
            fontweight="bold",
            color="#e6edf3",
        )

    ax1.annotate(
        "Optimal Zone (100% SLO)",
        xy=(3.5, max(gp_dollar)),
        xytext=(3.5, max(gp_dollar) * 1.15),
        ha="center",
        fontsize=9.3,
        fontweight="bold",
        color="#56d364",
    )

    # Panel 2: Opposite-edge TTFT vs TPOT SLO crossings
    ax2.plot(x, ttft_p99, color="#58a6ff", marker="s", linewidth=2.3, label="p99 TTFT (ms)")
    ax2.axhline(180.0, color="#58a6ff", linestyle="--", linewidth=1.3, alpha=0.8, label="TTFT SLO (180 ms)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(ratios, rotation=18, ha="right")
    ax2.set_ylabel("p99 TTFT (ms)", color="#58a6ff")
    ax2.set_ylim(0, max(ttft_p99) * 1.12)
    ax2.tick_params(axis="y", colors="#58a6ff")
    ax2.grid(axis="y", linestyle="--")
    ax2.set_title("Prefill-Starved (Left) vs. Decode-Starved (Right)")

    ax2b = ax2.twinx()
    ax2b.plot(x, tpot_p99, color="#f0883e", marker="o", linewidth=2.3, label="p99 TPOT (ms)")
    ax2b.axhline(14.0, color="#f0883e", linestyle=":", linewidth=1.5, alpha=0.9, label="TPOT SLO (14 ms)")
    ax2b.set_ylabel("p99 TPOT (ms)", color="#f0883e")
    ax2b.set_ylim(0, max(tpot_p99) * 1.25)
    ax2b.tick_params(axis="y", colors="#f0883e")

    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2b.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="upper center", frameon=True, facecolor="#0d1117", edgecolor="#30363d", fontsize=8.3)

    out_path = out_dir / "pd_ratio_sweep_256gpu.png"
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_e2e_disagg_qwen(e2e_path: Path, out_dir: Path) -> None:
    if not e2e_path.exists():
        return
    d = json.loads(e2e_path.read_text(encoding="utf-8"))
    s = d["prompt_systems_128tok"]
    bulk = s["bulk_post_prefill"]
    pipe = s["layerwise_pipelined"]
    c_f32 = s["colocated_f32_amx"]
    c_f16 = s["colocated_f16_neon"]
    het = s["heterogeneous_disagg_f32p_f16d"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.0), dpi=200)
    fig.subplots_adjust(wspace=0.28, top=0.81, bottom=0.19, left=0.07, right=0.96)
    fig.suptitle(
        "Real Two-Process Disaggregated Qwen2.5-1.5B-Instruct (kvmesh POSIX SHM + HW CRC32 ↔ infercore)",
        fontsize=12.6,
        fontweight="bold",
        color="#f0f6fc",
    )

    # Panel 1: Exposed SHM KV Transfer Latency (Bulk vs. Layer-Wise Pipelined on 28 real layers = 7.0 MiB KV)
    m_labels = ["Bulk Post-Prefill\n(0% overlap)", "Layer-Wise Pipelined\n(89.9% overlap)", "Heterogeneous Pipelined\n(90.7% overlap)"]
    exposed = [
        bulk["exposed_transfer_ms"],
        pipe["exposed_transfer_ms"],
        het["exposed_transfer_ms"],
    ]
    colors1 = ["#f85149", "#3fb950", "#58a6ff"]
    x1 = np.arange(len(m_labels))
    bars1 = ax1.bar(x1, exposed, width=0.52, color=colors1)
    ax1.set_xticks(x1)
    ax1.set_xticklabels(m_labels, fontsize=9.2)
    ax1.set_ylabel("Exposed Cross-Process SHM Transfer (ms)")
    ax1.set_title("28 Real Layers (7.0 MiB FP32 KV, 0 CRC Errors)")
    ax1.set_ylim(0, max(exposed) * 1.32)
    ax1.grid(axis="y", linestyle="--")

    for i, (b, v) in enumerate(zip(bars1, exposed)):
        suffix = "" if i == 0 else f"\n({bulk['exposed_transfer_ms'] / max(v, 1e-6):.1f}× lower)"
        ax1.text(
            b.get_x() + b.get_width() / 2.0,
            v + 0.04,
            f"{v:.3f} ms{suffix}",
            ha="center",
            va="bottom",
            fontsize=9.0,
            fontweight="bold",
            color="#56d364" if i > 0 else "#ffa198",
        )

    # Panel 2: End-to-End 128-Prompt + 16-Token Generation Latency (Prefill + Decode Breakdown)
    c_labels = [
        "Colocated\nF16 NEON",
        "Colocated\nF32 AMX",
        "2-Process Disagg\nF32 P → F32 D\n(BIT-EXACT 0.0 diff)",
        "2-Process Disagg\nF32 P → F16 D\n(Heterogeneous)",
    ]
    prefill_ms = [c_f16["prefill_ms"], c_f32["prefill_ms"], pipe["e2e_ttft_ms"], het["e2e_ttft_ms"]]
    decode_ms = [c_f16["decode_ms"], c_f32["decode_ms"], pipe["decode_ms"], het["decode_ms"]]
    totals = [c_f16["total_ms"], c_f32["total_ms"], pipe["e2e_total_ms"], het["e2e_total_ms"]]

    x2 = np.arange(len(c_labels))
    w = 0.54
    ax2.bar(x2, prefill_ms, width=w, label="Prefill + KV Handoff (TTFT)", color="#388bfd")
    ax2.bar(x2, decode_ms, width=w, bottom=prefill_ms, label="16-Token Decode (Process D)", color="#a371f7")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(c_labels, fontsize=8.6)
    ax2.set_ylabel("End-to-End Request Latency (ms)")
    ax2.set_title("128-Tok Prompt + 16-Tok Decode (16/16 Exact Tokens)")
    ax2.set_ylim(0, max(totals) * 1.18)
    ax2.grid(axis="y", linestyle="--")
    ax2.legend(loc="upper right", frameon=True, facecolor="#0d1117", edgecolor="#30363d", fontsize=8.5)

    for i, tot in enumerate(totals):
        extra = ""
        if i == 3:
            extra = f"\n({het['speedup_vs_colocated_f32']:.2f}× vs F32\n{het['speedup_vs_colocated_f16']:.2f}× vs F16)"
        ax2.text(
            x2[i],
            tot + 75,
            f"{tot:.0f} ms{extra}",
            ha="center",
            va="bottom",
            fontsize=8.4,
            fontweight="bold",
            color="#56d364" if i == 3 else "#e6edf3",
        )

    out_path = out_dir / "e2e_disagg_qwen.png"
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def main() -> None:
    repo = Path(__file__).resolve().parent.parent
    summary_path = repo / "benchmarks" / "results" / "summary.json"
    e2e_path = repo / "benchmarks" / "results" / "e2e_infercore_disagg.json"
    out_dir = repo / "docs" / "assets"
    out_dir.mkdir(parents=True, exist_ok=True)

    data = json.loads(summary_path.read_text(encoding="utf-8"))
    configure_style()
    plot_pipelined_and_tiers(data, out_dir)
    plot_routing_and_disagg(data, out_dir)
    plot_pd_ratio_sweep(data, out_dir)
    plot_e2e_disagg_qwen(e2e_path, out_dir)
    print(f"Generated benchmark charts in {out_dir}")


if __name__ == "__main__":
    main()
