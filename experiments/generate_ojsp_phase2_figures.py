"""Generate publication-grade 300-DPI Phase 2 figures for the IEEE OJSP manuscript.

Creates:
- ``fig6_nm001029_benchmark.png``: 3-panel real NEMAR nm001029 benchmark
  (a) Protocol A (real 22 kHz DBS phantom: NRMSE & LSD across methods),
  (b) Protocol B (real DBS + mixed spikes/DC/drift/50 Hz: NRMSE & clean-margin),
  (c) Protocol C (sampling-rate / aliasing curve from 500 Hz to 22 kHz).
- ``fig7_ablation_and_error_prop.png``: 3-panel ablation, error propagation & scaling
  (a) Component ablation on spikes_drift (LSD & FOOOF chi error),
  (b) Critical spike-density sweep (0 to 60 spikes -> FOOOF chi error propagation),
  (c) Linear runtime & constant-RAM scaling (1-60 min, 1-32 ch).
"""

from __future__ import annotations

import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PALETTE = {
    "blue": "#0072B2",
    "teal": "#009E73",
    "orange": "#D55E00",
    "purple": "#6A3D9A",
    "yellow": "#E69F00",
    "gray": "#595959",
    "red": "#CC3311",
}

METHOD_LABELS = {
    "v3_smarta_native": "lfplocal + SMARTA",
    "smarta_only_lp": "SMARTA + SOS-IIR",
    "v3_parrm_native": "lfplocal + PARRM",
    "parrm_only_lp": "PARRM + SOS-IIR",
    "template_sub_lp": "Template Sub. + IIR",
    "ssa_only_lp": "SSA (Hankel) + IIR",
    "adaptive_comb_lp": "Adaptive Comb LMS",
    "v3_ar_cleanline": "lfplocal (no native DBS)",
    "swt_bayes": "SWT BayesShrink",
    "wavelet_bayes": "Wavelet DWT Bayes",
    "hampel_cleanline": "Hampel + CleanLine",
    "vmd_denoise": "VMD (TSP 2014)",
    "v3_causal_streaming": "lfplocal (Causal)",
}

ABLATION_LABELS = {
    "full_ar_cleanline_ola50": "Full (OLA-50%)",
    "full_ar_cleanline_ola0": "Full (0% overlap)",
    "swap_linear_repair": "Linear repair",
    "swap_pchip_repair": "PCHIP repair",
    "swap_iir_notch": "IIR Notch (Q=30)",
    "swap_fir_bp_legacy": "Legacy 501t FIR BP",
    "post_filter_despike": "Post-filter despike",
}


def _set_ieee_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.0,
            "axes.titlesize": 8.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 8.0,
            "xtick.labelsize": 7.0,
            "ytick.labelsize": 7.0,
            "legend.fontsize": 6.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "figure.dpi": 300,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
        }
    )


def make_fig6_nm001029(nm_dir: Path, out_dir: Path) -> None:
    df_a = pd.read_csv(nm_dir / "protocol_a_summary.csv")
    df_b = pd.read_csv(nm_dir / "protocol_b_summary.csv")
    df_c = pd.read_csv(nm_dir / "protocol_c_aliasing_summary.csv")

    # Select top 10 representative methods for clean readability
    keep_a = [
        "v3_smarta_native",
        "smarta_only_lp",
        "vmd_denoise",
        "adaptive_comb_lp",
        "swt_bayes",
        "ssa_only_lp",
        "template_sub_lp",
        "v3_parrm_native",
        "hampel_cleanline",
        "v3_ar_cleanline",
    ]
    sub_a = df_a[df_a["method"].isin(keep_a)].sort_values("nrmse_stim")
    sub_b = df_b[df_b["method"].isin(keep_a)].sort_values("nrmse_stim")

    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.3))

    # (a) Protocol A: NRMSE & LSD
    ax = axes[0]
    y = np.arange(len(sub_a))
    colors = [
        PALETTE["blue"] if m == "v3_smarta_native"
        else (PALETTE["teal"] if m == "smarta_only_lp" else "#8C96A0")
        for m in sub_a["method"]
    ]
    bars = ax.barh(y, sub_a["nrmse_stim"], color=colors, edgecolor="none", height=0.68)
    ax.set_yticks(y)
    ax.set_yticklabels([METHOD_LABELS.get(m, m) for m in sub_a["method"]])
    ax.invert_yaxis()
    ax.set_xlabel("Median NRMSE (10–50 s Stim)")
    ax.set_title("(a) Protocol A: Real 22 kHz DBS")
    for b, lsd in zip(bars, sub_a["lsd_1_80_db"]):
        w = b.get_width()
        ax.text(w + 0.03, b.get_y() + b.get_height() / 2, f"{w:.2f} ({lsd:.1f} dB)", va="center", fontsize=6.0)
    ax.set_xlim(0, sub_a["nrmse_stim"].max() * 1.45)

    # (b) Protocol B: Mixed artifacts NRMSE
    ax = axes[1]
    y_b = np.arange(len(sub_b))
    colors_b = [
        PALETTE["blue"] if m == "v3_smarta_native"
        else (PALETTE["teal"] if m == "smarta_only_lp" else "#8C96A0")
        for m in sub_b["method"]
    ]
    bars_b = ax.barh(y_b, sub_b["nrmse_stim"], color=colors_b, edgecolor="none", height=0.68)
    ax.set_yticks(y_b)
    ax.set_yticklabels([METHOD_LABELS.get(m, m) for m in sub_b["method"]])
    ax.invert_yaxis()
    ax.set_xlabel("Median NRMSE (Mixed Artifacts)")
    ax.set_title("(b) Protocol B: DBS + Spikes/DC/50 Hz")
    for b, corr in zip(bars_b, sub_b["corr_stim"]):
        w = b.get_width()
        ax.text(w + 0.03, b.get_y() + b.get_height() / 2, f"{w:.2f} (r={corr:.2f})", va="center", fontsize=6.0)
    ax.set_xlim(0, sub_b["nrmse_stim"].max() * 1.42)

    # (c) Protocol C: Sampling-rate / aliasing limit
    ax = axes[2]
    style_map = {
        "v3_smarta_native": (PALETTE["blue"], "o-", 2.0, "lfplocal + SMARTA"),
        "smarta_only_lp": (PALETTE["teal"], "s--", 1.5, "SMARTA + SOS-IIR"),
        "v3_parrm_native": (PALETTE["orange"], "^-.", 1.5, "lfplocal + PARRM"),
        "ssa_only_lp": (PALETTE["purple"], "d:", 1.4, "SSA (Hankel)"),
        "v3_ar_cleanline": (PALETTE["gray"], "x:", 1.3, "lfplocal (no native DBS)"),
    }
    rates = [500.0, 1000.0, 2048.0, 4096.0, 22000.0]
    x_pos = np.arange(len(rates))
    for m, (col, fmt, lw, lbl) in style_map.items():
        sub = df_c[df_c["method"] == m].set_index("fs_input_hz").reindex(rates)
        ax.plot(x_pos, sub["lsd_1_80_db"], fmt, color=col, lw=lw, markersize=4.5, label=lbl)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(["0.5", "1.0", "2.05", "4.1", "22.0"])
    ax.set_xlabel("Input Sampling Rate (kHz)")
    ax.set_ylabel("Log-Spectral Distance (dB)")
    ax.set_title("(c) Protocol C: Aliasing & Rate Limit")
    ax.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=6.2)

    fig.subplots_adjust(wspace=0.48)
    out_path = out_dir / "fig6_nm001029_benchmark.png"
    fig.savefig(out_path)
    plt.close(fig)
    print(f"Saved {out_path}")


def make_fig7_ablation_and_scaling(abl_dir: Path, out_dir: Path) -> None:
    df_abl = pd.read_csv(abl_dir / "ablation_summary.csv")
    df_sw = pd.read_csv(abl_dir / "snr_density_sweep_summary.csv")
    df_sc = pd.read_csv(abl_dir / "scaling_and_latency.csv")

    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.1))

    # (a) Component ablation on spikes_drift
    ax = axes[0]
    sub = df_abl[(df_abl["regime"] == "spikes_drift") & (df_abl["variant"].isin(ABLATION_LABELS.keys()))].copy()
    sub = sub.sort_values("lsd_1_80_db")
    y = np.arange(len(sub))
    cols = [
        PALETTE["blue"] if v.startswith("full_")
        else (PALETTE["red"] if v in ("post_filter_despike", "swap_fir_bp_legacy") else PALETTE["yellow"])
        for v in sub["variant"]
    ]
    bars = ax.barh(y, sub["lsd_1_80_db"], color=cols, height=0.65)
    ax.set_yticks(y)
    ax.set_yticklabels([ABLATION_LABELS[v] for v in sub["variant"]])
    ax.invert_yaxis()
    ax.set_xlabel("Log-Spectral Distance (dB)")
    ax.set_title("(a) Ablation (Spikes + Drift)")
    for b, chi_e in zip(bars, sub["fooof_exponent_err"]):
        w = b.get_width()
        ax.text(w + 0.12, b.get_y() + b.get_height() / 2, f"{w:.2f} dB (Δχ={chi_e:.2f})", va="center", fontsize=6.0)
    ax.set_xlim(0, sub["lsd_1_80_db"].max() * 1.52)

    # (b) Critical spike density sweep -> FOOOF chi error propagation
    ax = axes[1]
    sw = df_sw[df_sw["sweep"] == "spike_count"]
    m_styles = {
        "lfplocal": (PALETTE["blue"], "o-", 2.0, "lfplocal"),
        "swt_bayes": (PALETTE["teal"], "s--", 1.5, "SWT BayesShrink"),
        "whole_sos_iir": (PALETTE["purple"], "^-.", 1.5, "Whole SOS-IIR"),
        "conv_fir_v2": (PALETTE["orange"], "d:", 1.5, "Conv. 501t FIR"),
    }
    for m, (col, fmt, lw, lbl) in m_styles.items():
        s = sw[sw["method"] == m].sort_values("level")
        ax.plot(s["level"], s["fooof_exponent_err"], fmt, color=col, lw=lw, markersize=4.5, label=lbl)
    ax.set_xlabel("Injected 20 SD Spikes per 60 s")
    ax.set_ylabel(r"FOOOF Exponent Error ($|\Delta\chi|$)")
    ax.set_title("(b) Error Propagation to 1/f Slope")
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=6.3)

    # (c) Linear duration scaling + RAM
    ax = axes[2]
    dur = df_sc[df_sc["mode"] == "duration_1ch"].sort_values("duration_min")
    l1 = ax.plot(dur["duration_min"], dur["runtime_s"], "o-", color=PALETTE["blue"], lw=2.0, markersize=4.5, label="Runtime (s)")
    ax.set_xlabel("Recording Duration (min, 1000 Hz)")
    ax.set_ylabel("Runtime (s)", color=PALETTE["blue"])
    ax.tick_params(axis="y", labelcolor=PALETTE["blue"])
    ax.set_title("(c) O(N) Scaling & Memory")
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    l2 = ax2.plot(dur["duration_min"], dur["peak_ram_mb"], "s--", color=PALETTE["orange"], lw=1.6, markersize=4.2, label="Peak RAM (MB)")
    ax2.set_ylabel("Peak RAM (MB)", color=PALETTE["orange"])
    ax2.tick_params(axis="y", labelcolor=PALETTE["orange"])
    ax2.grid(False)
    lines = l1 + l2
    ax.legend(lines, [l.get_label() for l in lines], loc="upper left", frameon=True, framealpha=0.92, fontsize=6.3)

    fig.subplots_adjust(wspace=0.42)
    out_path = out_dir / "fig7_ablation_and_error_prop.png"
    fig.savefig(out_path)
    plt.close(fig)
    print(f"Saved {out_path}")


def main() -> None:
    _set_ieee_style()
    nm_dir = Path("results/ojsp_phase2/nm001029")
    abl_dir = Path("results/ojsp_phase2/ablation_scaling")
    out_dir = Path("results/ojsp_phase2/figures")
    out_dir.mkdir(parents=True, exist_ok=True)

    make_fig6_nm001029(nm_dir, out_dir)
    make_fig7_ablation_and_scaling(abl_dir, out_dir)

    # Sync directly into IEEE_OJSP/manuscript/figures/
    ojsp_figs = Path("/Users/brunofaustino/Documents/DBS-MED/IEEE_OJSP/manuscript/figures")
    if ojsp_figs.exists():
        for png in out_dir.glob("*.png"):
            shutil.copy2(png, ojsp_figs / png.name)
            print(f"Copied {png.name} -> {ojsp_figs}")


if __name__ == "__main__":
    main()
