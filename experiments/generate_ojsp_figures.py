#!/usr/bin/env python3
"""Generate publication-grade 300-DPI figures for the IEEE OJSP manuscript."""

from __future__ import annotations

import os
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_lfplocal")

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import signal

from lfplocal.filters import cascade_frequency_response, cleanline_multitaper, iir_notch


def _set_ieee_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.5,
            "axes.titlesize": 9.2,
            "axes.titleweight": "bold",
            "axes.labelsize": 8.5,
            "xtick.labelsize": 7.5,
            "ytick.labelsize": 7.5,
            "legend.fontsize": 7.0,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "figure.dpi": 300,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
        }
    )


def fig1_filter_and_cleanline(fig_dir: Path) -> None:
    resp = cascade_frequency_response(fs=1000.0)
    f = resp["freqs_hz"]

    fig, axes = plt.subplots(1, 2, figsize=(7.3, 2.75))

    # Panel A: Proposed SOS HP + FIR LP vs Conventional 501-tap FIR Bandpass
    ax = axes[0]
    m = f <= 100.0
    ax.plot(f[m], resp["db_v3"][m], color="#0072B2", lw=1.8, label="Proposed (SOS HP 1 Hz + FIR LP 80 Hz)")
    ax.plot(f[m], resp["db_v2"][m], color="#D55E00", lw=1.6, ls="--", label="Conventional 501-tap FIR (1–100 + 80 Hz)")
    ax.axvspan(1.0, 4.0, color="#F0E442", alpha=0.28, label="Delta (1–4 Hz)")
    ax.axvspan(13.0, 30.0, color="#009E73", alpha=0.14, label="Beta (13–30 Hz)")
    ax.set_xscale("log")
    ax.set_xlim(0.4, 110.0)
    ax.set_ylim(-60, 3)
    ax.set_xlabel("Frequency (Hz, log scale)")
    ax.set_ylabel("Zero-phase Gain (dB)")
    ax.set_title("(a) Band-Limiting Response: Delta Preservation")
    ax.annotate("Conv. FIR: -9.5 dB @ 1 Hz\n(-4.6 dB @ 2 Hz)", xy=(1.5, -7.1), xytext=(2.8, -28),
                arrowprops=dict(arrowstyle="->", color="#D55E00", lw=1.0), fontsize=6.9, color="#D55E00")
    ax.legend(loc="lower left", frameon=True, framealpha=0.92)

    # Panel B: CleanLine vs IIR Notch around 50 Hz in Gamma band
    ax = axes[1]
    fs = 1000.0
    t = np.arange(int(30 * fs)) / fs
    rng = np.random.default_rng(7)
    base = rng.standard_normal(len(t))
    sig = base + 2.5 * np.sin(2 * np.pi * 50.0 * t + 0.4)
    y_cl = cleanline_multitaper(sig, fs, line_freqs=(50.0,))
    y_no = iir_notch(sig, fs, freq_hz=50.0, q=30.0)
    fw, p_raw = signal.welch(sig, fs=fs, nperseg=4000)
    _, p_base = signal.welch(base, fs=fs, nperseg=4000)
    _, p_cl = signal.welch(y_cl, fs=fs, nperseg=4000)
    _, p_no = signal.welch(y_no, fs=fs, nperseg=4000)
    gm = (fw >= 35.0) & (fw <= 65.0)
    ax.plot(fw[gm], 10 * np.log10(p_raw[gm] + 1e-18), color="#999999", lw=1.0, alpha=0.7, label="Raw + 50 Hz line")
    ax.plot(fw[gm], 10 * np.log10(p_base[gm] + 1e-18), color="black", lw=1.2, ls=":", label="True background")
    ax.plot(fw[gm], 10 * np.log10(p_no[gm] + 1e-18), color="#D55E00", lw=1.5, ls="--", label="IIR Notch (Q=30)")
    ax.plot(fw[gm], 10 * np.log10(p_cl[gm] + 1e-18), color="#0072B2", lw=1.6, label="CleanLine (Multitaper F)")
    ax.set_xlim(38, 62)
    ax.set_ylim(-65, 5)
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("PSD (dB/Hz)")
    ax.set_title("(b) 50 Hz Suppression inside Gamma Band")
    ax.legend(loc="lower right", frameon=True, framealpha=0.92)

    plt.tight_layout()
    fig.savefig(fig_dir / "fig1_filter_and_cleanline.png")
    plt.close(fig)


def fig2_synthetic_benchmark(bench_dir: Path, fig_dir: Path) -> None:
    df = pd.read_csv(bench_dir / "preprocessing_benchmark_summary.csv")
    labels = {
        "v3_ar_cleanline": "Proposed (AR+CleanLine)",
        "v3_masked_cleanline": "Proposed (Masked)",
        "v3_ola50_cleanline": "Proposed (OLA-50%)",
        "v3_parrm_native": "Proposed + PARRM",
        "v3_notch_linear": "Proposed (Notch+Lin)",
        "cbeb_v2_chunk": "Conv. FIR (Chunked)",
        "whole_fir_v2": "Whole-Record FIR",
        "whole_sos_iir": "Whole-Record SOS-IIR",
        "hampel_cleanline": "Hampel Filter",
        "wavelet_bayes": "Wavelet (BayesShrink)",
        "parrm_only_lp": "PARRM + SOS-IIR",
        "template_sub_lp": "Template Subtraction",
    }
    colors = {
        "v3_ar_cleanline": "#0072B2",
        "v3_masked_cleanline": "#56B4E9",
        "v3_ola50_cleanline": "#009E73",
        "v3_parrm_native": "#004C77",
        "v3_notch_linear": "#CC79A7",
        "cbeb_v2_chunk": "#D55E00",
        "whole_fir_v2": "#E69F00",
        "whole_sos_iir": "#7F7F7F",
        "hampel_cleanline": "#8C564B",
        "wavelet_bayes": "#9467BD",
        "parrm_only_lp": "#2CA02C",
        "template_sub_lp": "#BCBD22",
    }

    fig, axes = plt.subplots(2, 2, figsize=(7.5, 5.4))
    panels = [
        ("clean", "delta_err_med", "(a) Clean Regime: Delta Error (%)"),
        ("spikes_drift", "beta_err_med", "(b) Spikes + Drift: Beta Error (%)"),
        ("line_emg", "clean_beta_err_med", "(c) Line + EMG: Clean-Chunk Beta Err. (%)"),
        ("dbs_130hz", "beta_err_med", "(d) 130 Hz DBS (2048 Hz): Beta Error (%)"),
    ]
    for ax, (reg, col, title) in zip(axes.flat, panels):
        sub = df[df["regime"] == reg].sort_values(col, ascending=True)
        y = np.arange(len(sub))
        cols_bar = [colors.get(m, "#555555") for m in sub["method"]]
        ax.barh(y, sub[col], color=cols_bar, edgecolor="black", linewidth=0.4, height=0.72)
        ax.set_yticks(y)
        ax.set_yticklabels([labels.get(m, m) for m in sub["method"]], fontsize=7.0)
        ax.invert_yaxis()
        ax.set_xlabel("Median Absolute % Error vs Ground Truth")
        ax.set_title(title, fontsize=8.8)
        for idx_i, val in enumerate(sub[col]):
            ax.text(
                val + max(sub[col]) * 0.02 + 0.05,
                idx_i,
                f"{val:.2f}%" if val < 1.0 else f"{val:.1f}%",
                va="center",
                fontsize=6.5,
            )
        ax.set_xlim(0, max(sub[col]) * 1.25 + 0.3)

    fig.subplots_adjust(wspace=0.52, hspace=0.38)
    fig.savefig(fig_dir / "fig2_synthetic_benchmark.png")
    plt.close(fig)


def fig3_spectral_1f_stress(bench_dir: Path, fig_dir: Path) -> None:
    df = pd.read_csv(bench_dir / "spectral_1f_stress_summary.csv")
    est_styles = {
        "welch_argmax_0p5hz": ("Welch argmax (0.5 Hz)", "#D55E00", "o", "--"),
        "multitaper_parabolic": ("Multitaper parabolic", "#E69F00", "s", "-."),
        "fooof_periodic": ("FOOOF / specparam periodic", "#0072B2", "^", "-"),
        "irasa_oscillatory": ("IRASA oscillatory", "#009E73", "D", "-"),
    }
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.95))

    ax = axes[0]
    for est, (lbl, col, mk, ls) in est_styles.items():
        sub = df[df["estimator"] == est].sort_values("true_exponent")
        ax.plot(sub["true_exponent"], sub["bias_hz_med"], label=lbl, color=col, marker=mk, ls=ls, lw=1.6, ms=5)
    ax.axhline(0.0, color="black", lw=0.8, ls=":")
    ax.set_xlabel(r"True Aperiodic Exponent ($\chi$ in $1/f^\chi$)")
    ax.set_ylabel("Median Peak Frequency Bias (Hz)")
    ax.set_title("(a) Peak Frequency Bias vs 1/f Slope", fontsize=8.8)

    ax = axes[1]
    for est, (lbl, col, mk, ls) in est_styles.items():
        sub = df[df["estimator"] == est].sort_values("true_exponent")
        ax.plot(sub["true_exponent"], sub["abs_err_hz_med"], label=lbl, color=col, marker=mk, ls=ls, lw=1.6, ms=5)
    ax.set_xlabel(r"True Aperiodic Exponent ($\chi$ in $1/f^\chi$)")
    ax.set_ylabel("Median Absolute Error (Hz)")
    ax.set_title("(b) Absolute Peak Error vs 1/f Slope", fontsize=8.8)

    handles, leg_labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, leg_labels, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.07), frameon=True, fontsize=7.4)
    fig.subplots_adjust(wspace=0.28, top=0.82)
    fig.savefig(fig_dir / "fig3_spectral_1f_stress.png")
    plt.close(fig)


def fig4_bodleian_within_between(bod_dir: Path, fig_dir: Path) -> None:
    dw = pd.read_csv(bod_dir / "v3_within_effects.csv")
    db = pd.read_csv(bod_dir / "v3_between_effects.csv").set_index("metric")

    pct_metrics = [
        ("delta_rel_power", "Delta rel. power"),
        ("theta_rel_power", "Theta rel. power"),
        ("alpha_rel_power", "Alpha rel. power"),
        ("beta_rel_power", "Beta rel. power"),
        ("low_beta_rel_power", "Low-beta (13–20 Hz)"),
        ("high_beta_rel_power", "High-beta (20–30 Hz)"),
        ("periodic_beta_power", "Periodic beta (1/f-free)"),
        ("periodic_low_beta_power", "Periodic low-beta"),
        ("periodic_high_beta_power", "Periodic high-beta"),
        ("gamma_rel_power", "Gamma rel. power*"),
        ("beta_peak_rel_power", "Beta peak salience"),
    ]
    abs_metrics = [
        ("aperiodic_exponent", "1/f exponent (FOOOF)"),
        ("irasa_exponent", "1/f exponent (IRASA)"),
        ("beta_peak_freq_hz", "Raw beta peak (Hz)"),
        ("periodic_beta_peak_freq_hz", "Periodic beta peak (Hz)"),
        ("irasa_beta_peak_freq_hz", "IRASA beta peak (Hz)"),
        ("pac_beta_gamma_z", "PAC z (13–30 -> 30–80)"),
        ("pac_lowbeta_gamma_z", "PAC z (13–22 -> 30–80)"),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(7.5, 4.6))

    # Left: Percentage-change biomarkers (Med vs DBS with BCa thick + Cluster thin CIs)
    ax = axes[0]
    y = np.arange(len(pct_metrics))
    off_shift = 0.17
    for cohort, col, dy in [("Medication", "#009E73", -off_shift), ("DBS", "#D55E00", +off_shift)]:
        sub = dw[dw["cohort"] == cohort].set_index("metric")
        vals = [sub.loc[m, "effect"] for m, _ in pct_metrics]
        blo = [sub.loc[m, "bca_lo"] for m, _ in pct_metrics]
        bhi = [sub.loc[m, "bca_hi"] for m, _ in pct_metrics]
        clo = [sub.loc[m, "cluster_ci_lo"] for m, _ in pct_metrics]
        chi = [sub.loc[m, "cluster_ci_hi"] for m, _ in pct_metrics]
        for i in range(len(pct_metrics)):
            ax.plot([clo[i], chi[i]], [y[i] + dy, y[i] + dy], color=col, lw=1.0, alpha=0.55)
            ax.plot([blo[i], bhi[i]], [y[i] + dy, y[i] + dy], color=col, lw=2.5, alpha=0.95)
        ax.scatter(vals, y + dy, color=col, s=24, zorder=5, label=f"{cohort} (thick: BCa 95% CI; thin: Cluster CI)")
    ax.axvline(0, color="black", lw=0.8, ls="--")
    ax.set_yticks(y)
    ax.set_yticklabels([lbl for _, lbl in pct_metrics], fontsize=7.3)
    ax.invert_yaxis()
    ax.set_xlabel("Median % Change (ON vs OFF)")
    ax.set_title("(a) Spectral Power, Sub-Bands & Salience", fontsize=8.8)

    # Right: Physical/z-scale biomarkers (1/f exponent, Peak Hz, PAC z) + Between-cohort q badges
    ax = axes[1]
    y2 = np.arange(len(abs_metrics))
    for cohort, col, dy in [("Medication", "#009E73", -off_shift), ("DBS", "#D55E00", +off_shift)]:
        sub = dw[dw["cohort"] == cohort].set_index("metric")
        vals = [sub.loc[m, "effect"] for m, _ in abs_metrics]
        blo = [sub.loc[m, "bca_lo"] for m, _ in abs_metrics]
        bhi = [sub.loc[m, "bca_hi"] for m, _ in abs_metrics]
        clo = [sub.loc[m, "cluster_ci_lo"] for m, _ in abs_metrics]
        chi = [sub.loc[m, "cluster_ci_hi"] for m, _ in abs_metrics]
        for i in range(len(abs_metrics)):
            ax.plot([clo[i], chi[i]], [y2[i] + dy, y2[i] + dy], color=col, lw=1.0, alpha=0.55)
            ax.plot([blo[i], bhi[i]], [y2[i] + dy, y2[i] + dy], color=col, lw=2.5, alpha=0.95)
        ax.scatter(vals, y2 + dy, color=col, s=24, zorder=5)
    # Annotate significant between-cohort dissociations
    for i, (m, _) in enumerate(abs_metrics):
        if m in db.index and db.loc[m, "q_perm"] < 0.05:
            ax.text(2.95, y2[i], f"Med-DBS\nq={db.loc[m, 'q_perm']:.3f}", va="center", ha="right",
                    fontsize=6.2, color="#0072B2", fontweight="bold")
    ax.axvline(0, color="black", lw=0.8, ls="--")
    ax.set_yticks(y2)
    ax.set_yticklabels([lbl for _, lbl in abs_metrics], fontsize=7.3)
    ax.invert_yaxis()
    ax.set_xlim(-8.3, 3.2)
    ax.set_xlabel(r"Median Absolute $\Delta$ ($\chi$, Hz, or $z$)")
    ax.set_title("(b) 1/f Slope, Peak Freq. & PAC (Med vs DBS)", fontsize=8.8)

    handles, leg_labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, leg_labels, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.03), frameon=True, fontsize=7.2)
    fig.subplots_adjust(wspace=0.54, top=0.88)
    fig.savefig(fig_dir / "fig4_bodleian_within_v3.png")
    plt.close(fig)


def fig5_temporal_and_multiverse(bod_dir: Path, fig_dir: Path) -> None:
    dt = pd.read_csv(bod_dir / "v3_med_temporal_trajectory.csv")
    dm = pd.read_csv(bod_dir / "v3_quality_multiverse.csv")

    fig, axes = plt.subplots(1, 3, figsize=(7.6, 2.75))

    # Left: Medication ON temporal trajectory
    ax = axes[0]
    x = np.arange(len(dt))
    ax.errorbar(
        x - 0.1,
        dt["beta_rel_pct_med"],
        yerr=[dt["beta_rel_pct_med"] - dt["beta_rel_ci_lo"], dt["beta_rel_ci_hi"] - dt["beta_rel_pct_med"]],
        fmt="o-",
        color="#0072B2",
        lw=1.4,
        ms=4,
        capsize=2.5,
        label="Beta rel. (%)",
    )
    ax.errorbar(
        x + 0.1,
        dt["periodic_beta_pct_med"],
        yerr=[dt["periodic_beta_pct_med"] - dt["periodic_beta_ci_lo"], dt["periodic_beta_ci_hi"] - dt["periodic_beta_pct_med"]],
        fmt="s--",
        color="#009E73",
        lw=1.4,
        ms=4,
        capsize=2.5,
        label="Periodic beta (%)",
    )
    ax.axhline(0, color="black", lw=0.8, ls=":")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{r.time_bin.replace(' min','')}\n({r.n_hemispheres})" for r in dt.itertuples()], fontsize=6.4)
    ax.set_xlabel("Med-ON Window (min; n)")
    ax.set_ylabel("Median % Change vs OFF")
    ax.set_title("(a) Med-ON Time Course", fontsize=8.5)
    ax.legend(loc="upper left", frameon=True, framealpha=0.9, fontsize=6.3)

    # Middle: Between-cohort 1/f exponent dissociation across retention thresholds
    ax = axes[1]
    sub_exp = dm[(dm["scope"] == "between") & (dm["metric"] == "aperiodic_exponent")].sort_values("retention", ascending=False)
    ax.plot(sub_exp["retention"] * 100, sub_exp["effect"], color="#0072B2", marker="D", lw=1.6, ms=4.2, label=r"$\Delta\chi$ (Med $-$ DBS)")
    ax.fill_between(sub_exp["retention"] * 100, sub_exp["ci_lo"], sub_exp["ci_hi"], color="#0072B2", alpha=0.18)
    ax.axhline(0, color="black", lw=0.8, ls=":")
    ax.set_xlim(102, 58)
    ax.set_xlabel("Quality Retention (%)")
    ax.set_ylabel(r"Between $\Delta\chi$ (Med $-$ DBS)")
    ax.set_title(r"(b) $1/f^\chi$ Dissociation (Med$-$DBS)", fontsize=8.5)
    ax.legend(loc="lower left", frameon=True, framealpha=0.9, fontsize=6.5)

    # Right: Between-cohort raw vs periodic beta peak frequency
    ax = axes[2]
    for m, lbl, col, mk in [
        ("periodic_beta_peak_freq_hz", "Periodic peak (FOOOF)", "#0072B2", "^"),
        ("beta_peak_freq_hz", "Raw peak (Multitaper)", "#D55E00", "o"),
    ]:
        sub = dm[(dm["scope"] == "between") & (dm["metric"] == m)].sort_values("retention", ascending=False)
        ax.plot(sub["retention"] * 100, sub["effect"], color=col, marker=mk, lw=1.5, ms=4.0, label=lbl)
        ax.fill_between(sub["retention"] * 100, sub["ci_lo"], sub["ci_hi"], color=col, alpha=0.15)
    ax.axhline(0, color="black", lw=0.8, ls=":")
    ax.set_xlim(102, 58)
    ax.set_xlabel("Quality Retention (%)")
    ax.set_ylabel(r"Between $\Delta f_\beta$ (Hz)")
    ax.set_title("(c) Raw vs Periodic Peak", fontsize=8.5)
    ax.legend(loc="upper left", frameon=True, framealpha=0.9, fontsize=6.2)

    fig.subplots_adjust(wspace=0.38)
    fig.savefig(fig_dir / "fig5_temporal_and_multiverse.png")
    plt.close(fig)


def main() -> None:
    _set_ieee_style()
    bench_dir = Path("analysis_outputs/ojsp_v3/synthetic_benchmark")
    bod_dir = Path("analysis_outputs/ojsp_v3/bodleian_v3")
    fig_dir = Path("analysis_outputs/ojsp_v3/figures")
    fig_dir.mkdir(parents=True, exist_ok=True)

    fig1_filter_and_cleanline(fig_dir)
    if (bench_dir / "preprocessing_benchmark_summary.csv").exists():
        fig2_synthetic_benchmark(bench_dir, fig_dir)
    if (bench_dir / "spectral_1f_stress_summary.csv").exists():
        fig3_spectral_1f_stress(bench_dir, fig_dir)
    if (bod_dir / "v3_within_effects.csv").exists():
        fig4_bodleian_within_between(bod_dir, fig_dir)
        fig5_temporal_and_multiverse(bod_dir, fig_dir)
    print(f"Generated figures in {fig_dir}: {[p.name for p in sorted(fig_dir.glob('*.png'))]}")


if __name__ == "__main__":
    main()
