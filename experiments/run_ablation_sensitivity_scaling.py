"""Phase 2: Ablation, sensitivity, critical SNR sweep, scaling, and generator calibration.

Addresses OJSP advisor items:
- Item 6:  Empirical calibration check of synthetic generator vs Bodleian/nm001029
- Item 12: Critical contamination sweep (spike count & amplitude, EMG SNR)
- Item 17: Error propagation from preprocessing -> FOOOF chi, peak freq, periodic beta
- Item 18: Boundary discontinuity & clean-window preservation (0% vs OLA-50%)
- Item 19: Component-by-component ablation study
- Item 20: Hyperparameter sensitivity (MAD thr, AR order, chunk size, target fs)
- Item 22: Computational scaling (runtime & peak RAM vs duration & channel count)
- Item 23: Causal streaming latency report

Outputs saved to ``results/ojsp_phase2/ablation_scaling/``.
"""

from __future__ import annotations

import argparse
import time
import tracemalloc
import warnings
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from scipy import signal, stats

from lfplocal.artifacts import detect_rolling_mad_outliers, detect_saturation_flatline, repair_gaps
from lfplocal.baselines import clean_cbeb_v2, clean_swt_bayes, clean_whole_sos_iir
from lfplocal.filters import cleanline_multitaper, decimate_polyphase, fir_lowpass, sos_highpass
from lfplocal.io import build_nm001029_manifest, load_brainvision_pair
from lfplocal.metrics import (
    compute_boundary_discontinuity,
    compute_spectral_preservation_metrics,
    compute_time_domain_metrics,
)
from lfplocal.pipeline import PipelineConfig, preprocess_causal_streaming, preprocess_recording_v3
from lfplocal.spectral import compute_multitaper_psd, fit_aperiodic_periodic_fooof
from lfplocal.synthetic import generate_synthetic_lfp

warnings.filterwarnings("ignore", category=UserWarning)


def run_ablation_variant(x: np.ndarray, fs: float, variant: str) -> np.ndarray:
    """Execute one controlled single-component ablation of lfplocal."""
    if variant == "full_ar_cleanline_ola0":
        cfg = PipelineConfig(overlap=0.0, line_method="cleanline", repair_method="ar")
        y, _, _, _ = preprocess_recording_v3(x, fs, cfg)
        return y
    if variant == "full_ar_cleanline_ola50":
        cfg = PipelineConfig(overlap=0.50, line_method="cleanline", repair_method="ar")
        y, _, _, _ = preprocess_recording_v3(x, fs, cfg)
        return y
    if variant == "swap_linear_repair":
        cfg = PipelineConfig(overlap=0.0, line_method="cleanline", repair_method="linear")
        y, _, _, _ = preprocess_recording_v3(x, fs, cfg)
        return y
    if variant == "swap_pchip_repair":
        cfg = PipelineConfig(overlap=0.0, line_method="cleanline", repair_method="pchip")
        y, _, _, _ = preprocess_recording_v3(x, fs, cfg)
        return y
    if variant == "swap_iir_notch":
        cfg = PipelineConfig(overlap=0.0, line_method="notch", repair_method="ar")
        y, _, _, _ = preprocess_recording_v3(x, fs, cfg)
        return y
    if variant == "no_line_removal":
        cfg = PipelineConfig(overlap=0.0, line_method="none", repair_method="ar")
        y, _, _, _ = preprocess_recording_v3(x, fs, cfg)
        return y
    if variant == "swap_fir_bp_legacy":
        # Replace SOS HP + FIR LP with legacy dual 501-tap FIR bandpass (keeps MAD/AR/CleanLine).
        out = []
        step = int(60 * fs)
        for s in range(0, len(x), step):
            seg = x[s : min(len(x), s + step)] - np.median(x[s : min(len(x), s + step)])
            nyq = fs / 2.0
            b_bp = signal.firwin(501, [1.0 / nyq, 100.0 / nyq], pass_zero=False)
            seg = signal.filtfilt(b_bp, [1.0], seg)
            seg = fir_lowpass(seg, fs, cutoff_hz=80.0, taps=501)
            seg = cleanline_multitaper(seg, fs, line_freqs=(50.0,))
            out.append(signal.detrend(seg, type="linear"))
        return np.concatenate(out)
    if variant == "post_filter_despike":
        # Move MAD/AR despiking AFTER band-limiting (induces ~1 s ringing).
        out = []
        step = int(60 * fs)
        for s in range(0, len(x), step):
            seg = x[s : min(len(x), s + step)] - np.median(x[s : min(len(x), s + step)])
            seg = sos_highpass(seg, fs, cutoff_hz=1.0, order=4)
            seg = fir_lowpass(seg, fs, cutoff_hz=80.0, taps=501)
            seg = cleanline_multitaper(seg, fs, line_freqs=(50.0,))
            seg = signal.detrend(seg, type="linear")
            pm = detect_rolling_mad_outliers(seg, fs, win_sec=0.5, z_thr=5.0) | detect_saturation_flatline(seg)
            if np.any(pm):
                seg = repair_gaps(seg, pm, method="ar", ar_order=16)
            out.append(seg)
        return np.concatenate(out)
    raise ValueError(f"Unknown ablation variant: {variant}")


def run_ablation(seeds: int = 12) -> pd.DataFrame:
    variants = [
        "full_ar_cleanline_ola0",
        "full_ar_cleanline_ola50",
        "swap_linear_repair",
        "swap_pchip_repair",
        "swap_iir_notch",
        "no_line_removal",
        "swap_fir_bp_legacy",
        "post_filter_despike",
    ]
    rows: List[Dict[str, object]] = []
    for regime in ("clean", "spikes_drift", "line_emg"):
        for seed in range(seeds):
            syn = generate_synthetic_lfp(duration_s=180.0, fs=1000.0, regime=regime, seed=100 + seed)
            ref_oracle = fir_lowpass(sos_highpass(syn.signal_clean, 1000.0, cutoff_hz=1.0, order=4), 1000.0, cutoff_hz=80.0)
            c0, c1 = 60000, 120000  # mid-record chunk
            for v in variants:
                est = run_ablation_variant(syn.signal_noisy, 1000.0, v)
                td = compute_time_domain_metrics(ref_oracle[c0:c1], est[c0:c1], noisy=syn.signal_noisy[c0:c1])
                sp = compute_spectral_preservation_metrics(ref_oracle[c0:c1], est[c0:c1], 1000.0)
                b_disc = compute_boundary_discontinuity(est, 1000.0, chunk_sec=60.0)
                rows.append(
                    {
                        "regime": regime,
                        "variant": v,
                        "seed": seed,
                        "nrmse": td["nrmse"],
                        "corr": td["pearson_r"],
                        "lsd_1_80_db": sp["lsd_1_80_db"],
                        "delta_rel_err_pct": sp["delta_rel_err_pct"],
                        "beta_rel_err_pct": sp["beta_rel_err_pct"],
                        "gamma_rel_err_pct": sp["gamma_rel_err_pct"],
                        "fooof_exponent_err": sp["fooof_exponent_err"],
                        "fooof_periodic_peak_err_hz": sp["fooof_periodic_peak_err_hz"],
                        "boundary_ratio": b_disc,
                    }
                )
    return pd.DataFrame(rows)


def run_sensitivity(seeds: int = 8) -> pd.DataFrame:
    rows: List[Dict[str, object]] = []
    grid = [
        ("pre_spike_thr_mad", [4.0, 5.0, 6.0, 8.0]),
        ("ar_order", [4, 8, 16, 32]),
        ("chunk_sec", [15.0, 30.0, 60.0, 120.0]),
        ("target_fs_hz", [250.0, 500.0, 1000.0, 2048.0]),
    ]
    for param, values in grid:
        for val in values:
            for seed in range(seeds):
                fs_gen = float(val) if param == "target_fs_hz" and val > 1000.0 else 1000.0
                syn = generate_synthetic_lfp(duration_s=180.0, fs=fs_gen, regime="spikes_drift", seed=200 + seed)
                kwargs = {"overlap": 0.0, "line_method": "cleanline", "repair_method": "ar"}
                kwargs[param] = val
                cfg = PipelineConfig(**kwargs)
                est, fs_out, _, _ = preprocess_recording_v3(syn.signal_noisy, fs_gen, cfg)
                ref, _ = decimate_polyphase(syn.signal_clean, fs_gen, fs_out)
                ref = fir_lowpass(sos_highpass(ref, fs_out, cutoff_hz=1.0, order=4), fs_out, cutoff_hz=80.0)
                c0, c1 = int(60 * fs_out), int(120 * fs_out)
                td = compute_time_domain_metrics(ref[c0:c1], est[c0:c1])
                sp = compute_spectral_preservation_metrics(ref[c0:c1], est[c0:c1], fs_out)
                rows.append(
                    {
                        "param": param,
                        "value": float(val),
                        "seed": seed,
                        "nrmse": td["nrmse"],
                        "lsd_1_80_db": sp["lsd_1_80_db"],
                        "beta_rel_err_pct": sp["beta_rel_err_pct"],
                        "fooof_exponent_err": sp["fooof_exponent_err"],
                    }
                )
    return pd.DataFrame(rows)


def run_snr_density_sweep(seeds: int = 8) -> pd.DataFrame:
    """Critical contamination sweep tracking error propagation to spectral biomarkers."""
    rows: List[Dict[str, object]] = []
    methods = {
        "lfplocal": lambda x, fs: preprocess_recording_v3(x, fs, PipelineConfig())[0],
        "conv_fir_v2": clean_cbeb_v2,
        "whole_sos_iir": clean_whole_sos_iir,
        "swt_bayes": clean_swt_bayes,
    }
    # 1. Spike density sweep (at 20 SD)
    for n_spikes in (0, 5, 15, 30, 60):
        for seed in range(seeds):
            syn = generate_synthetic_lfp(duration_s=60.0, fs=1000.0, regime="clean", seed=300 + seed)
            ref_oracle = fir_lowpass(sos_highpass(syn.signal_clean, 1000.0, cutoff_hz=1.0, order=4), 1000.0, cutoff_hz=80.0)
            rng = np.random.default_rng(400 + n_spikes * 10 + seed)
            noisy = syn.signal_clean.copy()
            if n_spikes > 0:
                pos = rng.integers(2000, 58000, size=n_spikes)
                for p in pos:
                    amp = rng.choice([-1.0, 1.0]) * 20.0
                    noisy[p] += amp
                    if p + 1 < len(noisy):
                        noisy[p + 1] -= 0.5 * amp
            for mname, fn in methods.items():
                est = fn(noisy, 1000.0)
                td = compute_time_domain_metrics(ref_oracle, est, noisy=noisy)
                sp = compute_spectral_preservation_metrics(ref_oracle, est, 1000.0)
                rows.append(
                    {
                        "sweep": "spike_count",
                        "level": float(n_spikes),
                        "method": mname,
                        "seed": seed,
                        "nrmse": td["nrmse"],
                        "lsd_1_80_db": sp["lsd_1_80_db"],
                        "beta_rel_err_pct": sp["beta_rel_err_pct"],
                        "fooof_exponent_err": sp["fooof_exponent_err"],
                        "fooof_periodic_peak_err_hz": sp["fooof_periodic_peak_err_hz"],
                    }
                )
    # 2. Spike amplitude sweep (at 15 spikes)
    for amp_sd in (5.0, 10.0, 20.0, 40.0):
        for seed in range(seeds):
            syn = generate_synthetic_lfp(duration_s=60.0, fs=1000.0, regime="clean", seed=500 + seed)
            ref_oracle = fir_lowpass(sos_highpass(syn.signal_clean, 1000.0, cutoff_hz=1.0, order=4), 1000.0, cutoff_hz=80.0)
            rng = np.random.default_rng(600 + int(amp_sd) * 10 + seed)
            noisy = syn.signal_clean.copy()
            for p in rng.integers(2000, 58000, size=15):
                amp = rng.choice([-1.0, 1.0]) * amp_sd
                noisy[p] += amp
                if p + 1 < len(noisy):
                    noisy[p + 1] -= 0.5 * amp
            for mname, fn in methods.items():
                est = fn(noisy, 1000.0)
                td = compute_time_domain_metrics(ref_oracle, est, noisy=noisy)
                sp = compute_spectral_preservation_metrics(ref_oracle, est, 1000.0)
                rows.append(
                    {
                        "sweep": "spike_amp_sd",
                        "level": float(amp_sd),
                        "method": mname,
                        "seed": seed,
                        "nrmse": td["nrmse"],
                        "lsd_1_80_db": sp["lsd_1_80_db"],
                        "beta_rel_err_pct": sp["beta_rel_err_pct"],
                        "fooof_exponent_err": sp["fooof_exponent_err"],
                        "fooof_periodic_peak_err_hz": sp["fooof_periodic_peak_err_hz"],
                    }
                )
    return pd.DataFrame(rows)


def run_scaling_and_latency() -> pd.DataFrame:
    rows: List[Dict[str, object]] = []
    # Duration scaling (1 channel, 1000 Hz)
    for dur_min in (1, 5, 15, 30, 60):
        n = int(dur_min * 60 * 1000)
        rng = np.random.default_rng(700 + dur_min)
        x = rng.standard_normal(n) + 0.5 * np.sin(2 * np.pi * 20.0 * np.arange(n) / 1000.0)
        x[n // 2] += 25.0
        tracemalloc.start()
        t0 = time.perf_counter()
        preprocess_recording_v3(x, 1000.0, PipelineConfig())
        dt = time.perf_counter() - t0
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        rows.append(
            {
                "mode": "duration_1ch",
                "duration_min": dur_min,
                "n_channels": 1,
                "runtime_s": dt,
                "ms_per_min": 1000.0 * dt / dur_min,
                "peak_ram_mb": peak_bytes / (1024**2),
                "algo_lookahead_ms": 30000.0,
                "beta_gd_ms": 0.0,
            }
        )
    # Channel scaling (1 min per channel, 1000 Hz)
    for n_ch in (1, 4, 8, 16, 32):
        rng = np.random.default_rng(800 + n_ch)
        data = rng.standard_normal((n_ch, 60000))
        tracemalloc.start()
        t0 = time.perf_counter()
        for c in range(n_ch):
            preprocess_recording_v3(data[c], 1000.0, PipelineConfig())
        dt = time.perf_counter() - t0
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        rows.append(
            {
                "mode": "channels_1min",
                "duration_min": 1,
                "n_channels": n_ch,
                "runtime_s": dt,
                "ms_per_min": 1000.0 * dt,
                "peak_ram_mb": peak_bytes / (1024**2),
                "algo_lookahead_ms": 30000.0,
                "beta_gd_ms": 0.0,
            }
        )
    # Strictly causal streaming latency benchmark (1 min, 1 ch, 1000 Hz)
    rng = np.random.default_rng(900)
    x = rng.standard_normal(60000) + np.sin(2 * np.pi * 20.0 * np.arange(60000) / 1000.0)
    tracemalloc.start()
    t0 = time.perf_counter()
    _, _, lat = preprocess_causal_streaming(x, 1000.0)
    dt = time.perf_counter() - t0
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    rows.append(
        {
            "mode": "causal_streaming_1min",
            "duration_min": 1,
            "n_channels": 1,
            "runtime_s": dt,
            "ms_per_min": 1000.0 * dt,
            "peak_ram_mb": peak_bytes / (1024**2),
            "algo_lookahead_ms": lat["algorithmic_lookahead_ms"],
            "beta_gd_ms": lat["beta_group_delay_ms"],
        }
    )
    return pd.DataFrame(rows)


def run_generator_calibration(bod_features_csv: Path, nm_root: Path) -> pd.DataFrame:
    """Compare real Bodleian + nm001029 spectral stats against synthetic generator (Item 6)."""
    real_rows = []
    if bod_features_csv.exists():
        bdf = pd.read_csv(bod_features_csv)
        base = bdf[bdf["state"] == "OFF"] if "state" in bdf.columns else bdf
        for _, r in base.iterrows():
            if np.isfinite(r.get("aperiodic_exponent", np.nan)) and np.isfinite(r.get("beta_rel_power", np.nan)):
                real_rows.append(
                    {
                        "source": "Bodleian_OFF",
                        "chi": float(r["aperiodic_exponent"]),
                        "beta_peak_hz": float(r.get("periodic_beta_peak_freq_hz", np.nan)),
                        "beta_rel": float(r["beta_rel_power"]),
                    }
                )
    if nm_root.exists():
        man = build_nm001029_manifest(nm_root)
        man_s = man[man["run_id"] == "run-01"]
        for _, r in man_s.iterrows():
            orig, _, fs, _ = load_brainvision_pair(Path(r.vhdr_path))
            o1k, f1k = decimate_polyphase(orig, fs, 1000.0)
            o1k = fir_lowpass(sos_highpass(o1k, f1k), f1k)
            f, p = compute_multitaper_psd(o1k, f1k)
            fp = fit_aperiodic_periodic_fooof(f, p)
            den = float(np.trapezoid(p[(f >= 1) & (f <= 80)], f[(f >= 1) & (f <= 80)])) + 1e-12
            brel = float(np.trapezoid(p[(f >= 13) & (f <= 30)], f[(f >= 13) & (f <= 30)])) / den
            real_rows.append(
                {
                    "source": "nm001029_orig",
                    "chi": float(fp["aperiodic_exponent"]),
                    "beta_peak_hz": float(fp["periodic_beta_peak_freq_hz"]),
                    "beta_rel": brel,
                }
            )
    rng = np.random.default_rng(1234)
    syn_rows = []
    for s in range(40):
        chi = float(rng.uniform(1.1, 2.2))
        fb = float(rng.uniform(16.0, 26.0))
        bsnr = float(rng.uniform(0.4, 1.2))
        syn = generate_synthetic_lfp(duration_s=60.0, fs=1000.0, exponent=chi, beta_freq_hz=fb, beta_snr=bsnr, regime="clean", seed=1200 + s)
        y = fir_lowpass(sos_highpass(syn.signal_clean, 1000.0), 1000.0)
        f, p = compute_multitaper_psd(y, 1000.0)
        fp = fit_aperiodic_periodic_fooof(f, p)
        den = float(np.trapezoid(p[(f >= 1) & (f <= 80)], f[(f >= 1) & (f <= 80)])) + 1e-12
        brel = float(np.trapezoid(p[(f >= 13) & (f <= 30)], f[(f >= 13) & (f <= 30)])) / den
        syn_rows.append(
            {
                "source": "Synthetic",
                "chi": float(fp["aperiodic_exponent"]),
                "beta_peak_hz": float(fp["periodic_beta_peak_freq_hz"]),
                "beta_rel": brel,
            }
        )
    df = pd.DataFrame(real_rows + syn_rows)
    return df


def _df_to_md(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(str(c) for c in cols) + " |", "| " + " | ".join("---" for _ in cols) + " |"]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(str(row[c]) for c in cols) + " |")
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=Path("results/ojsp_phase2/ablation_scaling"))
    p.add_argument("--bod-csv", type=Path, default=Path("results/bodleian_v3/v3_record_features.csv"))
    p.add_argument("--nm-root", type=Path, default=Path("/Users/brunofaustino/Documents/DBS-MED/Consolidated/nm001029"))
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    print("Running ablation study...")
    df_abl = run_ablation(seeds=12)
    sum_abl = df_abl.groupby(["regime", "variant"]).median(numeric_only=True).drop(columns=["seed"]).reset_index()
    df_abl.to_csv(args.out / "ablation_raw.csv", index=False)
    sum_abl.to_csv(args.out / "ablation_summary.csv", index=False)

    print("Running sensitivity analysis...")
    df_sen = run_sensitivity(seeds=8)
    sum_sen = df_sen.groupby(["param", "value"]).median(numeric_only=True).drop(columns=["seed"]).reset_index()
    df_sen.to_csv(args.out / "sensitivity_raw.csv", index=False)
    sum_sen.to_csv(args.out / "sensitivity_summary.csv", index=False)

    print("Running critical SNR / spike-density sweep...")
    df_sw = run_snr_density_sweep(seeds=8)
    sum_sw = df_sw.groupby(["sweep", "level", "method"]).median(numeric_only=True).drop(columns=["seed"]).reset_index()
    df_sw.to_csv(args.out / "snr_density_sweep_raw.csv", index=False)
    sum_sw.to_csv(args.out / "snr_density_sweep_summary.csv", index=False)

    print("Running scaling, memory & causal latency benchmark...")
    df_sc = run_scaling_and_latency()
    df_sc.to_csv(args.out / "scaling_and_latency.csv", index=False)

    print("Running synthetic generator calibration check...")
    df_cal = run_generator_calibration(args.bod_csv, args.nm_root)
    df_cal.to_csv(args.out / "generator_calibration_raw.csv", index=False)
    cal_sum = df_cal.groupby("source").agg(["count", "median", "std"]).round(3)

    # KS comparison between Synthetic and Bodleian_OFF (if present)
    ks_lines = []
    if "Bodleian_OFF" in df_cal["source"].values:
        b = df_cal[df_cal["source"] == "Bodleian_OFF"]
        s = df_cal[df_cal["source"] == "Synthetic"]
        for col in ("chi", "beta_peak_hz", "beta_rel"):
            bv = b[col].dropna().to_numpy()
            sv = s[col].dropna().to_numpy()
            ks = stats.ks_2samp(bv, sv)
            ks_lines.append(f"- `{col}`: Bodleian median={np.median(bv):.3f} vs Synthetic median={np.median(sv):.3f} (KS D={ks.statistic:.3f}, p={ks.pvalue:.3f})")

    report = [
        "# Ablation, Sensitivity, SNR Sweep, Scaling & Calibration Report (Phase 2)\n",
        f"- Total wall time: **{time.perf_counter() - t0:.1f} s**\n",
        "\n## 1. Ablation Study (Median across 12 seeds)\n",
        _df_to_md(sum_abl.round(4)),
        "\n\n## 2. Hyperparameter Sensitivity (spikes_drift, 8 seeds)\n",
        _df_to_md(sum_sen.round(4)),
        "\n\n## 3. Critical Spike Density & Amplitude Sweep (8 seeds)\n",
        _df_to_md(sum_sw.round(4)),
        "\n\n## 4. Computational Scaling, Peak RAM & Causal Streaming Latency\n",
        _df_to_md(df_sc.round(3)),
        "\n\n## 5. Synthetic Generator Calibration vs Real Data\n",
        "\n".join(ks_lines) if ks_lines else "No Bodleian CSV found.",
        "\n",
    ]
    (args.out / "ablation_scaling_report.md").write_text("\n".join(report), encoding="utf-8")
    print(f"Saved all ablation/scaling outputs to {args.out} ({time.perf_counter() - t0:.1f}s)")


if __name__ == "__main__":
    main()
