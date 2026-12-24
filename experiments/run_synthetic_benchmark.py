#!/usr/bin/env python3
"""Run ground-truth synthetic STN-LFP benchmark comparing lfplocal v3 vs literature baselines.

Outputs:
- analysis_outputs/ojsp_v3/synthetic_benchmark/preprocessing_benchmark_raw.csv
- analysis_outputs/ojsp_v3/synthetic_benchmark/preprocessing_benchmark_summary.csv
- analysis_outputs/ojsp_v3/synthetic_benchmark/spectral_1f_stress_raw.csv
- analysis_outputs/ojsp_v3/synthetic_benchmark/spectral_1f_stress_summary.csv
- analysis_outputs/ojsp_v3/synthetic_benchmark/benchmark_report.md
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy import signal

from lfplocal.filters import decimate_polyphase, fir_lowpass, sos_highpass
from lfplocal.spectral import (
    compute_multitaper_psd,
    decompose_irasa,
    fit_aperiodic_periodic_fooof,
    parabolic_peak_frequency,
)
from lfplocal.synthetic import (
    _eval_window_metrics,
    generate_synthetic_lfp,
    run_cleaning_method,
)


COMMON_METHODS = [
    "v3_ar_cleanline",
    "v3_masked_cleanline",
    "v3_ola50_cleanline",
    "v3_notch_linear",
    "cbeb_v2_chunk",
    "whole_fir_v2",
    "whole_sos_iir",
    "hampel_cleanline",
    "wavelet_bayes",
]

DBS_EXTRA_METHODS = [
    "v3_parrm_native",
    "parrm_only_lp",
    "template_sub_lp",
]


def _ideal_ground_truth(clean_native: np.ndarray, fs_native: float) -> Tuple[Dict[str, float], List[Dict[str, float]]]:
    """Evaluate clean physiological LFP (1-80 Hz ideal SOS/FIR reference) on its 3 x 60 s windows."""
    x_dec, fs = decimate_polyphase(clean_native, fs_native, 1000.0)
    x_ref = fir_lowpass(sos_highpass(x_dec - np.mean(x_dec), fs, 1.0, 4), fs, 80.0)
    clen = int(60.0 * fs)
    win_metrics = []
    for w in range(3):
        seg = x_ref[w * clen : (w + 1) * clen]
        win_metrics.append(_eval_window_metrics(seg, fs, artifact_mask=None, use_multitaper=True))
    return win_metrics[1], win_metrics


def run_preprocessing_benchmark(n_seeds: int = 12) -> pd.DataFrame:
    rows: List[Dict[str, float | str | int]] = []
    regimes = [
        ("clean", 1000.0),
        ("spikes_drift", 1000.0),
        ("line_emg", 1000.0),
        ("dbs_130hz", 2048.0),
    ]

    for regime, fs_native in regimes:
        methods = COMMON_METHODS + (DBS_EXTRA_METHODS if regime == "dbs_130hz" else [])
        print(f"[Benchmark] Regime={regime} (fs={fs_native} Hz), {len(methods)} methods x {n_seeds} seeds", flush=True)
        for seed in range(n_seeds):
            # Vary true beta peak & exponent slightly across trials for realism.
            rng = np.random.default_rng(1000 + seed)
            true_fbeta = float(rng.uniform(16.5, 25.5))
            true_exp = float(rng.uniform(1.3, 2.2))

            syn = generate_synthetic_lfp(
                duration_s=180.0,
                fs=fs_native,
                exponent=true_exp,
                beta_freq_hz=true_fbeta,
                beta_snr=0.80,
                pac_strength=0.45,
                regime=regime,  # type: ignore[arg-type]
                seed=200 + seed,
            )
            gt_inj, gt_wins = _ideal_ground_truth(syn.signal_clean, fs_native)
            # Also get clean-signal output for each method to measure exact distant leakage!
            for method in methods:
                t0 = time.perf_counter()
                y_noisy, fs_out, mask_n = run_cleaning_method(syn.signal_noisy, fs_native, method)
                elapsed_ms = (time.perf_counter() - t0) * 1000.0

                # Evaluate on the 3 fixed 60 s windows (window 1 = injected, 0 & 2 = uncontaminated).
                clen = int(60.0 * fs_out)
                use_mask = method == "v3_masked_cleanline"
                use_mt = method.startswith("v3_") or method in ("hampel_cleanline", "wavelet_bayes")

                m_wins = []
                for w in range(3):
                    seg = y_noisy[w * clen : (w + 1) * clen]
                    m_w = mask_n[w * clen : (w + 1) * clen] if (use_mask and mask_n is not None) else None
                    m_wins.append(_eval_window_metrics(seg, fs_out, artifact_mask=m_w, use_multitaper=use_mt))

                # Distant leakage: evaluate strictly on clean vs mid-record-only perturbation for spikes_drift.
                distant_leak = float(
                    0.5 * (abs(m_wins[0]["beta_rel"] - gt_wins[0]["beta_rel"]) + abs(m_wins[2]["beta_rel"] - gt_wins[2]["beta_rel"]))
                )
                # Relative percentage errors on injected window (or chunk 1 for clean).
                inj = m_wins[1]
                delta_pct_err = abs(inj["delta_rel"] - gt_inj["delta_rel"]) / (gt_inj["delta_rel"] + 1e-12) * 100.0
                beta_pct_err = abs(inj["beta_rel"] - gt_inj["beta_rel"]) / (gt_inj["beta_rel"] + 1e-12) * 100.0
                gamma_pct_err = abs(inj["gamma_rel"] - gt_inj["gamma_rel"]) / (gt_inj["gamma_rel"] + 1e-12) * 100.0
                peak_err_hz = abs(inj["periodic_peak_freq_hz"] - true_fbeta) if method.startswith("v3_") else abs(inj["peak_freq_hz"] - true_fbeta)
                pac_err_z = abs(inj["pac_mi_z"] - gt_inj["pac_mi_z"])
                exp_err = abs(inj["aperiodic_exponent"] - true_exp)

                # Clean-chunk (0 & 2) delta/beta/gamma errors too
                clean_delta_err = 0.5 * (
                    abs(m_wins[0]["delta_rel"] - gt_wins[0]["delta_rel"]) / (gt_wins[0]["delta_rel"] + 1e-12)
                    + abs(m_wins[2]["delta_rel"] - gt_wins[2]["delta_rel"]) / (gt_wins[2]["delta_rel"] + 1e-12)
                ) * 100.0
                clean_beta_err = 0.5 * (
                    abs(m_wins[0]["beta_rel"] - gt_wins[0]["beta_rel"]) / (gt_wins[0]["beta_rel"] + 1e-12)
                    + abs(m_wins[2]["beta_rel"] - gt_wins[2]["beta_rel"]) / (gt_wins[2]["beta_rel"] + 1e-12)
                ) * 100.0

                rows.append(
                    {
                        "regime": regime,
                        "method": method,
                        "seed": seed,
                        "delta_pct_err_inj": delta_pct_err,
                        "beta_pct_err_inj": beta_pct_err,
                        "gamma_pct_err_inj": gamma_pct_err,
                        "peak_err_hz_inj": peak_err_hz,
                        "exp_err_inj": exp_err,
                        "pac_err_z_inj": pac_err_z,
                        "clean_delta_pct_err": clean_delta_err,
                        "clean_beta_pct_err": clean_beta_err,
                        "distant_beta_abs_err": distant_leak,
                        "runtime_ms_per_min": elapsed_ms / 3.0,
                    }
                )
    return pd.DataFrame(rows)


def run_spectral_1f_stress(n_seeds: int = 15) -> pd.DataFrame:
    """Test 1/f slope bias on beta peak recovery: raw Welch vs Multitaper vs FOOOF vs IRASA."""
    rows = []
    exponents = [0.8, 1.5, 2.2, 3.0]
    true_fbeta = 21.3
    print(f"[Spectral 1/f Stress] {len(exponents)} exponents x {n_seeds} seeds", flush=True)
    for exp in exponents:
        for seed in range(n_seeds):
            syn = generate_synthetic_lfp(
                duration_s=60.0,
                fs=1000.0,
                exponent=exp,
                beta_freq_hz=true_fbeta,
                beta_bw_hz=3.5,
                beta_snr=0.55,  # moderate SNR where 1/f tilt pulls raw peaks down
                pac_strength=0.0,
                regime="clean",
                seed=500 + seed,
            )
            x = fir_lowpass(sos_highpass(syn.signal_clean, 1000.0, 1.0, 4), 1000.0, 80.0)
            # 1. Raw Welch argmax (0.5 Hz quantized - legacy CBEB v2)
            fw, pw = signal.welch(x, fs=1000.0, nperseg=2000)
            bm = (fw >= 13.0) & (fw <= 30.0)
            f_welch_raw = float(fw[bm][int(np.argmax(pw[bm]))])
            # 2. Multitaper parabolic
            fm, pm = compute_multitaper_psd(x, 1000.0)
            f_mt_para, _, _ = parabolic_peak_frequency(fm, pm, 13.0, 30.0)
            # 3. FOOOF/specparam periodic peak
            fp = fit_aperiodic_periodic_fooof(fm, pm)
            # 4. IRASA oscillatory peak
            ir = decompose_irasa(x, 1000.0)

            for est_name, f_est, exp_est in [
                ("welch_argmax_0p5hz", f_welch_raw, np.nan),
                ("multitaper_parabolic", f_mt_para, np.nan),
                ("fooof_periodic", float(fp["periodic_beta_peak_freq_hz"]), float(fp["aperiodic_exponent"])),
                ("irasa_oscillatory", float(ir["irasa_beta_peak_freq_hz"]), float(ir["irasa_exponent"])),
            ]:
                rows.append(
                    {
                        "true_exponent": exp,
                        "true_beta_freq_hz": true_fbeta,
                        "estimator": est_name,
                        "seed": seed,
                        "est_beta_freq_hz": f_est,
                        "bias_hz": f_est - true_fbeta,
                        "abs_err_hz": abs(f_est - true_fbeta),
                        "est_exponent": exp_est,
                        "exp_abs_err": abs(exp_est - exp) if np.isfinite(exp_est) else np.nan,
                    }
                )
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=12)
    parser.add_argument("--out", type=Path, default=Path("analysis_outputs/ojsp_v3/synthetic_benchmark"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    df_pre = run_preprocessing_benchmark(n_seeds=args.seeds)
    df_pre.to_csv(args.out / "preprocessing_benchmark_raw.csv", index=False)

    summary_pre = (
        df_pre.groupby(["regime", "method"], as_index=False)
        .agg(
            delta_err_med=("delta_pct_err_inj", "median"),
            beta_err_med=("beta_pct_err_inj", "median"),
            gamma_err_med=("gamma_pct_err_inj", "median"),
            peak_err_hz_med=("peak_err_hz_inj", "median"),
            pac_err_z_med=("pac_err_z_inj", "median"),
            clean_delta_err_med=("clean_delta_pct_err", "median"),
            clean_beta_err_med=("clean_beta_pct_err", "median"),
            runtime_ms_min=("runtime_ms_per_min", "median"),
        )
        .sort_values(["regime", "beta_err_med"])
    )
    summary_pre.to_csv(args.out / "preprocessing_benchmark_summary.csv", index=False)

    df_1f = run_spectral_1f_stress(n_seeds=max(15, args.seeds))
    df_1f.to_csv(args.out / "spectral_1f_stress_raw.csv", index=False)
    summary_1f = (
        df_1f.groupby(["true_exponent", "estimator"], as_index=False)
        .agg(
            bias_hz_med=("bias_hz", "median"),
            abs_err_hz_med=("abs_err_hz", "median"),
            abs_err_hz_p90=("abs_err_hz", lambda s: float(np.quantile(s, 0.9))),
            exp_abs_err_med=("exp_abs_err", "median"),
        )
    )
    summary_1f.to_csv(args.out / "spectral_1f_stress_summary.csv", index=False)

    def _df_md(d: pd.DataFrame) -> str:
        cols = list(d.columns)
        lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join(["---"] * len(cols)) + " |"]
        for _, r in d.iterrows():
            lines.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
        return "\n".join(lines)

    md_lines = [
        "# Synthetic Ground-Truth STN-LFP Benchmark Report\n",
        f"Seeds per regime: {args.seeds}\n",
        "## 1. Preprocessing Comparison (Median Errors vs Ground Truth)\n",
        _df_md(summary_pre.round(3)),
        "\n\n## 2. 1/f Slope Stress Test on Beta Peak Frequency (True f_beta = 21.3 Hz)\n",
        _df_md(summary_1f.round(3)),
    ]
    (args.out / "benchmark_report.md").write_text("\n".join(md_lines))
    print("\n=== PREPROCESSING SUMMARY ===")
    print(summary_pre.round(2).to_string(index=False))
    print("\n=== 1/f STRESS SUMMARY ===")
    print(summary_1f.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
