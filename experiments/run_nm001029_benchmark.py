"""Phase 2: Comprehensive head-to-head benchmark on real NEMAR nm001029 (45 recordings).

Evaluates 12 single-channel methods across 3 protocols:
- Protocol A: Pure real DBS agar-phantom artifact (22 kHz native, 10-50 s active,
  0-10 s and 50-60 s clean margins) on all 45 recordings (5 subjects x 3 sessions x 3 runs).
- Protocol B: Real DBS phantom + Bodleian-calibrated mixed contamination
  (impulsive spikes, DC step, slow drift, 50 Hz line noise) on all 45 recordings.
- Protocol C: Sampling-rate / aliasing sweep (500, 1000, 2048, 4096, 22000 Hz)
  on 15 stratified recordings (5 subjects x 3 sessions x run-01).

Outputs saved to ``results/ojsp_phase2/nm001029/``.
"""

from __future__ import annotations

import argparse
import time
import warnings
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from scipy import stats

from lfplocal.filters import decimate_polyphase, fir_lowpass, sos_highpass
from lfplocal.inference import benjamini_hochberg
from lfplocal.io import build_nm001029_manifest, load_brainvision_pair
from lfplocal.metrics import (
    compute_spectral_preservation_metrics,
    compute_time_domain_metrics,
)
from lfplocal.synthetic import run_cleaning_method

warnings.filterwarnings("ignore", category=UserWarning)

METHODS_ALL = [
    "v3_smarta_native",
    "smarta_only_lp",
    "v3_parrm_native",
    "parrm_only_lp",
    "template_sub_lp",
    "ssa_only_lp",
    "adaptive_comb_lp",
    "v3_ar_cleanline",
    "swt_bayes",
    "wavelet_bayes",
    "hampel_cleanline",
    "vmd_denoise",
    "v3_causal_streaming",
]

METHODS_RATE = [
    "v3_smarta_native",
    "smarta_only_lp",
    "v3_parrm_native",
    "ssa_only_lp",
    "v3_ar_cleanline",
]


def cliffs_delta(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    x = x[np.isfinite(x)]
    y = y[np.isfinite(y)]
    if len(x) == 0 or len(y) == 0:
        return float("nan")
    diff = x[:, None] - y[None, :]
    return float((np.sum(diff > 0) - np.sum(diff < 0)) / (len(x) * len(y)))


def inject_mixed_artifacts(
    stim_native: np.ndarray,
    orig_native: np.ndarray,
    fs: float,
    seed: int,
) -> np.ndarray:
    """Inject Bodleian-calibrated realistic artifacts onto real DBS recording."""
    rng = np.random.default_rng(seed)
    n = len(stim_native)
    t = np.arange(n, dtype=float) / fs
    sd_ref = float(np.std(orig_native)) + 1e-12
    out = stim_native.copy()

    # Slow drift + 50 Hz line noise across recording.
    out += 1.5 * sd_ref * (t / max(t[-1], 1.0)) + 0.8 * sd_ref * np.sin(2.0 * np.pi * 0.08 * t)
    out += 2.5 * sd_ref * np.sin(2.0 * np.pi * 50.0 * t + rng.uniform(0, 2 * np.pi))

    # 12 sharp impulsive transients (15-30 SD of clean LFP, duration ~1 ms) inside 12-48 s.
    spike_pos = rng.integers(int(12 * fs), int(48 * fs), size=12)
    half_w = max(1, int(round(0.0005 * fs)))
    for p in spike_pos:
        amp = rng.choice([-1.0, 1.0]) * rng.uniform(15.0, 30.0) * sd_ref
        out[max(0, p - half_w) : min(n, p + half_w)] += amp

    # Localized 1.5 s DC step (+8 SD) inside 25-26.5 s.
    out[int(25.0 * fs) : min(n, int(26.5 * fs))] += 8.0 * sd_ref
    return out


def eval_one(
    ref_1k: np.ndarray,
    noisy_1k: np.ndarray,
    est_1k: np.ndarray,
    fs_1k: float,
    elapsed_s: float,
    include_irasa: bool = False,
) -> Dict[str, float]:
    mlen = min(len(ref_1k), len(est_1k), len(noisy_1k))
    stim_mask = np.zeros(mlen, dtype=bool)
    stim_mask[int(11 * fs_1k) : min(mlen, int(49 * fs_1k))] = True
    clean_mask = np.zeros(mlen, dtype=bool)
    clean_mask[int(1 * fs_1k) : int(9 * fs_1k)] = True
    clean_mask[int(51 * fs_1k) : min(mlen, int(59 * fs_1k))] = True

    td_st = compute_time_domain_metrics(ref_1k[:mlen], est_1k[:mlen], noisy=noisy_1k[:mlen], mask=stim_mask)
    td_cl = compute_time_domain_metrics(ref_1k[:mlen], est_1k[:mlen], mask=clean_mask)
    sp = compute_spectral_preservation_metrics(
        ref_1k[:mlen][stim_mask], est_1k[:mlen][stim_mask], fs_1k, include_irasa=include_irasa
    )
    row = {
        "nrmse_stim": td_st["nrmse"],
        "rmse_stim": td_st["rmse"],
        "mae_stim": td_st["mae"],
        "corr_stim": td_st["pearson_r"],
        "delta_snr_db": td_st["delta_snr_db"],
        "amp_dist_pct": td_st["amp_distortion_pct"],
        "nrmse_clean": td_cl["nrmse"],
        "corr_clean": td_cl["pearson_r"],
        "runtime_s": elapsed_s,
    }
    row.update(sp)
    return row


def summarize_protocol(df: pd.DataFrame) -> pd.DataFrame:
    cols = [
        "nrmse_stim",
        "rmse_stim",
        "mae_stim",
        "corr_stim",
        "delta_snr_db",
        "lsd_1_80_db",
        "delta_rel_err_pct",
        "beta_rel_err_pct",
        "gamma_rel_err_pct",
        "fooof_exponent_err",
        "fooof_periodic_peak_err_hz",
        "nrmse_clean",
        "runtime_s",
    ]
    if "irasa_exponent_err" in df.columns:
        cols.extend(["irasa_exponent_err", "irasa_peak_err_hz"])
    grp = df.groupby("method")[cols].median().reset_index()
    grp = grp.sort_values("nrmse_stim").reset_index(drop=True)
    return grp


def paired_stats_vs_ref(df: pd.DataFrame, ref_method: str, metric: str = "nrmse_stim") -> pd.DataFrame:
    piv = df.pivot(index="record_id", columns="method", values=metric)
    if ref_method not in piv.columns:
        return pd.DataFrame()
    ref_vals = piv[ref_method].to_numpy(dtype=float)
    rows = []
    for m in piv.columns:
        if m == ref_method:
            continue
        vals = piv[m].to_numpy(dtype=float)
        diff = vals - ref_vals
        finite = np.isfinite(diff)
        if np.sum(finite) < 5 or np.allclose(diff[finite], 0.0):
            p = 1.0
        else:
            p = float(stats.wilcoxon(vals[finite], ref_vals[finite]).pvalue)
        cd = cliffs_delta(vals[finite], ref_vals[finite])
        rows.append(
            {
                "comparator": m,
                "ref_method": ref_method,
                "metric": metric,
                "median_diff": float(np.median(diff[finite])),
                "cliffs_delta": cd,
                "p_wilcoxon": p,
            }
        )
    out = pd.DataFrame(rows)
    if not out.empty:
        out["q_bh_fdr"] = benjamini_hochberg(out["p_wilcoxon"].to_numpy(dtype=float))
    return out.sort_values("p_wilcoxon").reset_index(drop=True)


def _df_to_md(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(str(c) for c in cols) + " |", "| " + " | ".join("---" for _ in cols) + " |"]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(str(row[c]) for c in cols) + " |")
    return "\n".join(lines)


def run(raw_root: Path, out_dir: Path, limit: int | None = None) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    man = build_nm001029_manifest(raw_root)
    if limit is not None:
        man = man.iloc[:limit].copy()

    rows_a: List[Dict[str, object]] = []
    rows_b: List[Dict[str, object]] = []
    t_start = time.perf_counter()

    for i, row in man.iterrows():
        orig, stim, fs, _ = load_brainvision_pair(Path(row.vhdr_path))
        orig_1k, fs_1k = decimate_polyphase(orig, fs, 1000.0)
        ref_1k = fir_lowpass(sos_highpass(orig_1k, fs_1k), fs_1k)
        stim_1k, _ = decimate_polyphase(stim, fs, 1000.0)

        mixed_native = inject_mixed_artifacts(stim, orig, fs, seed=1000 + i)
        mixed_1k, _ = decimate_polyphase(mixed_native, fs, 1000.0)

        include_irasa = (row.run_id == "run-01")  # IRASA on 15 stratified runs for speed

        for m in METHODS_ALL:
            t0 = time.perf_counter()
            est_a, _, _ = run_cleaning_method(stim, fs, m)
            dt_a = time.perf_counter() - t0
            res_a = eval_one(ref_1k, stim_1k, est_a, fs_1k, dt_a, include_irasa=include_irasa)
            res_a.update(
                {
                    "record_id": row.record_id,
                    "subject_id": row.subject_id,
                    "session_id": row.session_id,
                    "run_id": row.run_id,
                    "method": m,
                }
            )
            rows_a.append(res_a)

            t0 = time.perf_counter()
            est_b, _, _ = run_cleaning_method(mixed_native, fs, m)
            dt_b = time.perf_counter() - t0
            res_b = eval_one(ref_1k, mixed_1k, est_b, fs_1k, dt_b, include_irasa=include_irasa)
            res_b.update(
                {
                    "record_id": row.record_id,
                    "subject_id": row.subject_id,
                    "session_id": row.session_id,
                    "run_id": row.run_id,
                    "method": m,
                }
            )
            rows_b.append(res_b)

        if (i + 1) % 9 == 0 or (i + 1) == len(man):
            print(f"[Protocols A+B] {i + 1}/{len(man)} recordings done ({time.perf_counter() - t_start:.1f}s)")

    df_a = pd.DataFrame(rows_a)
    df_b = pd.DataFrame(rows_b)
    sum_a = summarize_protocol(df_a)
    sum_b = summarize_protocol(df_b)
    stats_a = paired_stats_vs_ref(df_a, "v3_smarta_native", "nrmse_stim")
    stats_b = paired_stats_vs_ref(df_b, "v3_smarta_native", "nrmse_stim")

    df_a.to_csv(out_dir / "protocol_a_raw.csv", index=False)
    df_b.to_csv(out_dir / "protocol_b_raw.csv", index=False)
    sum_a.to_csv(out_dir / "protocol_a_summary.csv", index=False)
    sum_b.to_csv(out_dir / "protocol_b_summary.csv", index=False)
    stats_a.to_csv(out_dir / "protocol_a_stats_vs_smarta.csv", index=False)
    stats_b.to_csv(out_dir / "protocol_b_stats_vs_smarta.csv", index=False)

    # Protocol C: sampling-rate / aliasing sweep (15 stratified recordings).
    man_c = man[man["run_id"] == "run-01"].reset_index(drop=True)
    rows_c: List[Dict[str, object]] = []
    for i, row in man_c.iterrows():
        orig, stim, fs_nat, _ = load_brainvision_pair(Path(row.vhdr_path))
        orig_1k, fs_1k = decimate_polyphase(orig, fs_nat, 1000.0)
        ref_1k = fir_lowpass(sos_highpass(orig_1k, fs_1k), fs_1k)
        for fs_test in (500.0, 1000.0, 2048.0, 4096.0, 22000.0):
            if fs_test >= 21000.0:
                stim_in, fs_in = stim, fs_nat
            else:
                stim_in, fs_in = decimate_polyphase(stim, fs_nat, fs_test)
            stim_in_1k, _ = decimate_polyphase(stim_in, fs_in, 1000.0)
            for m in METHODS_RATE:
                t0 = time.perf_counter()
                est, _, _ = run_cleaning_method(stim_in, fs_in, m)
                dt = time.perf_counter() - t0
                res_c = eval_one(ref_1k, stim_in_1k, est, fs_1k, dt, include_irasa=False)
                res_c.update(
                    {
                        "record_id": row.record_id,
                        "subject_id": row.subject_id,
                        "session_id": row.session_id,
                        "fs_input_hz": fs_test,
                        "method": m,
                    }
                )
                rows_c.append(res_c)
        if (i + 1) % 5 == 0 or (i + 1) == len(man_c):
            print(f"[Protocol C] {i + 1}/{len(man_c)} recordings done ({time.perf_counter() - t_start:.1f}s)")

    df_c = pd.DataFrame(rows_c)
    sum_c = (
        df_c.groupby(["fs_input_hz", "method"])[
            ["nrmse_stim", "corr_stim", "delta_snr_db", "lsd_1_80_db", "beta_rel_err_pct", "gamma_rel_err_pct"]
        ]
        .median()
        .reset_index()
    )
    df_c.to_csv(out_dir / "protocol_c_aliasing_raw.csv", index=False)
    sum_c.to_csv(out_dir / "protocol_c_aliasing_summary.csv", index=False)

    # Write concise markdown report.
    report = [
        "# NEMAR nm001029 Semi-Synthetic Real-LFP Benchmark Report (Phase 2)\n",
        f"- Recordings: **{len(man)}** (5 subjects x 3 sessions x 3 runs, 22 kHz native)\n",
        f"- Total wall time: **{time.perf_counter() - t_start:.1f} s**\n",
        "\n## Protocol A: Pure Real DBS Agar-Phantom Artifact (Median across 45 recordings)\n",
        _df_to_md(sum_a.round(4)),
        "\n\n## Protocol B: Real DBS + Mixed Artifacts (Spikes, DC Step, Drift, 50 Hz Line)\n",
        _df_to_md(sum_b.round(4)),
        "\n\n## Protocol C: Sampling-Rate / Aliasing Sweep (15 Stratified Recordings)\n",
        _df_to_md(sum_c.round(4)),
        "\n",
    ]
    (out_dir / "nm001029_report.md").write_text("\n".join(report), encoding="utf-8")
    print(f"\nSaved all nm001029 benchmark outputs to {out_dir}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--raw-root", type=Path, default=Path("/Users/brunofaustino/Documents/DBS-MED/Consolidated/nm001029"))
    p.add_argument("--out", type=Path, default=Path("results/ojsp_phase2/nm001029"))
    p.add_argument("--limit", type=int, default=None)
    args = p.parse_args()
    run(args.raw_root, args.out, limit=args.limit)
