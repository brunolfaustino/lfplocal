#!/usr/bin/env python3
"""Full v3 empirical pipeline and hierarchical inference on the Bodleian/BNDU STN-LFP dataset.

Runs:
1. v3 localized preprocessing across all 112 recordings (Med OFF/ON + DBS OFF/ON)
   with Multitaper PSD, sub-bin parabolic peaks, FOOOF 1/f decomposition,
   IRASA cross-check, low/high-beta sub-bands, and edge-trimmed PAC (full beta
   and Aru-valid low-beta).
2. Native-rate PARRM ablation on all 26 real DBS-ON channels (2048/4096 Hz) to
   test for subharmonic/aliasing leakage of 130 Hz DBS pulses into 1-80 Hz.
3. Pharmacokinetic / temporal trajectory analysis of the 24-min Medication ON
   recordings vs 3-min OFF baseline (addressing the duration-matching sensitivity).
4. Full hierarchical inference:
   - Within-Med (n=29 hemispheres, N=16 real subjects): BCa CI, paired sign-flip
     perm, cluster-level sign-flip perm, 16-subject cluster bootstrap CI, and LMM.
   - Within-DBS (n=26 channels): BCa CI, sign-flip perm, and k=1..4 cluster bootstrap.
   - Between-cohort contrasts (Med delta vs DBS delta) + cluster bootstrap.
   - 9-level quality-retention multiverse (100% -> 60%) using harmonic-excluded SNR.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from scipy import stats

from lfplocal.inference import (
    bca_ci_between_median_diff,
    bca_ci_median,
    benjamini_hochberg,
    cluster_percentile_ci_between,
    cluster_percentile_ci_median,
    fit_lmm_subject_delta,
    permutation_between_median_diff,
    permutation_cluster_sign_flip,
    permutation_paired_sign_flip,
    random_cluster_assignment,
)
from lfplocal.io import (
    build_bodleian_manifest,
    compute_quality_metrics,
    load_record_from_row,
)
from lfplocal.pac import compute_pac_zscore
from lfplocal.pipeline import PipelineConfig, preprocess_recording_v3
from lfplocal.spectral import extract_spectral_biomarkers


# Primary inferential biomarker family (v3 expanded with 1/f periodic/aperiodic & sub-bands).
PRIMARY_METRICS = [
    "delta_rel_power",
    "theta_rel_power",
    "alpha_rel_power",
    "beta_rel_power",
    "low_beta_rel_power",
    "high_beta_rel_power",
    "gamma_rel_power",
    "beta_peak_freq_hz",
    "beta_peak_rel_power",
    "aperiodic_exponent",
    "periodic_beta_power",
    "periodic_low_beta_power",
    "periodic_high_beta_power",
    "periodic_beta_peak_freq_hz",
    "irasa_exponent",
    "irasa_beta_peak_freq_hz",
    "pac_beta_gamma_z",
    "pac_lowbeta_gamma_z",
]

# Metrics reported as absolute delta (not % change) because zero-centered or natural physical units.
ABS_SCALE_METRICS = {
    "beta_peak_freq_hz",
    "periodic_beta_peak_freq_hz",
    "irasa_beta_peak_freq_hz",
    "aperiodic_exponent",
    "irasa_exponent",
    "pac_beta_gamma_z",
    "pac_lowbeta_gamma_z",
}

# Core 8-metric family matching CBEB v2 for direct v2-vs-v3 comparability.
CBEB_FAMILY = [
    "delta_rel_power",
    "theta_rel_power",
    "alpha_rel_power",
    "beta_rel_power",
    "gamma_rel_power",
    "beta_peak_freq_hz",
    "beta_peak_rel_power",
    "pac_beta_gamma_z",
]

# New 1/f periodic/aperiodic + sub-band family (OJSP extension).
OJSP_NEW_FAMILY = [
    "aperiodic_exponent",
    "periodic_beta_power",
    "periodic_low_beta_power",
    "periodic_high_beta_power",
    "periodic_beta_peak_freq_hz",
    "low_beta_rel_power",
    "high_beta_rel_power",
    "pac_lowbeta_gamma_z",
]


def _df_md(d: pd.DataFrame) -> str:
    cols = list(d.columns)
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join(["---"] * len(cols)) + " |"]
    for _, r in d.iterrows():
        lines.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    return "\n".join(lines)


def run_v3_extraction(raw_root: Path, out_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    manifest = build_bodleian_manifest(raw_root)
    cfg = PipelineConfig(
        target_fs_hz=1000.0,
        chunk_sec=60.0,
        overlap=0.0,
        hp_hz=1.0,
        hp_order=4,
        lp_hz=80.0,
        lp_taps=501,
        line_method="cleanline",
        line_freqs_hz=(50.0,),
        repair_method="ar",
        use_parrm_native=False,
    )
    cfg_parrm = PipelineConfig(
        target_fs_hz=1000.0,
        chunk_sec=60.0,
        overlap=0.0,
        hp_hz=1.0,
        hp_order=4,
        lp_hz=80.0,
        lp_taps=501,
        line_method="cleanline",
        line_freqs_hz=(50.0,),
        repair_method="ar",
        use_parrm_native=True,
        parrm_nominal_freq_hz=130.0,
    )

    chunk_rows: List[Dict] = []
    quality_rows: List[Dict] = []
    parrm_rows: List[Dict] = []

    t_start = time.perf_counter()
    for idx, row in enumerate(manifest.itertuples(index=False), start=1):
        raw_native, fs_native = load_record_from_row(row)
        raw_native = raw_native[np.isfinite(raw_native)]
        recon, fs, chunk_results, raw_dec = preprocess_recording_v3(raw_native, fs_native, cfg)

        q = compute_quality_metrics(raw_dec, recon, fs)
        quality_rows.append(
            {
                "record_id": row.record_id,
                "pair_key": row.pair_key,
                "subject_id": row.subject_id,
                "cohort": row.cohort,
                "state": row.state,
                "group_label": row.group_label,
                "fs_native": fs_native,
                "duration_s": float(len(raw_dec) / fs),
                "n_chunks": len(chunk_results),
                "n_fallback": int(sum(1 for c in chunk_results if c.status != "ok")),
                "masked_pct_median": float(np.median([c.audit.get("total_masked_pct", 0.0) for c in chunk_results]))
                if chunk_results
                else 0.0,
                **q,
            }
        )

        # Compute IRASA on all DBS chunks and up to first 10 chunks per Med record to keep runtime fast.
        for c_idx, cres in enumerate(chunk_results):
            do_irasa = (row.cohort == "DBS") or (c_idx < 10)
            sp = extract_spectral_biomarkers(
                cres.cleaned, fs, artifact_mask=None, use_multitaper=True, compute_irasa=do_irasa
            )
            if not do_irasa:
                sp["irasa_exponent"] = np.nan
                sp["irasa_beta_peak_freq_hz"] = np.nan
                sp["irasa_osc_beta_power"] = np.nan
                sp["irasa_osc_beta_frac"] = np.nan

            pac_full = compute_pac_zscore(
                cres.cleaned,
                fs,
                phase_band=(13.0, 30.0),
                amp_band=(30.0, 80.0),
                edge_trim_sec=1.0,
                n_surrogates=200,
                random_state=42,
            )
            pac_low = compute_pac_zscore(
                cres.cleaned,
                fs,
                phase_band=(13.0, 22.0),
                amp_band=(30.0, 80.0),
                edge_trim_sec=1.0,
                n_surrogates=200,
                random_state=42,
            )
            chunk_rows.append(
                {
                    "record_id": row.record_id,
                    "pair_key": row.pair_key,
                    "subject_id": row.subject_id,
                    "cohort": row.cohort,
                    "state": row.state,
                    "group_label": row.group_label,
                    "chunk_idx": c_idx,
                    "chunk_start_min": float(c_idx * cfg.chunk_sec / 60.0),
                    "chunk_duration_s": float(len(cres.cleaned) / fs),
                    "status": cres.status,
                    "sat_pct": cres.audit.get("sat_pct", 0.0),
                    "pre_spike_pct": cres.audit.get("pre_spike_pct", 0.0),
                    "post_outlier_pct": cres.audit.get("post_outlier_pct", 0.0),
                    "total_masked_pct": cres.audit.get("total_masked_pct", 0.0),
                    "pac_beta_gamma_mi": pac_full["pac_mi_raw"],
                    "pac_beta_gamma_z": pac_full["pac_mi_z"],
                    "pac_lowbeta_gamma_mi": pac_low["pac_mi_raw"],
                    "pac_lowbeta_gamma_z": pac_low["pac_mi_z"],
                    **sp,
                }
            )

        # Real-DBS native-rate PARRM ablation (DBS ON channels only).
        if row.cohort == "DBS" and row.state == "ON" and chunk_results:
            _, fs_p, chunks_p, _ = preprocess_recording_v3(raw_native, fs_native, cfg_parrm)
            if chunks_p:
                sp_no = extract_spectral_biomarkers(chunk_results[0].cleaned, fs, use_multitaper=True)
                sp_pr = extract_spectral_biomarkers(chunks_p[0].cleaned, fs_p, use_multitaper=True)
                parrm_rows.append(
                    {
                        "pair_key": row.pair_key,
                        "fs_native": fs_native,
                        "beta_rel_v3": sp_no["beta_rel_power"],
                        "beta_rel_v3_parrm": sp_pr["beta_rel_power"],
                        "beta_rel_abs_diff": abs(sp_pr["beta_rel_power"] - sp_no["beta_rel_power"]),
                        "gamma_rel_v3": sp_no["gamma_rel_power"],
                        "gamma_rel_v3_parrm": sp_pr["gamma_rel_power"],
                        "gamma_rel_abs_diff": abs(sp_pr["gamma_rel_power"] - sp_no["gamma_rel_power"]),
                        "per_peak_v3": sp_no["periodic_beta_peak_freq_hz"],
                        "per_peak_v3_parrm": sp_pr["periodic_beta_peak_freq_hz"],
                        "per_peak_abs_diff_hz": abs(
                            sp_pr["periodic_beta_peak_freq_hz"] - sp_no["periodic_beta_peak_freq_hz"]
                        ),
                        "exp_v3": sp_no["aperiodic_exponent"],
                        "exp_v3_parrm": sp_pr["aperiodic_exponent"],
                    }
                )

        if idx % 20 == 0 or idx == len(manifest):
            print(f"[v3 Extract] {idx}/{len(manifest)} done ({time.perf_counter()-t_start:.1f}s)", flush=True)

    df_chunks = pd.DataFrame(chunk_rows)
    df_qual = pd.DataFrame(quality_rows)
    df_parrm = pd.DataFrame(parrm_rows)

    # Aggregate per-record via robust median across chunks.
    agg_cols = PRIMARY_METRICS + [
        "fooof_r2",
        "aperiodic_offset",
        "periodic_beta_peak_height",
        "periodic_beta_peak_bw_hz",
        "pac_beta_gamma_mi",
        "pac_lowbeta_gamma_mi",
        "irasa_osc_beta_power",
        "irasa_osc_beta_frac",
        "total_masked_pct",
    ]
    df_agg = (
        df_chunks.groupby(["record_id", "pair_key", "subject_id", "cohort", "state", "group_label"], as_index=False)[
            agg_cols
        ]
        .median()
        .merge(
            df_qual[
                [
                    "record_id",
                    "fs_native",
                    "duration_s",
                    "n_chunks",
                    "n_fallback",
                    "snr_physiological_db",
                    "snr_harmonic_excluded_db",
                    "drift_pct",
                    "emg_ratio_35_80_over_1_80",
                ]
            ],
            on="record_id",
            how="left",
        )
    )

    df_chunks.to_csv(out_dir / "v3_chunk_features.csv", index=False)
    df_agg.to_csv(out_dir / "v3_record_features.csv", index=False)
    df_qual.to_csv(out_dir / "v3_quality_report.csv", index=False)
    df_parrm.to_csv(out_dir / "v3_dbs_parrm_ablation.csv", index=False)
    return df_chunks, df_agg, df_qual, df_parrm


def run_temporal_med_analysis(df_chunks: pd.DataFrame, out_dir: Path) -> pd.DataFrame:
    """Analyze time course of Medication ON biomarkers across 0-3, 3-6, 6-12, 12-24, >24 min vs OFF."""
    med = df_chunks[df_chunks["cohort"] == "Medication"].copy()
    off_med = (
        med[med["state"] == "OFF"]
        .groupby("pair_key", as_index=False)[["beta_rel_power", "periodic_beta_power", "aperiodic_exponent", "pac_beta_gamma_z"]]
        .median()
        .rename(
            columns={
                "beta_rel_power": "off_beta",
                "periodic_beta_power": "off_per_beta",
                "aperiodic_exponent": "off_exp",
                "pac_beta_gamma_z": "off_pac_z",
            }
        )
    )
    on_c = med[med["state"] == "ON"].merge(off_med, on="pair_key", how="inner")
    bins = [(0, 3, "0-3 min"), (3, 6, "3-6 min"), (6, 12, "6-12 min"), (12, 24, "12-24 min"), (24, 999, ">24 min")]
    rows = []
    for lo, hi, label in bins:
        sub = on_c[(on_c["chunk_start_min"] >= lo) & (on_c["chunk_start_min"] < hi)]
        per_pair = sub.groupby(["pair_key", "subject_id"], as_index=False)[
            ["beta_rel_power", "periodic_beta_power", "aperiodic_exponent", "pac_beta_gamma_z", "off_beta", "off_per_beta", "off_exp", "off_pac_z"]
        ].median()
        if len(per_pair) < 3:
            continue
        pct_beta = (per_pair["beta_rel_power"] - per_pair["off_beta"]) / (per_pair["off_beta"].abs() + 1e-12) * 100.0
        pct_per = (per_pair["periodic_beta_power"] - per_pair["off_per_beta"]) / (per_pair["off_per_beta"].abs() + 1e-12) * 100.0
        d_pac = per_pair["pac_beta_gamma_z"] - per_pair["off_pac_z"]
        d_exp = per_pair["aperiodic_exponent"] - per_pair["off_exp"]
        b_med, b_lo, b_hi = bca_ci_median(pct_beta.to_numpy(), n_boot=2000, random_state=42)
        p_med, p_lo, p_hi = bca_ci_median(pct_per.to_numpy(), n_boot=2000, random_state=42)
        _, p_perm = permutation_paired_sign_flip(pct_beta.to_numpy(), n_perm=5000, random_state=42)
        rows.append(
            {
                "time_bin": label,
                "n_hemispheres": int(len(per_pair)),
                "n_subjects": int(per_pair["subject_id"].nunique()),
                "beta_rel_pct_med": b_med,
                "beta_rel_ci_lo": b_lo,
                "beta_rel_ci_hi": b_hi,
                "beta_rel_p_perm": p_perm,
                "periodic_beta_pct_med": p_med,
                "periodic_beta_ci_lo": p_lo,
                "periodic_beta_ci_hi": p_hi,
                "delta_exp_med": float(np.median(d_exp)),
                "delta_pac_z_med": float(np.median(d_pac)),
            }
        )
    df_temp = pd.DataFrame(rows)
    df_temp.to_csv(out_dir / "v3_med_temporal_trajectory.csv", index=False)
    return df_temp


def run_hierarchical_inference(df_agg: pd.DataFrame, out_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Within-Med (with real subject clustering + LMM), Within-DBS (with k=1..4), and Between-cohort."""
    within_rows = []
    between_rows = []
    cluster_rows = []

    def _paired(cohort_name: str):
        sub = df_agg[df_agg["cohort"] == cohort_name]
        off = sub[sub["state"] == "OFF"].set_index("pair_key")
        on = sub[sub["state"] == "ON"].set_index("pair_key")
        common = sorted(set(off.index).intersection(on.index))
        return off.loc[common], on.loc[common]

    med_off, med_on = _paired("Medication")
    dbs_off, dbs_on = _paired("DBS")

    for family_name, metrics in [("cbeb8", CBEB_FAMILY), ("ojsp8", OJSP_NEW_FAMILY), ("irasa2", ["irasa_exponent", "irasa_beta_peak_freq_hz"])]:
        # Within Medication
        med_p_list = []
        med_cp_list = []
        med_tmp = []
        for m in metrics:
            a = med_off[m].to_numpy(dtype=float)
            b = med_on[m].to_numpy(dtype=float)
            subj = med_off["subject_id"].to_numpy()
            fin = np.isfinite(a) & np.isfinite(b)
            a, b, subj = a[fin], b[fin], subj[fin]
            diff = b - a
            pct = diff / (np.abs(a) + 1e-12) * 100.0
            is_abs = m in ABS_SCALE_METRICS
            eff_vec = diff if is_abs else pct
            med_eff, bca_lo, bca_hi = bca_ci_median(eff_vec, n_boot=2000, random_state=42)
            _, cl_lo, cl_hi = cluster_percentile_ci_median(eff_vec, subj, n_boot=2000, random_state=42)
            _, p_perm = permutation_paired_sign_flip(diff, n_perm=10000, random_state=42)
            _, p_cperm = permutation_cluster_sign_flip(diff, subj, n_perm=10000, random_state=42)
            lmm = fit_lmm_subject_delta(diff, subj)
            try:
                _, p_wilc = stats.wilcoxon(b, a, zero_method="wilcox")
            except ValueError:
                p_wilc = float("nan")
            med_p_list.append(p_perm)
            med_cp_list.append(p_cperm)
            med_tmp.append(
                {
                    "family": family_name,
                    "cohort": "Medication",
                    "metric": m,
                    "unit": "abs" if is_abs else "pct",
                    "n_pairs": len(diff),
                    "n_clusters": len(np.unique(subj)),
                    "median_off": float(np.median(a)),
                    "median_on": float(np.median(b)),
                    "median_delta": float(np.median(diff)),
                    "effect": med_eff,
                    "bca_lo": bca_lo,
                    "bca_hi": bca_hi,
                    "cluster_ci_lo": cl_lo,
                    "cluster_ci_hi": cl_hi,
                    "p_perm": p_perm,
                    "p_cluster_perm": p_cperm,
                    "p_wilcoxon": float(p_wilc),
                    "lmm_est": lmm["lmm_intercept"],
                    "lmm_p": lmm["lmm_p"],
                }
            )
        q_p = benjamini_hochberg(np.array(med_p_list))
        q_cp = benjamini_hochberg(np.array(med_cp_list))
        for r, qp, qcp in zip(med_tmp, q_p, q_cp):
            r["q_perm"] = float(qp)
            r["q_cluster_perm"] = float(qcp)
            within_rows.append(r)

        # Within DBS
        dbs_p_list = []
        dbs_tmp = []
        for m in metrics:
            a = dbs_off[m].to_numpy(dtype=float)
            b = dbs_on[m].to_numpy(dtype=float)
            fin = np.isfinite(a) & np.isfinite(b)
            a, b = a[fin], b[fin]
            diff = b - a
            pct = diff / (np.abs(a) + 1e-12) * 100.0
            is_abs = m in ABS_SCALE_METRICS
            eff_vec = diff if is_abs else pct
            med_eff, bca_lo, bca_hi = bca_ci_median(eff_vec, n_boot=2000, random_state=42)
            _, p_perm = permutation_paired_sign_flip(diff, n_perm=10000, random_state=42)
            try:
                _, p_wilc = stats.wilcoxon(b, a, zero_method="wilcox")
            except ValueError:
                p_wilc = float("nan")
            # Conservative k=4 cluster bootstrap (median across 50 random partitions).
            k4_lo, k4_hi = [], []
            for rep in range(50):
                cid = random_cluster_assignment(len(eff_vec), k=4, random_state=1000 + rep)
                _, lo_r, hi_r = cluster_percentile_ci_median(eff_vec, cid, n_boot=1000, random_state=2000 + rep)
                k4_lo.append(lo_r)
                k4_hi.append(hi_r)
            dbs_p_list.append(p_perm)
            dbs_tmp.append(
                {
                    "family": family_name,
                    "cohort": "DBS",
                    "metric": m,
                    "unit": "abs" if is_abs else "pct",
                    "n_pairs": len(diff),
                    "n_clusters": len(diff),
                    "median_off": float(np.median(a)),
                    "median_on": float(np.median(b)),
                    "median_delta": float(np.median(diff)),
                    "effect": med_eff,
                    "bca_lo": bca_lo,
                    "bca_hi": bca_hi,
                    "cluster_ci_lo": float(np.median(k4_lo)),
                    "cluster_ci_hi": float(np.median(k4_hi)),
                    "p_perm": p_perm,
                    "p_cluster_perm": float("nan"),
                    "p_wilcoxon": float(p_wilc),
                    "lmm_est": float("nan"),
                    "lmm_p": float("nan"),
                }
            )
            # Full k=1..4 envelope table for DBS
            for k_val in (1, 2, 3, 4):
                los, his = [], []
                n_rep = 1 if k_val == 1 else 50
                for rep in range(n_rep):
                    cid = random_cluster_assignment(len(eff_vec), k=k_val, random_state=3000 + k_val * 100 + rep)
                    _, lo_r, hi_r = cluster_percentile_ci_median(eff_vec, cid, n_boot=1000, random_state=4000 + rep)
                    los.append(lo_r)
                    his.append(hi_r)
                cluster_rows.append(
                    {
                        "analysis": "within_dbs",
                        "metric": m,
                        "k": k_val,
                        "effect": med_eff,
                        "ci_lo_med": float(np.median(los)),
                        "ci_hi_med": float(np.median(his)),
                        "ci_lo_worst": float(np.min(los)),
                        "ci_hi_worst": float(np.max(his)),
                    }
                )

        q_d = benjamini_hochberg(np.array(dbs_p_list))
        for r, qd in zip(dbs_tmp, q_d):
            r["q_perm"] = float(qd)
            r["q_cluster_perm"] = float("nan")
            within_rows.append(r)

        # Between-Cohort Contrasts (Med delta - DBS delta)
        bt_p_list = []
        bt_tmp = []
        for m in metrics:
            ma = med_off[m].to_numpy(dtype=float)
            mb = med_on[m].to_numpy(dtype=float)
            ms = med_off["subject_id"].to_numpy()
            fm = np.isfinite(ma) & np.isfinite(mb)
            md = mb[fm] - ma[fm]
            ms = ms[fm]

            da = dbs_off[m].to_numpy(dtype=float)
            db = dbs_on[m].to_numpy(dtype=float)
            fd = np.isfinite(da) & np.isfinite(db)
            dd = db[fd] - da[fd]

            est, bca_lo, bca_hi = bca_ci_between_median_diff(md, dd, n_boot=2000, random_state=42)
            _, p_perm = permutation_between_median_diff(md, dd, n_perm=10000, random_state=42)
            # k=4 between cluster bootstrap
            k4_lo, k4_hi = [], []
            for rep in range(50):
                cid = random_cluster_assignment(len(dd), k=4, random_state=5000 + rep)
                _, lo_r, hi_r = cluster_percentile_ci_between(md, ms, dd, cid, n_boot=1000, random_state=6000 + rep)
                k4_lo.append(lo_r)
                k4_hi.append(hi_r)
            bt_p_list.append(p_perm)
            bt_tmp.append(
                {
                    "family": family_name,
                    "metric": m,
                    "med_delta_median": float(np.median(md)),
                    "dbs_delta_median": float(np.median(dd)),
                    "diff_med_minus_dbs": est,
                    "bca_lo": bca_lo,
                    "bca_hi": bca_hi,
                    "cluster_k4_lo": float(np.median(k4_lo)),
                    "cluster_k4_hi": float(np.median(k4_hi)),
                    "p_perm": p_perm,
                }
            )
            for k_val in (1, 2, 3, 4):
                los, his = [], []
                n_rep = 1 if k_val == 1 else 50
                for rep in range(n_rep):
                    cid = random_cluster_assignment(len(dd), k=k_val, random_state=7000 + k_val * 100 + rep)
                    _, lo_r, hi_r = cluster_percentile_ci_between(md, ms, dd, cid, n_boot=1000, random_state=8000 + rep)
                    los.append(lo_r)
                    his.append(hi_r)
                cluster_rows.append(
                    {
                        "analysis": "between",
                        "metric": m,
                        "k": k_val,
                        "effect": est,
                        "ci_lo_med": float(np.median(los)),
                        "ci_hi_med": float(np.median(his)),
                        "ci_lo_worst": float(np.min(los)),
                        "ci_hi_worst": float(np.max(his)),
                    }
                )
        q_bt = benjamini_hochberg(np.array(bt_p_list))
        for r, qb in zip(bt_tmp, q_bt):
            r["q_perm"] = float(qb)
            between_rows.append(r)

    df_within = pd.DataFrame(within_rows)
    df_between = pd.DataFrame(between_rows)
    df_cluster = pd.DataFrame(cluster_rows)
    df_within.to_csv(out_dir / "v3_within_effects.csv", index=False)
    df_between.to_csv(out_dir / "v3_between_effects.csv", index=False)
    df_cluster.to_csv(out_dir / "v3_cluster_envelopes.csv", index=False)
    return df_within, df_between, df_cluster


def run_quality_multiverse(df_agg: pd.DataFrame, out_dir: Path) -> pd.DataFrame:
    """9-level quality-retention multiverse (100% -> 60%) using harmonic-excluded physiological SNR."""
    qdf = df_agg.copy()
    r_snr = qdf["snr_harmonic_excluded_db"].rank(pct=True)
    r_drf = 1.0 - qdf["drift_pct"].rank(pct=True)
    r_emg = 1.0 - qdf["emg_ratio_35_80_over_1_80"].rank(pct=True)
    qdf["quality_score_v3"] = (r_snr + r_drf + r_emg) / 3.0

    key_metrics = [
        "beta_rel_power",
        "periodic_beta_power",
        "beta_peak_freq_hz",
        "periodic_beta_peak_freq_hz",
        "aperiodic_exponent",
        "pac_beta_gamma_z",
        "pac_lowbeta_gamma_z",
    ]
    rows = []
    for ret in [1.00, 0.95, 0.90, 0.85, 0.80, 0.75, 0.70, 0.65, 0.60]:
        kept_ids = []
        for grp, sub in qdf.groupby("group_label"):
            sub_s = sub.sort_values("quality_score_v3", ascending=False)
            n_keep = max(3, int(np.ceil(ret * len(sub_s))))
            kept_ids.extend(sub_s.head(n_keep)["record_id"].tolist())
        sub_agg = qdf[qdf["record_id"].isin(kept_ids)]

        for cohort in ("Medication", "DBS"):
            c_sub = sub_agg[sub_agg["cohort"] == cohort]
            off = c_sub[c_sub["state"] == "OFF"].set_index("pair_key")
            on = c_sub[c_sub["state"] == "ON"].set_index("pair_key")
            common = sorted(set(off.index).intersection(on.index))
            if len(common) < 4:
                continue
            for m in key_metrics:
                a = off.loc[common, m].to_numpy(dtype=float)
                b = on.loc[common, m].to_numpy(dtype=float)
                fin = np.isfinite(a) & np.isfinite(b)
                diff = b[fin] - a[fin]
                eff = diff if m in ABS_SCALE_METRICS else (diff / (np.abs(a[fin]) + 1e-12) * 100.0)
                med, lo, hi = bca_ci_median(eff, n_boot=1000, random_state=42)
                _, p = permutation_paired_sign_flip(diff, n_perm=5000, random_state=42)
                rows.append(
                    {
                        "retention": ret,
                        "scope": f"within_{cohort.lower()}",
                        "metric": m,
                        "n_pairs": len(diff),
                        "effect": med,
                        "ci_lo": lo,
                        "ci_hi": hi,
                        "p_perm": p,
                    }
                )
        # Between-cohort at this retention level
        m_sub = sub_agg[sub_agg["cohort"] == "Medication"]
        d_sub = sub_agg[sub_agg["cohort"] == "DBS"]
        mo, mn = m_sub[m_sub["state"] == "OFF"].set_index("pair_key"), m_sub[m_sub["state"] == "ON"].set_index("pair_key")
        do, dn = d_sub[d_sub["state"] == "OFF"].set_index("pair_key"), d_sub[d_sub["state"] == "ON"].set_index("pair_key")
        cm, cd = sorted(set(mo.index).intersection(mn.index)), sorted(set(do.index).intersection(dn.index))
        for m in key_metrics:
            md = (mn.loc[cm, m] - mo.loc[cm, m]).dropna().to_numpy(dtype=float)
            dd = (dn.loc[cd, m] - do.loc[cd, m]).dropna().to_numpy(dtype=float)
            est, lo, hi = bca_ci_between_median_diff(md, dd, n_boot=1000, random_state=42)
            _, p = permutation_between_median_diff(md, dd, n_perm=5000, random_state=42)
            rows.append(
                {
                    "retention": ret,
                    "scope": "between",
                    "metric": m,
                    "n_pairs": min(len(md), len(dd)),
                    "effect": est,
                    "ci_lo": lo,
                    "ci_hi": hi,
                    "p_perm": p,
                }
            )
    df_mv = pd.DataFrame(rows)
    df_mv.to_csv(out_dir / "v3_quality_multiverse.csv", index=False)
    return df_mv


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-root", type=Path, default=Path("Consolidated/DBS-Med Comparison Unified/raw"))
    parser.add_argument("--out", type=Path, default=Path("analysis_outputs/ojsp_v3/bodleian_v3"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    df_chunks, df_agg, df_qual, df_parrm = run_v3_extraction(args.raw_root, args.out)
    df_temp = run_temporal_med_analysis(df_chunks, args.out)
    df_within, df_between, df_cluster = run_hierarchical_inference(df_agg, args.out)
    df_mv = run_quality_multiverse(df_agg, args.out)

    # Write consolidated Markdown summary report.
    parrm_summary = (
        f"Real DBS-ON PARRM ablation (n={len(df_parrm)}): "
        f"median |Delta beta_rel| = {df_parrm['beta_rel_abs_diff'].median():.5f}, "
        f"median |Delta gamma_rel| = {df_parrm['gamma_rel_abs_diff'].median():.5f}, "
        f"median |Delta periodic_peak_Hz| = {df_parrm['per_peak_abs_diff_hz'].median():.3f} Hz"
    )
    snr_summary = df_qual.groupby(["cohort", "state"], as_index=False)[
        ["snr_physiological_db", "snr_harmonic_excluded_db", "drift_pct", "emg_ratio_35_80_over_1_80", "masked_pct_median"]
    ].median().round(2)

    report = "\n".join(
        [
            "# Bodleian/BNDU v3 Empirical Analysis Report (IEEE OJSP)\n",
            "## 1. Signal Quality & Harmonic-Excluded SNR\n",
            _df_md(snr_summary),
            "\n\n## 2. Real DBS-ON Native-Rate PARRM Ablation\n",
            parrm_summary,
            "\n\n## 3. Within-Cohort Effects (v3 Pipeline + 1/f + Sub-bands + Hierarchical Inference)\n",
            _df_md(
                df_within[
                    [
                        "family",
                        "cohort",
                        "metric",
                        "unit",
                        "n_pairs",
                        "effect",
                        "bca_lo",
                        "bca_hi",
                        "cluster_ci_lo",
                        "cluster_ci_hi",
                        "p_perm",
                        "q_perm",
                        "p_cluster_perm",
                        "lmm_p",
                    ]
                ].round(4)
            ),
            "\n\n## 4. Between-Cohort Contrasts (Med Delta - DBS Delta)\n",
            _df_md(
                df_between[
                    [
                        "family",
                        "metric",
                        "med_delta_median",
                        "dbs_delta_median",
                        "diff_med_minus_dbs",
                        "bca_lo",
                        "bca_hi",
                        "cluster_k4_lo",
                        "cluster_k4_hi",
                        "p_perm",
                        "q_perm",
                    ]
                ].round(4)
            ),
            "\n\n## 5. Medication ON Temporal Trajectory (Pharmacokinetic Onset vs Duration)\n",
            _df_md(df_temp.round(3)),
        ]
    )
    (args.out / "bodleian_v3_report.md").write_text(report)
    print("\n" + parrm_summary)
    print("\n=== QUALITY MEDIANS ===")
    print(snr_summary.to_string(index=False))
    print("\n=== WITHIN EFFECTS (KEY) ===")
    print(
        df_within[["cohort", "metric", "unit", "effect", "bca_lo", "bca_hi", "cluster_ci_lo", "cluster_ci_hi", "p_perm", "q_perm", "lmm_p"]]
        .round(3)
        .to_string(index=False)
    )
    print("\n=== BETWEEN EFFECTS ===")
    print(
        df_between[["metric", "med_delta_median", "dbs_delta_median", "diff_med_minus_dbs", "cluster_k4_lo", "cluster_k4_hi", "p_perm", "q_perm"]]
        .round(3)
        .to_string(index=False)
    )
    print("\n=== MED ON TEMPORAL TRAJECTORY ===")
    print(df_temp.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
