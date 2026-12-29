"""Comprehensive time-domain, spectral, aperiodic-periodic, and boundary metrics.

Supports ground-truth evaluation on both synthetic benchmarks and semi-synthetic
real-LFP benchmarks (such as NEMAR nm001029 with clean reference + real
agar-phantom DBS stimulation artifacts).
"""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
from scipy import signal

from lfplocal.spectral import (
    compute_multitaper_psd,
    decompose_irasa,
    fit_aperiodic_periodic_fooof,
    parabolic_peak_frequency,
)

EPS = 1e-12


def compute_time_domain_metrics(
    ref: np.ndarray,
    est: np.ndarray,
    noisy: np.ndarray | None = None,
    mask: np.ndarray | None = None,
) -> Dict[str, float]:
    """Compute RMSE, NRMSE, MAE, Pearson r, SNR_in/out, Delta-SNR, and amp distortion.

    When ``mask`` is provided, metrics are restricted to indices where ``mask`` is True.
    """
    ref = np.asarray(ref, dtype=float)
    est = np.asarray(est, dtype=float)
    n = min(len(ref), len(est))
    ref, est = ref[:n], est[:n]
    if noisy is not None:
        noisy = np.asarray(noisy, dtype=float)[:n]

    if mask is not None:
        m = np.asarray(mask, dtype=bool)[:n]
        ref_m, est_m = ref[m], est[m]
        noisy_m = noisy[m] if noisy is not None else None
    else:
        ref_m, est_m, noisy_m = ref, est, noisy

    if len(ref_m) < 4:
        return {
            "rmse": float("nan"),
            "nrmse": float("nan"),
            "mae": float("nan"),
            "pearson_r": float("nan"),
            "snr_in_db": float("nan"),
            "snr_out_db": float("nan"),
            "delta_snr_db": float("nan"),
            "amp_distortion_pct": float("nan"),
        }

    # Zero-mean alignment to isolate waveform distortion from arbitrary DC offset.
    r0 = ref_m - float(np.mean(ref_m))
    e0 = est_m - float(np.mean(est_m))
    diff = e0 - r0

    rmse = float(np.sqrt(np.mean(diff**2)))
    sd_ref = float(np.std(r0)) + EPS
    sd_est = float(np.std(e0))
    nrmse = float(rmse / sd_ref)
    mae = float(np.mean(np.abs(diff)))

    if sd_est < EPS:
        corr = 0.0
    else:
        corr = float(np.corrcoef(r0, e0)[0, 1])

    p_sig = float(np.mean(r0**2)) + EPS
    p_err_out = float(np.mean(diff**2)) + EPS
    snr_out_db = float(10.0 * np.log10(p_sig / p_err_out))

    if noisy_m is not None:
        n0 = noisy_m - float(np.mean(noisy_m))
        p_err_in = float(np.mean((n0 - r0) ** 2)) + EPS
        snr_in_db = float(10.0 * np.log10(p_sig / p_err_in))
        delta_snr_db = float(snr_out_db - snr_in_db)
    else:
        snr_in_db = float("nan")
        delta_snr_db = float("nan")

    amp_dist_pct = float(100.0 * abs(sd_est - sd_ref) / sd_ref)

    return {
        "rmse": rmse,
        "nrmse": nrmse,
        "mae": mae,
        "pearson_r": corr,
        "snr_in_db": snr_in_db,
        "snr_out_db": snr_out_db,
        "delta_snr_db": delta_snr_db,
        "amp_distortion_pct": amp_dist_pct,
    }


def compute_spectral_preservation_metrics(
    ref: np.ndarray,
    est: np.ndarray,
    fs: float,
    band_range: Tuple[float, float] = (1.0, 80.0),
    artifact_mask: np.ndarray | None = None,
    include_irasa: bool = False,
) -> Dict[str, float]:
    """Compute Log-Spectral Distance, band-energy errors, peak shifts, and 1/f parameter errors."""
    n = min(len(ref), len(est))
    ref = np.asarray(ref[:n], dtype=float)
    est = np.asarray(est[:n], dtype=float)
    amask = artifact_mask[:n] if artifact_mask is not None else None

    f_ref, p_ref = compute_multitaper_psd(ref, fs)
    f_est, p_est = compute_multitaper_psd(est, fs, artifact_mask=amask)

    # Interpolate onto reference grid if lengths differ slightly.
    if len(f_est) != len(f_ref) or not np.allclose(f_est, f_ref):
        p_est = np.interp(f_ref, f_est, p_est)
        f_est = f_ref

    m_full = (f_ref >= band_range[0]) & (f_ref <= band_range[1])
    log_ref = 10.0 * np.log10(np.maximum(p_ref[m_full], 1e-24))
    log_est = 10.0 * np.log10(np.maximum(p_est[m_full], 1e-24))
    lsd_db = float(np.sqrt(np.mean((log_est - log_ref) ** 2)))

    # Beta-band LSD specifically (13-30 Hz) and Delta-band LSD (1-4 Hz).
    m_beta = (f_ref >= 13.0) & (f_ref <= 30.0)
    m_delta = (f_ref >= 1.0) & (f_ref <= 4.0)
    m_gamma = (f_ref >= 30.0) & (f_ref <= 80.0)
    lsd_delta_db = float(
        np.sqrt(np.mean((10.0 * np.log10(np.maximum(p_est[m_delta], 1e-24)) - 10.0 * np.log10(np.maximum(p_ref[m_delta], 1e-24))) ** 2))
    )
    lsd_beta_db = float(
        np.sqrt(np.mean((10.0 * np.log10(np.maximum(p_est[m_beta], 1e-24)) - 10.0 * np.log10(np.maximum(p_ref[m_beta], 1e-24))) ** 2))
    )
    lsd_gamma_db = float(
        np.sqrt(np.mean((10.0 * np.log10(np.maximum(p_est[m_gamma], 1e-24)) - 10.0 * np.log10(np.maximum(p_ref[m_gamma], 1e-24))) ** 2))
    )

    # Relative band-power errors (%).
    den_r = float(np.trapezoid(p_ref[m_full], f_ref[m_full])) + EPS
    den_e = float(np.trapezoid(p_est[m_full], f_ref[m_full])) + EPS
    bands = {
        "delta": (1.0, 4.0),
        "theta": (4.0, 8.0),
        "alpha": (8.0, 13.0),
        "beta": (13.0, 30.0),
        "low_beta": (13.0, 20.0),
        "high_beta": (20.0, 30.0),
        "gamma": (30.0, 80.0),
    }
    out: Dict[str, float] = {
        "lsd_1_80_db": lsd_db,
        "lsd_delta_db": lsd_delta_db,
        "lsd_beta_db": lsd_beta_db,
        "lsd_gamma_db": lsd_gamma_db,
    }
    for bname, (fl, fh) in bands.items():
        bm = (f_ref >= fl) & (f_ref <= fh)
        pr = float(np.trapezoid(p_ref[bm], f_ref[bm]))
        pe = float(np.trapezoid(p_est[bm], f_ref[bm]))
        rr = pr / den_r
        re_ = pe / den_e
        out[f"{bname}_rel_err_pct"] = float(100.0 * abs(re_ - rr) / (rr + EPS))
        out[f"{bname}_abs_err_pct"] = float(100.0 * abs(pe - pr) / (pr + EPS))

    # Raw parabolic beta peak shift.
    pk_r, _, _ = parabolic_peak_frequency(f_ref, p_ref, 13.0, 30.0)
    pk_e, _, _ = parabolic_peak_frequency(f_ref, p_est, 13.0, 30.0)
    out["raw_peak_err_hz"] = float(abs(pk_e - pk_r))

    # FOOOF aperiodic & periodic preservation (Items 16 & 17).
    fp_r = fit_aperiodic_periodic_fooof(f_ref, p_ref)
    fp_e = fit_aperiodic_periodic_fooof(f_ref, p_est)
    out["fooof_exponent_err"] = float(abs(fp_e["aperiodic_exponent"] - fp_r["aperiodic_exponent"]))
    out["fooof_exponent_bias"] = float(fp_e["aperiodic_exponent"] - fp_r["aperiodic_exponent"])
    out["fooof_offset_err"] = float(abs(fp_e["aperiodic_offset"] - fp_r["aperiodic_offset"]))
    out["fooof_periodic_peak_err_hz"] = float(
        abs(fp_e["periodic_beta_peak_freq_hz"] - fp_r["periodic_beta_peak_freq_hz"])
    )
    out["fooof_periodic_height_err"] = float(
        abs(fp_e["periodic_beta_peak_height"] - fp_r["periodic_beta_peak_height"])
    )
    bw_r, bw_e = fp_r["periodic_beta_peak_bw_hz"], fp_e["periodic_beta_peak_bw_hz"]
    out["fooof_periodic_bw_err_hz"] = (
        float(abs(bw_e - bw_r)) if np.isfinite(bw_r) and np.isfinite(bw_e) else float("nan")
    )
    out["fooof_periodic_beta_err_pct"] = float(
        100.0
        * abs(fp_e["periodic_beta_power"] - fp_r["periodic_beta_power"])
        / (abs(fp_r["periodic_beta_power"]) + EPS)
    )

    if include_irasa:
        ir_r = decompose_irasa(ref, fs)
        ir_e = decompose_irasa(est, fs)
        out["irasa_exponent_err"] = float(abs(ir_e["irasa_exponent"] - ir_r["irasa_exponent"]))
        out["irasa_peak_err_hz"] = float(
            abs(ir_e["irasa_beta_peak_freq_hz"] - ir_r["irasa_beta_peak_freq_hz"])
        )

    return out


def compute_boundary_discontinuity(
    sig: np.ndarray,
    fs: float,
    chunk_sec: float = 60.0,
) -> float:
    """Ratio of median |dx| at chunk boundaries relative to interior median |dx|.

    A value near 1.0 indicates seamless transitions across chunk boundaries
    (no artificial step discontinuities).
    """
    sig = np.asarray(sig, dtype=float)
    step = int(round(chunk_sec * fs))
    if len(sig) <= step + 2:
        return 1.0
    dx = np.abs(np.diff(sig))
    med_int = float(np.median(dx)) + EPS
    b_idx = list(range(step - 1, len(dx) - 1, step))
    if not b_idx:
        return 1.0
    return float(np.median(dx[b_idx]) / med_int)
