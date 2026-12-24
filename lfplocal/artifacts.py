"""Robust local artifact detection and gap-repair operators.

Key improvements over legacy v2 (CBEB 2026):
1. Median/MAD z-scores replace mean/SD z-scores in spike detection, eliminating
   the masking effect where one large spike inflates the chunk SD and hides
   smaller spikes.
2. Pre-filter despiking runs BEFORE narrowband/long-FIR filtering so high-energy
   spikes do not induce ~1 s Gibbs/sinc ringing.
3. Replaces the unconditional 99.95th-percentile amplitude cap (which always
   altered 0.05% of clean samples) with a conditional saturation/flatline
   detector.
4. Supports multiple gap-repair methods for head-to-head comparison:
   - ``"ar"``: forward-backward Burg/Yule-Walker autoregressive interpolation
     (preserves local PSD and oscillatory phase across short gaps)
   - ``"pchip"``: shape-preserving cubic Hermite interpolation
   - ``"linear"``: classical linear interpolation
   - ``"mask"``: returns the boolean artifact mask without fabricating samples
     (for masked Welch / masked Hilbert estimators).
"""

from __future__ import annotations

from typing import Literal, Tuple

import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator

EPS = 1e-12
MAD_SCALE = 0.6744897501960817  # stats.norm.ppf(0.75)

RepairMethod = Literal["linear", "pchip", "ar", "none"]


def robust_zscore_mad(x: np.ndarray) -> np.ndarray:
    """Robust z-score using median and MAD (breakdown point = 50%)."""
    x = np.asarray(x, dtype=float)
    if len(x) == 0:
        return x.copy()
    finite = np.isfinite(x)
    if np.sum(finite) < 2:
        return np.zeros_like(x)
    med = float(np.nanmedian(x))
    mad = float(np.nanmedian(np.abs(x[finite] - med)))
    if not np.isfinite(mad) or mad < EPS:
        sd = float(np.nanstd(x[finite]))
        if not np.isfinite(sd) or sd < EPS:
            return np.zeros_like(x)
        return (x - med) / sd
    return MAD_SCALE * (x - med) / mad


def detect_spikes_mad(
    x: np.ndarray,
    amp_thr: float = 6.0,
    der_thr: float = 6.0,
    dilate_samples: int = 5,
) -> np.ndarray:
    """Detect impulsive spikes via robust MAD z-scores on amplitude and 1st difference."""
    x = np.asarray(x, dtype=float)
    if len(x) < 4:
        return np.zeros(len(x), dtype=bool)
    z_amp = robust_zscore_mad(x)
    dx = np.diff(x, prepend=x[0])
    z_der = robust_zscore_mad(dx)
    mask = (np.abs(z_amp) > amp_thr) | (np.abs(z_der) > der_thr) | (~np.isfinite(x))
    if dilate_samples > 0 and np.any(mask):
        kernel = np.ones(2 * dilate_samples + 1, dtype=int)
        mask = np.convolve(mask.astype(int), kernel, mode="same") > 0
    return mask


def detect_saturation_flatline(
    x: np.ndarray,
    min_run: int = 4,
    rail_tol_rel: float = 1e-6,
    flat_tol_mad: float = 1e-4,
) -> np.ndarray:
    """Conditional detector for true ADC rail saturation or flatline runs.

    Unlike a blind quantile cap (e.g., 99.95th percentile), this returns an
    all-False mask on clean Gaussian or oscillatory LFP signals.
    """
    x = np.asarray(x, dtype=float)
    n = len(x)
    if n < min_run + 2:
        return np.zeros(n, dtype=bool)

    med = float(np.nanmedian(x))
    mad = float(np.nanmedian(np.abs(x - med)))
    scale = max(mad / MAD_SCALE, float(np.nanstd(x)), EPS)
    dx = np.abs(np.diff(x))

    # Consecutive near-zero derivative runs (flatline or rail-pinned).
    near_zero = dx <= (flat_tol_mad * scale)
    mask = np.zeros(n, dtype=bool)
    if np.any(near_zero):
        padded = np.concatenate([[False], near_zero, [False]])
        edges = np.diff(padded.astype(int))
        starts = np.where(edges == 1)[0]
        ends = np.where(edges == -1)[0]
        for s, e in zip(starts, ends):
            if (e - s + 1) >= min_run:
                mask[s : e + 1] = True

    # Also catch rail-pinned runs near the chunk extrema.
    xmin, xmax = float(np.nanmin(x)), float(np.nanmax(x))
    span = max(xmax - xmin, EPS)
    at_rail = (np.abs(x - xmax) <= rail_tol_rel * span) | (np.abs(x - xmin) <= rail_tol_rel * span)
    if np.sum(at_rail) >= min_run:
        padded = np.concatenate([[False], at_rail, [False]])
        edges = np.diff(padded.astype(int))
        starts = np.where(edges == 1)[0]
        ends = np.where(edges == -1)[0]
        for s, e in zip(starts, ends):
            if (e - s) >= min_run:
                mask[s:e] = True

    return mask


def detect_rolling_mad_outliers(
    x: np.ndarray,
    fs: float,
    win_sec: float = 0.5,
    z_thr: float = 5.0,
    dilate_samples: int = 2,
) -> np.ndarray:
    """Rolling median/MAD outlier detector (local amplitude non-stationarity guard)."""
    x = np.asarray(x, dtype=float)
    if len(x) < 64:
        return np.zeros(len(x), dtype=bool)
    win = max(32, int(round(fs * win_sec)))
    s = pd.Series(x)
    min_p = max(8, win // 8)
    rmed = s.rolling(win, center=True, min_periods=min_p).median()
    rmad = (s - rmed).abs().rolling(win, center=True, min_periods=min_p).median()
    global_mad = float(np.nanmedian(np.abs(x - np.nanmedian(x)))) + EPS
    rmad = rmad.fillna(global_mad).clip(lower=0.1 * global_mad + EPS)
    z = MAD_SCALE * (s - rmed).abs() / rmad
    mask = z.to_numpy() > z_thr
    if dilate_samples > 0 and np.any(mask):
        kernel = np.ones(2 * dilate_samples + 1, dtype=int)
        mask = np.convolve(mask.astype(int), kernel, mode="same") > 0
    return mask


def _fit_ar_yule_walker(seg: np.ndarray, order: int) -> np.ndarray:
    """Stable Yule-Walker AR(p) parameter estimation via Levinson/Toeplitz."""
    seg = seg - np.mean(seg)
    n = len(seg)
    p = min(order, max(1, n // 4))
    # Biased autocorrelation guarantees positive-definite Toeplitz matrix.
    r = np.correlate(seg, seg, mode="full")[n - 1 : n + p] / n
    if r[0] < EPS:
        return np.zeros(p, dtype=float)
    # Small ridge for unconditional numerical stability.
    r[0] *= 1.0 + 1e-4
    from scipy.linalg import solve_toeplitz

    try:
        a = solve_toeplitz(r[:p], r[1 : p + 1])
    except Exception:
        return np.zeros(p, dtype=float)
    if not np.all(np.isfinite(a)):
        return np.zeros(p, dtype=float)
    return a


def _ar_interpolate_gap(
    x: np.ndarray, start: int, end: int, order: int = 16, ctx: int = 200
) -> np.ndarray:
    """Forward-backward AR interpolation across x[start:end] with linear cross-fade."""
    gap_len = end - start
    n = len(x)
    left_avail = start
    right_avail = n - end

    # Linear fallback if insufficient context or very long gap.
    if (left_avail < order + 4 and right_avail < order + 4) or gap_len > 1000:
        left_val = x[start - 1] if start > 0 else (x[end] if end < n else 0.0)
        right_val = x[end] if end < n else left_val
        return np.linspace(left_val, right_val, gap_len + 2)[1:-1]

    preds = []
    weights = []

    if left_avail >= order + 4:
        l_start = max(0, start - ctx)
        l_seg = x[l_start:start]
        mu_l = float(np.mean(l_seg))
        a_l = _fit_ar_yule_walker(l_seg, order)
        p = len(a_l)
        buf = list(l_seg[-p:] - mu_l)
        fwd = np.empty(gap_len, dtype=float)
        for k in range(gap_len):
            val = float(np.dot(a_l, buf[-p:][::-1]))
            buf.append(val)
            fwd[k] = val + mu_l
        preds.append(fwd)
        weights.append(np.linspace(1.0, 0.0, gap_len))

    if right_avail >= order + 4:
        r_end = min(n, end + ctx)
        r_seg = x[end:r_end][::-1]  # reverse time
        mu_r = float(np.mean(r_seg))
        a_r = _fit_ar_yule_walker(r_seg, order)
        p = len(a_r)
        buf = list(r_seg[-p:] - mu_r)
        bwd_rev = np.empty(gap_len, dtype=float)
        for k in range(gap_len):
            val = float(np.dot(a_r, buf[-p:][::-1]))
            buf.append(val)
            bwd_rev[k] = val + mu_r
        preds.append(bwd_rev[::-1])
        weights.append(np.linspace(0.0, 1.0, gap_len))

    if len(preds) == 1:
        fill = preds[0]
    else:
        w0, w1 = weights[0], weights[1]
        fill = (w0 * preds[0] + w1 * preds[1]) / (w0 + w1 + EPS)

    # Guard against divergence: clip to 3x local context amplitude.
    local_ref = np.concatenate(
        [x[max(0, start - ctx) : start], x[end : min(n, end + ctx)]]
    )
    bound = 3.0 * float(np.max(np.abs(local_ref))) + EPS
    if np.any(~np.isfinite(fill)) or np.max(np.abs(fill)) > bound:
        left_val = x[start - 1] if start > 0 else (x[end] if end < n else 0.0)
        right_val = x[end] if end < n else left_val
        return np.linspace(left_val, right_val, gap_len + 2)[1:-1]
    return fill


def repair_gaps(
    x: np.ndarray,
    mask: np.ndarray,
    method: RepairMethod = "ar",
    ar_order: int = 16,
) -> np.ndarray:
    """Repair masked artifact samples using AR, PCHIP, or linear interpolation."""
    x = np.asarray(x, dtype=float)
    mask = np.asarray(mask, dtype=bool)
    if method == "none" or not np.any(mask):
        return x.copy()
    good = ~mask & np.isfinite(x)
    if np.sum(good) < 4:
        return np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)

    out = x.copy()
    idx = np.arange(len(x))

    if method == "linear":
        out[mask] = np.interp(idx[mask], idx[good], x[good])
        return out

    if method == "pchip":
        interp = PchipInterpolator(idx[good], x[good], extrapolate=False)
        vals = interp(idx[mask])
        # Fill any boundary NaNs with nearest linear fallback.
        bad_v = ~np.isfinite(vals)
        if np.any(bad_v):
            lin = np.interp(idx[mask], idx[good], x[good])
            vals[bad_v] = lin[bad_v]
        out[mask] = vals
        return out

    if method == "ar":
        # First fill linearly so context arrays are guaranteed finite.
        out[mask] = np.interp(idx[mask], idx[good], x[good])
        padded = np.concatenate([[False], mask, [False]])
        edges = np.diff(padded.astype(int))
        starts = np.where(edges == 1)[0]
        ends = np.where(edges == -1)[0]
        for s, e in zip(starts, ends):
            out[s:e] = _ar_interpolate_gap(out, int(s), int(e), order=ar_order)
        return out

    raise ValueError(f"Unknown repair method: {method}")
