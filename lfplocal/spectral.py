"""Spectral estimation and aperiodic/periodic decomposition for STN-LFP.

Provides journal-grade spectral biomarkers addressing key weaknesses of raw
Welch relative power:
1. Multitaper PSD (Thomson DPSS) with lower variance on short 60 s DBS records.
2. Artifact-masked Welch PSD (discards sub-windows overlapping artifact masks
   without fabricating samples).
3. Sub-bin parabolic peak interpolation (eliminates the 0.5 Hz bin quantization
   that clamped cluster-bootstrap CIs at 0.00).
4. Aperiodic (1/f^chi) vs. Periodic (oscillatory) spectral parameterization:
   - ``fit_aperiodic_periodic_fooof``: Donoghue et al. (Nat. Neurosci. 2020)
     model in log10-power space: L(f) = offset - exponent * log10(f) + sum_k G_k(f).
   - ``decompose_irasa``: Irregular-Resampling Auto-Spectral Analysis
     (Wen & Liu, Brain Topogr. 2016) directly separating fractal vs oscillatory PSD.
5. Sub-band decomposition: Low-beta (13-20 Hz) vs High-beta (20-30 Hz), plus
   full canonical bands and periodic-only beta metrics (free of 1/f and
   sum-to-one compositional confounds).
"""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
from scipy import optimize, signal

EPS = 1e-12


def compute_multitaper_psd(
    x: np.ndarray,
    fs: float,
    win_sec: float = 2.0,
    overlap: float = 0.5,
    nw: float = 3.0,
    n_fft: int | None = None,
    artifact_mask: np.ndarray | None = None,
    max_mask_frac: float = 0.05,
) -> Tuple[np.ndarray, np.ndarray]:
    """Windowed Thomson multitaper PSD with optional artifact-window rejection."""
    x = np.asarray(x, dtype=float)
    n = len(x)
    win = min(n, max(64, int(round(win_sec * fs))))
    step = max(1, int(round(win * (1.0 - overlap))))
    k_tapers = max(2, int(2 * nw - 1))
    tapers = signal.windows.dpss(win, nw, Kmax=k_tapers)  # L2-normalized rows
    nfft = max(win, int(n_fft) if n_fft is not None else win * 2)  # 2x zero-pad -> 0.25 Hz grid
    freqs = np.fft.rfftfreq(nfft, d=1.0 / fs)

    starts = list(range(0, max(1, n - win + 1), step))
    psd_list = []
    for s in starts:
        if artifact_mask is not None:
            if float(np.mean(artifact_mask[s : s + win])) > max_mask_frac:
                continue
        seg = x[s : s + win]
        seg = seg - np.mean(seg)
        tapered = tapers * seg[None, :]
        spec = np.fft.rfft(tapered, n=nfft, axis=1)
        # One-sided density scaling (V^2 / Hz).
        p = (np.abs(spec) ** 2) / fs
        if nfft % 2 == 0:
            p[:, 1:-1] *= 2.0
        else:
            p[:, 1:] *= 2.0
        psd_list.append(np.mean(p, axis=0))

    if not psd_list:
        # Fallback if all windows were masked: compute without masking.
        return compute_multitaper_psd(
            x, fs, win_sec=win_sec, overlap=overlap, nw=nw, n_fft=nfft, artifact_mask=None
        )
    return freqs, np.mean(psd_list, axis=0)


def compute_welch_psd_masked(
    x: np.ndarray,
    fs: float,
    win_sec: float = 2.0,
    overlap: float = 0.5,
    artifact_mask: np.ndarray | None = None,
    max_mask_frac: float = 0.05,
) -> Tuple[np.ndarray, np.ndarray]:
    """Welch Hann PSD that optionally drops sub-windows overlapping artifacts."""
    x = np.asarray(x, dtype=float)
    n = len(x)
    win = min(n, max(64, int(round(win_sec * fs))))
    if artifact_mask is None or not np.any(artifact_mask):
        return signal.welch(x, fs=fs, window="hann", nperseg=win, noverlap=int(win * overlap))

    step = max(1, int(round(win * (1.0 - overlap))))
    hann = signal.windows.hann(win, sym=False)
    scale = 1.0 / (fs * np.sum(hann**2))
    freqs = np.fft.rfftfreq(win, d=1.0 / fs)

    psds = []
    for s in range(0, max(1, n - win + 1), step):
        if float(np.mean(artifact_mask[s : s + win])) > max_mask_frac:
            continue
        seg = x[s : s + win] - np.mean(x[s : s + win])
        spec = np.fft.rfft(seg * hann)
        p = (np.abs(spec) ** 2) * scale
        if win % 2 == 0:
            p[1:-1] *= 2.0
        else:
            p[1:] *= 2.0
        psds.append(p)

    if not psds:
        return signal.welch(x, fs=fs, window="hann", nperseg=win, noverlap=int(win * overlap))
    return freqs, np.mean(psds, axis=0)


def parabolic_peak_frequency(
    freqs: np.ndarray, psd: np.ndarray, f_low: float = 13.0, f_high: float = 30.0
) -> Tuple[float, float, float]:
    """Continuous sub-bin peak frequency via log-PSD parabolic interpolation.

    Returns ``(peak_freq_hz, peak_power, peak_salience)`` where salience is
    ``peak_power / mean(band_psd)``. Eliminates discrete bin quantization.
    """
    mask = (freqs >= f_low) & (freqs <= f_high)
    if not np.any(mask):
        return float("nan"), float("nan"), float("nan")
    bf = freqs[mask]
    bp = psd[mask]
    k = int(np.argmax(bp))
    mean_p = float(np.mean(bp)) + EPS
    salience = float(bp[k] / mean_p)

    if 0 < k < len(bp) - 1:
        y0 = float(np.log(bp[k - 1] + EPS))
        y1 = float(np.log(bp[k] + EPS))
        y2 = float(np.log(bp[k + 1] + EPS))
        denom = y0 - 2.0 * y1 + y2
        if denom < -EPS:
            delta = float(np.clip(0.5 * (y0 - y2) / denom, -0.5, 0.5))
            df = float(bf[1] - bf[0])
            f_peak = float(np.clip(bf[k] + delta * df, f_low, f_high))
            p_peak = float(np.exp(y1 - 0.25 * (y0 - y2) * delta))
            return f_peak, p_peak, float(p_peak / mean_p)

    return float(bf[k]), float(bp[k]), salience


def fit_aperiodic_periodic_fooof(
    freqs: np.ndarray,
    psd: np.ndarray,
    freq_range: Tuple[float, float] = (2.0, 45.0),
    max_n_peaks: int = 4,
    min_peak_height: float = 0.08,
    peak_width_limits: Tuple[float, float] = (1.0, 12.0),
    exclude_line_hz: Tuple[float, float] = (48.0, 52.0),
) -> Dict[str, float | np.ndarray]:
    """Specparam/FOOOF-style iterative aperiodic (1/f) + Gaussian peak decomposition.

    Models log10(PSD(f)) = offset - exponent * log10(f) + sum_k a_k * exp(-0.5*((f-c_k)/w_k)^2)
    following Donoghue et al. (Nature Neuroscience, 2020).
    """
    mask = (freqs >= freq_range[0]) & (freqs <= freq_range[1])
    if exclude_line_hz is not None:
        mask &= ~((freqs >= exclude_line_hz[0]) & (freqs <= exclude_line_hz[1]))
    f = freqs[mask]
    y = np.log10(np.maximum(psd[mask], 1e-24))
    if len(f) < 12:
        return {
            "aperiodic_offset": float("nan"),
            "aperiodic_exponent": float("nan"),
            "fooof_r2": float("nan"),
            "periodic_beta_power": float("nan"),
            "periodic_low_beta_power": float("nan"),
            "periodic_high_beta_power": float("nan"),
            "periodic_beta_peak_freq_hz": float("nan"),
            "periodic_beta_peak_height": float("nan"),
            "periodic_beta_peak_bw_hz": float("nan"),
            "freqs_fit": f,
            "aperiodic_log_psd": np.array([]),
            "periodic_log_psd": np.array([]),
        }

    log_f = np.log10(f)

    # Step 1: Robust initial aperiodic fit using lower-envelope points (Huber loss).
    def _ap_resid(p):
        return (p[0] - p[1] * log_f) - y

    p0_ap = [float(y[0] + 1.5 * log_f[0]), 1.5]
    res0 = optimize.least_squares(
        _ap_resid, p0_ap, bounds=([-30.0, -1.0], [30.0, 6.0]), loss="soft_l1", f_scale=0.15
    )
    ap_init = res0.x[0] - res0.x[1] * log_f

    # Step 2: Iterative greedy Gaussian peak discovery on flattened spectrum.
    flat = y - ap_init
    peaks_init = []
    resid = flat.copy()
    std_min = peak_width_limits[0] / 2.0
    std_max = peak_width_limits[1] / 2.0

    for _ in range(max_n_peaks):
        k = int(np.argmax(resid))
        h = float(resid[k])
        if h < min_peak_height:
            break
        cf = float(f[k])
        # Estimate half-height width.
        half_h = 0.5 * h
        l_idx = k
        while l_idx > 0 and resid[l_idx] > half_h:
            l_idx -= 1
        r_idx = k
        while r_idx < len(f) - 1 and resid[r_idx] > half_h:
            r_idx += 1
        fwhm = max(peak_width_limits[0], float(f[r_idx] - f[l_idx]))
        sigma = float(np.clip(fwhm / 2.355, std_min, std_max))
        peaks_init.append((cf, h, sigma))
        resid = resid - h * np.exp(-0.5 * ((f - cf) / sigma) ** 2)

    # Step 3: Joint nonlinear refinement of aperiodic + all discovered Gaussian peaks.
    def _eval_model(params):
        off, exp = params[0], params[1]
        model = off - exp * log_f
        n_pk = (len(params) - 2) // 3
        for i in range(n_pk):
            cf, amp, sig = params[2 + 3 * i : 2 + 3 * (i + 1)]
            model = model + amp * np.exp(-0.5 * ((f - cf) / sig) ** 2)
        return model

    p_init = [float(res0.x[0]), float(res0.x[1])]
    lb = [-30.0, -1.0]
    ub = [30.0, 6.0]
    for cf, h, sig in peaks_init:
        p_init.extend([cf, h, sig])
        lb.extend([max(freq_range[0], cf - 3.0), 0.0, std_min])
        ub.extend([min(freq_range[1], cf + 3.0), 5.0, std_max])

    res_joint = optimize.least_squares(
        lambda p: _eval_model(p) - y,
        p_init,
        bounds=(lb, ub),
        loss="linear",
        max_nfev=400,
    )
    p_opt = res_joint.x
    ap_fit = p_opt[0] - p_opt[1] * log_f
    full_fit = _eval_model(p_opt)
    periodic_fit = np.maximum(full_fit - ap_fit, 0.0)
    periodic_obs = np.maximum(y - ap_fit, 0.0)

    ss_res = float(np.sum((y - full_fit) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2)) + EPS
    r2 = float(1.0 - ss_res / ss_tot)

    # Extract periodic beta features (13-30 Hz, low-beta 13-20 Hz, high-beta 20-30 Hz).
    beta_m = (f >= 13.0) & (f <= 30.0)
    low_m = (f >= 13.0) & (f <= 20.0)
    high_m = (f >= 20.0) & (f <= 30.0)

    per_beta_pow = float(np.trapezoid(periodic_obs[beta_m], f[beta_m])) if np.any(beta_m) else float("nan")
    per_low_pow = float(np.trapezoid(periodic_obs[low_m], f[low_m])) if np.any(low_m) else float("nan")
    per_high_pow = float(np.trapezoid(periodic_obs[high_m], f[high_m])) if np.any(high_m) else float("nan")

    # Dominant periodic beta peak: prefer fitted Gaussian inside 13-30 Hz; fallback to parabolic on periodic_obs.
    n_pk = (len(p_opt) - 2) // 3
    beta_gaussians = []
    for i in range(n_pk):
        cf, amp, sig = p_opt[2 + 3 * i : 2 + 3 * (i + 1)]
        if 13.0 <= cf <= 30.0 and amp >= 0.03:
            beta_gaussians.append((float(amp), float(cf), float(2.355 * sig)))

    if beta_gaussians:
        beta_gaussians.sort(reverse=True)
        pk_h, pk_f, pk_bw = beta_gaussians[0]
    else:
        pk_f, pk_h, _ = parabolic_peak_frequency(f, periodic_obs + EPS, 13.0, 30.0)
        pk_h = max(0.0, float(pk_h - EPS))
        pk_bw = float("nan")

    return {
        "aperiodic_offset": float(p_opt[0]),
        "aperiodic_exponent": float(p_opt[1]),
        "fooof_r2": r2,
        "periodic_beta_power": per_beta_pow,
        "periodic_low_beta_power": per_low_pow,
        "periodic_high_beta_power": per_high_pow,
        "periodic_beta_peak_freq_hz": float(pk_f),
        "periodic_beta_peak_height": float(pk_h),
        "periodic_beta_peak_bw_hz": float(pk_bw),
        "freqs_fit": f,
        "aperiodic_log_psd": ap_fit,
        "periodic_log_psd": periodic_obs,
    }


def decompose_irasa(
    x: np.ndarray,
    fs: float,
    hset: Tuple[float, ...] = (1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.7, 1.8, 1.9),
    win_sec: float = 2.0,
    freq_range: Tuple[float, float] = (2.0, 45.0),
) -> Dict[str, float | np.ndarray]:
    """Irregular-Resampling Auto-Spectral Analysis (Wen & Liu, Brain Topogr. 2016).

    Resamples the time series by non-integer factors h and 1/h; the geometric
    mean of the paired resampled PSDs shifts oscillatory peaks away from their
    true frequency while preserving the scale-free 1/f fractal component. The
    median across ``hset`` yields the pure aperiodic PSD; subtracting it from
    the original PSD isolates the oscillatory spectrum.
    """
    x = np.asarray(x, dtype=float)
    n = len(x)
    win = min(n, max(64, int(round(win_sec * fs))))
    nfft = max(win * 2, 2048)
    freqs, psd_orig = signal.welch(x, fs=fs, window="hann", nperseg=win, nfft=nfft)

    geom_list = []
    for h in hset:
        # Rational approximation p/q for exact polyphase resampling.
        p = int(round(h * 10))
        q = 10
        g = int(np.gcd(p, q))
        p //= g
        q //= g
        x_up = signal.resample_poly(x, up=p, down=q)
        x_dn = signal.resample_poly(x, up=q, down=p)
        fs_up = fs * (p / q)
        fs_dn = fs * (q / p)
        w_up = min(len(x_up), max(64, int(round(win_sec * fs_up))))
        w_dn = min(len(x_dn), max(64, int(round(win_sec * fs_dn))))
        f_up, p_up = signal.welch(x_up, fs=fs_up, window="hann", nperseg=w_up, nfft=nfft)
        f_dn, p_dn = signal.welch(x_dn, fs=fs_dn, window="hann", nperseg=w_dn, nfft=nfft)
        # Interpolate both onto common frequency grid.
        p_up_i = np.interp(freqs, f_up, p_up)
        p_dn_i = np.interp(freqs, f_dn, p_dn)
        geom_list.append(np.sqrt(np.maximum(p_up_i, 0.0) * np.maximum(p_dn_i, 0.0)))

    psd_aperiodic = np.median(np.vstack(geom_list), axis=0)
    psd_osc = np.maximum(psd_orig - psd_aperiodic, 0.0)

    mask = (freqs >= freq_range[0]) & (freqs <= freq_range[1])
    f_sub = freqs[mask]
    log_f = np.log10(f_sub)
    log_ap = np.log10(np.maximum(psd_aperiodic[mask], 1e-24))
    slope, intercept = np.polyfit(log_f, log_ap, 1)

    beta_m = (freqs >= 13.0) & (freqs <= 30.0)
    pk_f, pk_p, _ = parabolic_peak_frequency(freqs, psd_osc + EPS, 13.0, 30.0)
    osc_beta_pow = float(np.trapezoid(psd_osc[beta_m], freqs[beta_m])) if np.any(beta_m) else float("nan")
    tot_beta_pow = float(np.trapezoid(psd_orig[beta_m], freqs[beta_m])) + EPS

    return {
        "irasa_exponent": float(-slope),
        "irasa_offset": float(intercept),
        "irasa_beta_peak_freq_hz": float(pk_f),
        "irasa_osc_beta_power": osc_beta_pow,
        "irasa_osc_beta_frac": float(osc_beta_pow / tot_beta_pow),
        "freqs": freqs,
        "psd_aperiodic": psd_aperiodic,
        "psd_oscillatory": psd_osc,
    }


def extract_spectral_biomarkers(
    cleaned: np.ndarray,
    fs: float,
    artifact_mask: np.ndarray | None = None,
    use_multitaper: bool = True,
    compute_irasa: bool = False,
) -> Dict[str, float]:
    """Extract canonical, sub-band, continuous-peak, and 1/f-decomposed biomarkers."""
    if use_multitaper:
        freqs, psd = compute_multitaper_psd(cleaned, fs, artifact_mask=artifact_mask)
    else:
        freqs, psd = compute_welch_psd_masked(cleaned, fs, artifact_mask=artifact_mask)

    den_m = (freqs >= 1.0) & (freqs <= 80.0)
    den_p = float(np.trapezoid(psd[den_m], freqs[den_m])) if np.any(den_m) else EPS

    bands = {
        "delta_rel_power": (1.0, 4.0),
        "theta_rel_power": (4.0, 8.0),
        "alpha_rel_power": (8.0, 13.0),
        "beta_rel_power": (13.0, 30.0),
        "low_beta_rel_power": (13.0, 20.0),
        "high_beta_rel_power": (20.0, 30.0),
        "gamma_rel_power": (30.0, 80.0),
    }
    feats: Dict[str, float] = {}
    for name, (fl, fh) in bands.items():
        m = (freqs >= fl) & (freqs <= fh)
        p = float(np.trapezoid(psd[m], freqs[m])) if np.any(m) else 0.0
        feats[name] = float(p / (den_p + EPS))

    # Continuous sub-bin parabolic beta peak frequency and salience.
    pk_f, _, pk_sal = parabolic_peak_frequency(freqs, psd, 13.0, 30.0)
    feats["beta_peak_freq_hz"] = pk_f
    feats["beta_peak_rel_power"] = pk_sal

    # 1/f aperiodic-periodic decomposition (specparam/FOOOF style).
    fp = fit_aperiodic_periodic_fooof(freqs, psd)
    for k in (
        "aperiodic_offset",
        "aperiodic_exponent",
        "fooof_r2",
        "periodic_beta_power",
        "periodic_low_beta_power",
        "periodic_high_beta_power",
        "periodic_beta_peak_freq_hz",
        "periodic_beta_peak_height",
        "periodic_beta_peak_bw_hz",
    ):
        feats[k] = float(fp[k])

    if compute_irasa:
        ir = decompose_irasa(cleaned, fs)
        for k in (
            "irasa_exponent",
            "irasa_beta_peak_freq_hz",
            "irasa_osc_beta_power",
            "irasa_osc_beta_frac",
        ):
            feats[k] = float(ir[k])

    return feats
