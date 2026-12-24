"""Literature baseline cleaners for head-to-head LFP benchmarking.

Implements single-channel/bipolar methods from the STN-LFP and DBS literature:
1. ``clean_cbeb_v2``: Exact legacy CBEB 2026 cleaner (dual 501-tap FIR + notches
   + mean/SD z>6 + unconditional 99.95% clip + rolling SD + linear interp).
2. ``clean_whole_fir`` / ``clean_whole_sos_iir``: Whole-record baselines.
3. ``clean_hampel``: Time-domain moving Hampel identifier (median/MAD;
   Pearson 2002 / Allen et al. 2010) + band-limiting.
4. ``clean_wavelet_denoise``: Stationary/Discrete Wavelet Transform denoising
   with VisuShrink/BayesShrink soft thresholding (Donoho & Johnstone 1995)
   targeting transient non-stationary spikes + band-limiting.
5. ``clean_template_subtraction``: Moving-average phase-locked pulse template
   subtraction for periodic DBS artifacts (Hashimoto et al. 2002; Sun &
   Hinrichs 2016).
6. ``clean_parrm``: Period-based Artifact Reconstruction and Removal Method
   (Dastin-van Rijn et al., Cell Reports Methods 2021) — estimates the exact
   stimulation period (in samples) and reconstructs each sample's periodic
   artifact from phase-aligned neighbors inside a local temporal window.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np
import pandas as pd
import pywt
from scipy import signal

from lfplocal.artifacts import MAD_SCALE, repair_gaps
from lfplocal.filters import (
    cleanline_multitaper,
    ensure_odd_taps,
    fir_lowpass,
    iir_notch,
    sos_highpass,
)

EPS = 1e-12


def _legacy_safe_zscore(x: np.ndarray) -> np.ndarray:
    sd = float(np.nanstd(x))
    if not np.isfinite(sd) or sd < EPS:
        return np.zeros_like(x)
    return (x - float(np.nanmean(x))) / sd


def clean_cbeb_v2(x: np.ndarray, fs: float) -> np.ndarray:
    """Exact reproduction of the CBEB 2026 (v2) per-chunk 8-step cleaner."""
    x = np.asarray(x, dtype=float) - np.mean(x)
    nyq = fs / 2.0
    taps = ensure_odd_taps(int(fs * 0.5), len(x))
    b_bp = signal.firwin(taps, [1.0 / nyq, min(100.0, nyq - 1.0) / nyq], pass_zero=False)
    x = signal.filtfilt(b_bp, [1.0], x)
    b_lp = signal.firwin(taps, min(80.0, nyq - 1.0) / nyq, pass_zero=True)
    x = signal.filtfilt(b_lp, [1.0], x)
    for f0 in (50.0, 100.0, 150.0):
        if f0 < nyq - 1.0:
            x = iir_notch(x, fs, f0, q=30.0)
    x = signal.detrend(x, type="linear")
    # Legacy mean/SD z>6 spike rule
    z_amp = _legacy_safe_zscore(x)
    z_der = _legacy_safe_zscore(np.diff(x, prepend=x[0]))
    mask = (np.abs(z_amp) > 6.0) | (np.abs(z_der) > 6.0)
    if np.any(mask):
        mask = np.convolve(mask.astype(int), np.ones(11, dtype=int), mode="same") > 0
        x = repair_gaps(x, mask, method="linear")
    # Legacy unconditional 99.95th percentile cap
    clip_thr = float(np.quantile(np.abs(x), 0.9995))
    x = repair_gaps(x, np.abs(x) >= clip_thr, method="linear")
    # Legacy rolling SD outlier rule
    win = max(64, int(fs * 0.5))
    s = pd.Series(x)
    rmean = s.rolling(win, center=True, min_periods=max(8, win // 8)).mean()
    rstd = s.rolling(win, center=True, min_periods=max(8, win // 8)).std().fillna(s.std())
    omask = ((s - rmean).abs() / (rstd + EPS)).to_numpy() > 4.0
    x = repair_gaps(x, omask, method="linear")
    return x


def clean_whole_sos_iir(x: np.ndarray, fs: float) -> np.ndarray:
    """Whole-signal standard SOS-IIR bandpass (1-80 Hz) + 50 Hz notch + linear detrend."""
    x = np.asarray(x, dtype=float) - np.mean(x)
    nyq = fs / 2.0
    sos = signal.butter(4, [1.0 / nyq, min(80.0, nyq - 1.0) / nyq], btype="bandpass", output="sos")
    x = signal.sosfiltfilt(sos, x)
    x = iir_notch(x, fs, 50.0, q=30.0)
    x = signal.detrend(x, type="linear")
    return x


def clean_hampel(
    x: np.ndarray,
    fs: float,
    win_ms: float = 25.0,
    n_sigma: float = 4.0,
    use_cleanline: bool = True,
) -> np.ndarray:
    """Time-domain moving Hampel filter followed by 1-80 Hz band-limiting and 50 Hz removal.

    Replaces impulsive outliers exceeding ``n_sigma`` local MADs with the local
    rolling median before filtering (preventing filter ringing).
    """
    x = np.asarray(x, dtype=float) - np.mean(x)
    win = max(5, int(round(fs * win_ms / 1000.0)))
    if win % 2 == 0:
        win += 1
    s = pd.Series(x)
    rmed = s.rolling(win, center=True, min_periods=3).median()
    rmad = (s - rmed).abs().rolling(win, center=True, min_periods=3).median()
    global_mad = float(np.median(np.abs(x - np.median(x)))) + EPS
    scale = (rmad / MAD_SCALE).fillna(global_mad / MAD_SCALE).clip(lower=0.1 * global_mad + EPS)
    outliers = (s - rmed).abs() > (n_sigma * scale)
    y = x.copy()
    y[outliers.to_numpy()] = rmed.to_numpy()[outliers.to_numpy()]
    y = sos_highpass(y, fs, cutoff_hz=1.0, order=4)
    y = fir_lowpass(y, fs, cutoff_hz=80.0)
    if use_cleanline:
        y = cleanline_multitaper(y, fs, line_freqs=(50.0,))
    else:
        y = iir_notch(y, fs, 50.0, q=30.0)
    return signal.detrend(y, type="linear")


def clean_wavelet_denoise(
    x: np.ndarray,
    fs: float,
    wavelet: str = "sym4",
    level: int = 4,
    mode: str = "soft",
    threshold_rule: str = "bayes",
    use_cleanline: bool = True,
) -> np.ndarray:
    """Wavelet shrinkage denoising (DWT BayesShrink/VisuShrink) + 1-80 Hz band-limiting.

    Applies wavelet thresholding to high-frequency detail levels to attenuate
    transient spikes/EMG bursts while preserving low-frequency physiological
    oscillations (1-30 Hz).
    """
    x = np.asarray(x, dtype=float) - np.mean(x)
    y = sos_highpass(x, fs, cutoff_hz=1.0, order=4)
    max_lvl = pywt.dwt_max_level(len(y), pywt.Wavelet(wavelet).dec_len)
    lvl = max(1, min(level, max_lvl))
    coeffs = pywt.wavedec(y, wavelet, level=lvl)
    # Estimate noise sigma from finest detail level (Donoho & Johnstone).
    d1 = coeffs[-1]
    sigma = float(np.median(np.abs(d1 - np.median(d1)))) / MAD_SCALE + EPS
    n = len(y)
    univ_thr = sigma * np.sqrt(2.0 * np.log(max(n, 2)))

    new_coeffs = [coeffs[0]]  # keep approximation intact
    # Only shrink fine detail levels above ~30 Hz (for fs=1000 Hz, d1: 250-500, d2: 125-250, d3: 62.5-125, d4: 31.25-62.5).
    for idx, d in enumerate(coeffs[1:], start=1):
        detail_level = lvl - idx + 1  # 1 is finest
        if detail_level <= 3:
            if threshold_rule == "bayes":
                var_y = float(np.mean(d**2))
                sigma_x = np.sqrt(max(var_y - sigma**2, 0.0))
                thr = (sigma**2 / sigma_x) if sigma_x > EPS else univ_thr
                thr = min(thr, univ_thr)
            else:
                thr = univ_thr
            new_coeffs.append(pywt.threshold(d, value=thr, mode=mode))
        else:
            new_coeffs.append(d)

    y = pywt.waverec(new_coeffs, wavelet)[: len(x)]
    y = fir_lowpass(y, fs, cutoff_hz=80.0)
    if use_cleanline:
        y = cleanline_multitaper(y, fs, line_freqs=(50.0,))
    else:
        y = iir_notch(y, fs, 50.0, q=30.0)
    return signal.detrend(y, type="linear")


def estimate_dbs_period_samples(
    x: np.ndarray,
    fs: float,
    nominal_freq_hz: float = 130.0,
    search_bw_hz: float = 3.0,
) -> Tuple[float, float]:
    """Sub-bin estimation of exact DBS stimulation period (samples) via high-res FFT.

    Returns ``(period_samples, estimated_freq_hz)``.
    """
    x = np.asarray(x, dtype=float) - np.mean(x)
    n = len(x)
    win = signal.windows.hann(n)
    n_fft = int(2 ** np.ceil(np.log2(max(n * 4, 65536))))
    spec = np.abs(np.fft.rfft(x * win, n=n_fft)) ** 2
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / fs)
    mask = (freqs >= nominal_freq_hz - search_bw_hz) & (freqs <= nominal_freq_hz + search_bw_hz)
    if not np.any(mask):
        return float(fs / nominal_freq_hz), float(nominal_freq_hz)
    sub_f = freqs[mask]
    sub_s = spec[mask]
    k = int(np.argmax(sub_s))
    # Parabolic refinement in log-power around the peak bin.
    if 0 < k < len(sub_s) - 1:
        y0, y1, y2 = np.log(sub_s[k - 1] + EPS), np.log(sub_s[k] + EPS), np.log(sub_s[k + 1] + EPS)
        denom = y0 - 2.0 * y1 + y2
        delta = 0.5 * (y0 - y2) / denom if abs(denom) > EPS else 0.0
        delta = float(np.clip(delta, -0.5, 0.5))
        df = float(sub_f[1] - sub_f[0])
        f_est = float(sub_f[k] + delta * df)
    else:
        f_est = float(sub_f[k])
    return float(fs / f_est), f_est


def remove_dbs_parrm(
    x: np.ndarray,
    fs: float,
    period_samples: float | None = None,
    nominal_freq_hz: float = 130.0,
    half_win_samples: int = 1000,
    skip_samples: int = 20,
    period_half_width: float = 0.04,
) -> np.ndarray:
    """PARRM: Period-based Artifact Reconstruction and Removal Method.

    Implements the linear phase-period filtering algorithm of Dastin-van Rijn
    et al. (Cell Reports Methods, 2021): for each sample ``i``, averages
    samples ``j`` within ``skip_samples < |i - j| <= half_win_samples`` whose
    stimulation phase distance ``min(|(i-j) mod T|, T - |(i-j) mod T|)`` is
    within ``period_half_width * T``, and subtracts that periodic estimate.
    Vectorized as a single 1-D linear FIR convolution (O(N log N) via FFT)!
    """
    x = np.asarray(x, dtype=float)
    n = len(x)
    if period_samples is None:
        period_samples, _ = estimate_dbs_period_samples(x, fs, nominal_freq_hz=nominal_freq_hz)
    t_per = float(period_samples)
    if not np.isfinite(t_per) or t_per <= 1.0:
        return x.copy()

    hw = min(int(half_win_samples), max(10, n // 4))
    sk = min(int(skip_samples), max(1, hw // 4))
    lags = np.arange(-hw, hw + 1, dtype=float)
    abs_lags = np.abs(lags)
    mod_lags = np.mod(abs_lags, t_per)
    phase_dist = np.minimum(mod_lags, t_per - mod_lags)

    # Periodic neighbor mask: same phase within +/- period_half_width * T, outside skip zone.
    in_phase = (abs_lags > sk) & (phase_dist <= period_half_width * t_per)
    if not np.any(in_phase):
        return x.copy()

    kernel = in_phase.astype(float)
    # Normalize with edge-aware denominator so start/end of recording have zero bias.
    ones = np.ones(n, dtype=float)
    num = signal.fftconvolve(x, kernel, mode="same")
    den = signal.fftconvolve(ones, kernel, mode="same")
    artifact = np.divide(num, den, out=np.zeros_like(num), where=den > EPS)
    return x - artifact


def remove_dbs_template_subtraction(
    x: np.ndarray,
    fs: float,
    period_samples: float | None = None,
    nominal_freq_hz: float = 130.0,
    n_phase_bins: int = 32,
    block_sec: float = 5.0,
) -> np.ndarray:
    """Moving-block phase-binned template subtraction (Hashimoto / Sun & Hinrichs style)."""
    x = np.asarray(x, dtype=float)
    n = len(x)
    if period_samples is None:
        period_samples, _ = estimate_dbs_period_samples(x, fs, nominal_freq_hz=nominal_freq_hz)
    t_per = float(period_samples)
    if not np.isfinite(t_per) or t_per <= 1.0:
        return x.copy()

    block = min(n, max(int(round(block_sec * fs)), int(round(t_per * 20))))
    out = x.copy()
    idx_all = np.arange(n, dtype=float)
    phase_bin = np.floor((np.mod(idx_all, t_per) / t_per) * n_phase_bins).astype(int)
    phase_bin = np.clip(phase_bin, 0, n_phase_bins - 1)

    for start in range(0, n, block):
        stop = min(n, start + block)
        seg = x[start:stop]
        bins = phase_bin[start:stop]
        tmpl = np.zeros(n_phase_bins, dtype=float)
        for b in range(n_phase_bins):
            m = bins == b
            if np.any(m):
                tmpl[b] = float(np.median(seg[m]))
        out[start:stop] = seg - tmpl[bins]
    return out
