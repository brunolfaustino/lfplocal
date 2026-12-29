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
7. ``remove_dbs_smarta``: Shrinkage and Manifold-based Artifact Removal using
   Template Adaptation (Liu, Chen, ..., & Hau-Tieng Wu, J. Neurosci. Methods,
   2024) — pulse-epoch extraction, Gavish-Donoho optimal singular-value
   shrinkage, and k-NN manifold-weighted template subtraction.
8. ``vmd_decompose`` / ``clean_vmd_denoise``: Variational Mode Decomposition
   (Dragomiretskiy & Zosso, IEEE Trans. Signal Process., 2014) via ADMM in the
   frequency domain with physiological passband mode selection.
9. ``clean_swt_bayes``: Stationary Wavelet Transform (shift-invariant) denoising
   with BayesShrink soft thresholding (Coifman & Donoho 1995; Chang et al. 2000).
10. ``remove_dbs_ssa`` / ``clean_ssa_denoise``: Singular Spectrum Analysis (SSA)
    on a Hankel trajectory matrix removing dominant narrowband/artifact SVD
    components without requiring a stimulation trigger.
11. ``remove_dbs_adaptive_comb``: Real-time adaptive harmonic comb / LMS
    sinusoidal canceller tracking the stimulation fundamental and harmonics.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np
import pandas as pd
import pywt
from scipy import signal
from sklearn.neighbors import NearestNeighbors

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


def _optimal_sv_shrinkage_fro(s: np.ndarray, m: int, n: int) -> np.ndarray:
    """Gavish-Donoho (IEEE Trans. Inf. Theory 2017) optimal Frobenius SV shrinker."""
    s = np.asarray(s, dtype=float)
    if len(s) == 0:
        return s
    beta = float(min(m, n)) / float(max(m, n))
    # Empirical noise level via median singular value and Marchenko-Pastur median.
    # Accurate polynomial approximation to MP median mu_beta (Gavish & Donoho 2014):
    # omega(beta) = 0.56*beta^3 - 0.95*beta^2 + 1.82*beta + 1.43 gives threshold / s_med,
    # while bulk upper edge is (1 + sqrt(beta)) * sigma * sqrt(max(m, n)).
    omega = 0.56 * (beta**3) - 0.95 * (beta**2) + 1.82 * beta + 1.43
    s_med = float(np.median(s))
    if s_med <= EPS:
        return s.copy()
    bulk_edge = (omega / (1.0 + np.sqrt(beta) + EPS)) * (1.0 + np.sqrt(beta)) * s_med
    # Scale y = s / (sigma * sqrt(max(m, n))), where bulk edge is 1 + sqrt(beta).
    scale = bulk_edge / (1.0 + np.sqrt(beta) + EPS)
    y = s / (scale + EPS)
    edge = 1.0 + np.sqrt(beta)
    out = np.zeros_like(s)
    keep = y > edge
    if np.any(keep):
        yk = y[keep]
        # Frobenius optimal shrinker: eta*(y) = (1/y) * sqrt((y^2 - beta - 1)^2 - 4*beta)
        inside = np.maximum((yk**2 - beta - 1.0) ** 2 - 4.0 * beta, 0.0)
        out[keep] = (scale / yk) * np.sqrt(inside)
    return out


def remove_dbs_smarta(
    x: np.ndarray,
    fs: float,
    nominal_freq_hz: float = 130.0,
    k_neighbors: int = 20,
    max_rank: int = 12,
    pulse_margin_frac: float = 0.12,
) -> np.ndarray:
    """SMARTA: Shrinkage and Manifold-based Artifact Removal using Template Adaptation.

    Implements the manifold-denoising DBS artifact removal pipeline of Liu,
    Chen, ..., and Hau-Tieng Wu (J. Neurosci. Methods, 2024):
    1. Detects stimulation pulse peaks on a high-pass (>80 Hz) view so
       uncontaminated DBS-OFF margins (e.g., 0-10 s and 50-60 s in nm001029)
       remain untouched.
    2. Extracts pulse-centered epochs of length M = round(T_stim * (1 + 2*margin)).
    3. Applies SVD with Gavish-Donoho optimal singular-value shrinkage to form
       low-dimensional manifold embeddings of the pulse morphologies (capturing
       non-stationary pulse drift and multi-pulse subharmonic cycles).
    4. Estimates each pulse's individualized template as a Gaussian-kernel
       weighted average over its k nearest manifold neighbors (excluding self)
       and subtracts it via smooth overlap-add blending.
    """
    x = np.asarray(x, dtype=float)
    n = len(x)
    nyq = fs / 2.0
    if n < 256 or nominal_freq_hz >= nyq - 5.0:
        return x.copy()

    # High-pass view isolates sharp stimulation pulses from slow physiological LFP.
    hp_fc = min(80.0, 0.6 * nominal_freq_hz)
    sos_hp = signal.butter(4, hp_fc / nyq, btype="highpass", output="sos")
    x_hp = signal.sosfiltfilt(sos_hp, x - np.median(x))

    # Estimate nominal period in samples (allow wide search around nominal_freq_hz).
    period_est, f_est = estimate_dbs_period_samples(
        x_hp, fs, nominal_freq_hz=nominal_freq_hz, search_bw_hz=5.0
    )
    t_per = float(period_est)
    if not np.isfinite(t_per) or t_per < 4.0:
        return x.copy()

    # Detect individual stimulation pulse peaks using robust amplitude threshold.
    abs_hp = np.abs(x_hp)
    p99 = float(np.percentile(abs_hp, 99.5))
    p50 = float(np.median(abs_hp))
    if p99 < 4.0 * (p50 + EPS):
        return x.copy()  # no prominent stimulation pulse train present

    min_dist = max(2, int(round(0.75 * t_per)))
    # Choose polarity with stronger peak excursions for consistent alignment.
    pos_max = float(np.percentile(x_hp, 99.9))
    neg_max = float(np.percentile(-x_hp, 99.9))
    detect_sig = x_hp if pos_max >= neg_max else -x_hp
    peak_thr = max(0.25 * max(pos_max, neg_max), 5.0 * (p50 / MAD_SCALE + EPS))
    peaks, _ = signal.find_peaks(detect_sig, height=peak_thr, distance=min_dist)
    if len(peaks) < max(10, k_neighbors + 2):
        return x.copy()

    # Use median inter-peak interval as exact empirical pulse spacing.
    ipi = np.diff(peaks)
    valid_ipi = ipi[(ipi >= 0.7 * t_per) & (ipi <= 1.3 * t_per)]
    t_emp = float(np.median(valid_ipi)) if len(valid_ipi) >= 5 else t_per

    half_core = int(round(0.5 * t_emp))
    pad = max(1, int(round(pulse_margin_frac * t_emp)))
    half_win = half_core + pad
    win_len = 2 * half_win + 1

    # Filter peaks with full window inside signal bounds.
    valid_p = peaks[(peaks >= half_win) & (peaks < n - half_win)]
    n_pulses = len(valid_p)
    if n_pulses < max(10, k_neighbors + 2):
        return x.copy()

    # Build pulse-epoch matrices:
    # - epochs_hp (>80 Hz): pure hardware pulse morphology for manifold embedding
    #   (prevents k-NN from matching and accidentally subtracting 1-80 Hz LFP!).
    # - epochs_ac (>2 Hz): full AC waveform averaged across hardware-matched
    #   neighbors so both >80 Hz pulses and subharmonic offsets (e.g. 42.75 Hz)
    #   are subtracted while uncorrelated 1-80 Hz LFP averages out as 1/sqrt(k).
    sos_base = signal.butter(2, min(2.0, 0.05 * nominal_freq_hz) / nyq, btype="highpass", output="sos")
    x_ac = signal.sosfiltfilt(sos_base, x - float(np.median(x)))

    offsets = np.arange(-half_win, half_win + 1, dtype=int)
    idx_mat = valid_p[:, None] + offsets[None, :]
    epochs_hp = x_hp[idx_mat]  # (K, M)
    epochs_ac = x_ac[idx_mat]  # (K, M)

    # SVD + Gavish-Donoho optimal singular-value shrinkage on >80 Hz pulse morphology.
    u, s, _ = np.linalg.svd(epochs_hp, full_matrices=False)
    s_shrunk = _optimal_sv_shrinkage_fro(s, epochs_hp.shape[0], epochs_hp.shape[1])
    active_r = int(np.sum(s_shrunk > EPS))
    r = max(2, min(max_rank, active_r if active_r >= 2 else min(4, len(s))))
    if active_r >= 2:
        emb = u[:, :r] * s_shrunk[:r]
    else:
        emb = u[:, :r] * s[:r]

    # k-NN graph on the shrunk manifold, excluding immediate temporal neighbors
    # (|i - j| < temporal_guard) so physiological LFP phase is uncorrelated
    # across manifold neighbors while the repeating DBS artifact adds coherently.
    temporal_guard = min(30, max(5, n_pulses // 20))
    k_eff = min(int(k_neighbors), max(1, n_pulses - 2 * temporal_guard - 1))
    k_query = min(n_pulses, k_eff + 2 * temporal_guard + 2)
    nn = NearestNeighbors(n_neighbors=k_query, algorithm="auto", metric="euclidean")
    nn.fit(emb)
    dists, indices = nn.kneighbors(emb)

    nb_idx = np.empty((n_pulses, k_eff), dtype=int)
    nb_dists = np.empty((n_pulses, k_eff), dtype=float)
    for i in range(n_pulses):
        row_idx = indices[i]
        row_d = dists[i]
        valid = np.abs(row_idx - i) >= temporal_guard
        sel_idx = row_idx[valid][:k_eff]
        sel_d = row_d[valid][:k_eff]
        if len(sel_idx) < k_eff:
            # Fallback if signal is very short: use nearest non-self neighbors.
            valid_ns = row_idx != i
            sel_idx = row_idx[valid_ns][:k_eff]
            sel_d = row_d[valid_ns][:k_eff]
        nb_idx[i] = sel_idx
        nb_dists[i] = sel_d

    # Adaptive Gaussian kernel bandwidth per pulse (local scale = median neighbor distance).
    sigma = np.median(nb_dists, axis=1, keepdims=True) + EPS
    weights = np.exp(-0.5 * (nb_dists / sigma) ** 2)
    weights /= np.sum(weights, axis=1, keepdims=True) + EPS

    # Manifold-denoised artifact template for every pulse.
    templates = np.einsum("ij,ijk->ik", weights, epochs_ac[nb_idx])  # (K, M)

    # Overlap-add subtraction with smooth cosine taper on the overlap margin only.
    taper = np.ones(win_len, dtype=float)
    if pad > 0:
        ramp = 0.5 * (1.0 - np.cos(np.pi * np.arange(1, 2 * pad + 1) / (2 * pad + 1)))
        taper[: 2 * pad] = ramp
        taper[-2 * pad :] = ramp[::-1]

    art_acc = np.zeros(n, dtype=float)
    w_acc = np.zeros(n, dtype=float)
    for p_idx, tmpl in zip(valid_p, templates):
        s0 = p_idx - half_win
        e0 = p_idx + half_win + 1
        art_acc[s0:e0] += tmpl * taper
        w_acc[s0:e0] += taper

    out = x.copy()
    active = w_acc > EPS
    out[active] -= art_acc[active] / w_acc[active]
    return out


def vmd_decompose(
    x: np.ndarray,
    k_modes: int = 6,
    alpha: float = 2000.0,
    tau: float = 0.0,
    dc_first: bool = False,
    tol: float = 1e-6,
    max_iter: int = 150,
) -> Tuple[np.ndarray, np.ndarray]:
    """Variational Mode Decomposition (Dragomiretskiy & Zosso, IEEE TSP 2014).

    Implements Algorithm 2 (ADMM in the frequency domain with mirrored edges).
    Returns ``(modes, center_freqs_norm)`` where ``modes`` has shape
    ``(k_modes, len(x))`` and ``center_freqs_norm`` are in ``[0, 0.5]`` cycles/sample.
    """
    x = np.asarray(x, dtype=float)
    n = len(x)
    if n < 16:
        return np.zeros((k_modes, n), dtype=float), np.zeros(k_modes, dtype=float)

    # Mirror signal symmetrically at both boundaries (Dragomiretskiy & Zosso Sec. III-B).
    half = n // 2
    f_mirror = np.concatenate([x[:half][::-1], x, x[n - half :][::-1]])
    t_len = len(f_mirror)
    freqs = np.fft.fftfreq(t_len, d=1.0)  # [-0.5, 0.5)
    pos_mask = freqs >= 0.0
    pos_freqs = freqs[pos_mask]

    f_hat = np.fft.fft(f_mirror)
    f_hat_plus = f_hat.copy()
    f_hat_plus[~pos_mask] = 0.0

    # Initialize center frequencies uniformly across [0, 0.5].
    omega = np.linspace(0.0 if dc_first else 0.5 / (k_modes + 1), 0.45, k_modes)
    u_hat = np.zeros((k_modes, t_len), dtype=np.complex128)
    lam_hat = np.zeros(t_len, dtype=np.complex128)
    sum_u = np.zeros(t_len, dtype=np.complex128)

    for _ in range(max_iter):
        u_prev = u_hat.copy()
        for k in range(k_modes):
            sum_u -= u_hat[k]
            denom = 1.0 + 2.0 * alpha * ((freqs - omega[k]) ** 2)
            u_hat[k] = (f_hat_plus - sum_u + 0.5 * lam_hat) / denom
            u_hat[k, ~pos_mask] = 0.0
            sum_u += u_hat[k]
            if not (dc_first and k == 0):
                p_k = np.abs(u_hat[k, pos_mask]) ** 2
                p_sum = float(np.sum(p_k))
                if p_sum > EPS:
                    omega[k] = float(np.sum(pos_freqs * p_k) / p_sum)
        if tau > 0.0:
            lam_hat = lam_hat + tau * (f_hat_plus - sum_u)

        diff = float(np.sum(np.abs(u_hat - u_prev) ** 2)) / (float(np.sum(np.abs(u_prev) ** 2)) + EPS)
        if diff < tol:
            break

    # Reconstruct real time-domain modes and trim mirrored boundaries.
    modes = np.empty((k_modes, n), dtype=float)
    for k in range(k_modes):
        # Multiply positive spectrum by 2 (except DC/Nyquist) -> real part of IFFT.
        u_full = 2.0 * u_hat[k]
        u_full[0] *= 0.5
        if t_len % 2 == 0:
            u_full[t_len // 2] *= 0.5
        rec = np.real(np.fft.ifft(u_full))
        modes[k] = rec[half : half + n]

    order = np.argsort(omega)
    return modes[order], omega[order]


def clean_vmd_denoise(
    x: np.ndarray,
    fs: float,
    k_modes: int = 8,
    alpha: float = 2000.0,
    hp_hz: float = 1.0,
    lp_hz: float = 80.0,
    line_freq_hz: float = 50.0,
    sub_chunk_sec: float = 10.0,
) -> np.ndarray:
    """Single-channel VMD denoising baseline (Dragomiretskiy & Zosso, IEEE TSP 2014).

    Decomposes localized sub-chunks into K band-limited intrinsic modes via VMD,
    discards out-of-band drift (<hp_hz), high-frequency artifact (>lp_hz), and
    narrowband line-noise modes (within +/-1.5 Hz of line_freq_hz), and
    reconstructs the physiological passband signal.
    """
    x = np.asarray(x, dtype=float) - float(np.median(x))
    n = len(x)
    step = min(n, max(256, int(round(sub_chunk_sec * fs))))
    out = np.zeros(n, dtype=float)
    for s in range(0, n, step):
        e = min(n, s + step)
        seg = x[s:e]
        if len(seg) < 64:
            out[s:e] = seg
            continue
        modes, omegas = vmd_decompose(seg, k_modes=k_modes, alpha=alpha, max_iter=120)
        f_centers = omegas * fs
        keep = (
            (f_centers >= hp_hz)
            & (f_centers <= lp_hz)
            & (np.abs(f_centers - line_freq_hz) > 1.5)
        )
        if np.any(keep):
            rec = np.sum(modes[keep], axis=0)
        else:
            rec = np.zeros_like(seg)
        out[s:e] = rec
    # Final band-limiting guard so PSD comparison over 1-80 Hz is fair.
    out = sos_highpass(out, fs, cutoff_hz=hp_hz, order=4)
    out = fir_lowpass(out, fs, cutoff_hz=lp_hz)
    return signal.detrend(out, type="linear")


def clean_swt_bayes(
    x: np.ndarray,
    fs: float,
    wavelet: str = "sym4",
    level: int = 4,
    mode: str = "soft",
    use_cleanline: bool = True,
) -> np.ndarray:
    """Shift-invariant Stationary Wavelet Transform (SWT) BayesShrink denoiser.

    Unlike decimated DWT, SWT avoids shift-variance artifacts around sharp
    transients. Applies BayesShrink thresholding to detail levels above ~30 Hz.
    """
    x = np.asarray(x, dtype=float) - float(np.median(x))
    n = len(x)
    y = sos_highpass(x, fs, cutoff_hz=1.0, order=4)
    # SWT requires signal length divisible by 2**level; pad symmetrically on the right.
    max_lvl = max(1, min(level, pywt.swt_max_level(n)))
    mult = 2**max_lvl
    pad_len = (mult - (n % mult)) % mult
    if pad_len > 0:
        y_pad = np.pad(y, (0, pad_len), mode="reflect")
    else:
        y_pad = y
    coeffs = pywt.swt(y_pad, wavelet, level=max_lvl)
    # coeffs is ordered [(cA_L, cD_L), ..., (cA_1, cD_1)]
    d1 = coeffs[-1][1]
    sigma = float(np.median(np.abs(d1 - np.median(d1)))) / MAD_SCALE + EPS
    univ_thr = sigma * np.sqrt(2.0 * np.log(max(len(y_pad), 2)))

    new_coeffs = []
    for idx, (c_a, c_d) in enumerate(coeffs):
        detail_level = max_lvl - idx  # 1 is finest
        if detail_level <= 3:
            var_y = float(np.mean(c_d**2))
            sigma_x = np.sqrt(max(var_y - sigma**2, 0.0))
            thr = (sigma**2 / sigma_x) if sigma_x > EPS else univ_thr
            thr = min(thr, univ_thr)
            c_d_new = pywt.threshold(c_d, value=thr, mode=mode)
        else:
            c_d_new = c_d
        new_coeffs.append((c_a, c_d_new))

    rec = pywt.iswt(new_coeffs, wavelet)[:n]
    rec = fir_lowpass(rec, fs, cutoff_hz=80.0)
    if use_cleanline:
        rec = cleanline_multitaper(rec, fs, line_freqs=(50.0,))
    else:
        rec = iir_notch(rec, fs, 50.0, q=30.0)
    return signal.detrend(rec, type="linear")


def remove_dbs_ssa(
    x: np.ndarray,
    fs: float,
    window_len: int = 80,
    n_components: int = 10,
    block_sec: float = 2.0,
    stim_band_hz: Tuple[float, float] = (80.0, 450.0),
    frac_threshold: float = 0.55,
) -> np.ndarray:
    """Trigger-free Singular Spectrum Analysis (SSA) artifact removal on a Hankel matrix.

    Within short blocks, embeds the 1-D signal into a Hankel trajectory matrix
    of window length ``L = window_len``, decomposes via SVD, and suppresses
    leading singular components whose spectral energy is dominated by the
    high-frequency stimulation band (``stim_band_hz``). Reconstructs via
    exact diagonal averaging.
    """
    x = np.asarray(x, dtype=float)
    n = len(x)
    nyq = fs / 2.0
    if n < 256 or stim_band_hz[0] >= nyq:
        return x.copy()

    # Work at decimated intermediate rate if fs is extremely high (>4096 Hz) for tractability.
    if fs > 4096.0:
        # Operate directly on native blocks sized to ~0.08 s window to stay fast & exact.
        win_sec = 0.25
        step = max(256, int(round(win_sec * fs)))
        L = min(120, max(40, int(round(fs / 130.0 * 0.7))))
    else:
        step = min(n, max(256, int(round(block_sec * fs))))
        L = min(int(window_len), max(20, step // 6))

    out = np.zeros(n, dtype=float)
    f_lo = stim_band_hz[0]
    f_hi = min(stim_band_hz[1], nyq - 1.0)

    def _diag_avg(mat: np.ndarray) -> np.ndarray:
        l_rows, k_cols = mat.shape
        m_len = l_rows + k_cols - 1
        rec = np.zeros(m_len, dtype=float)
        cnt = np.zeros(m_len, dtype=float)
        for i in range(l_rows):
            rec[i : i + k_cols] += mat[i]
            cnt[i : i + k_cols] += 1.0
        return rec / np.maximum(cnt, 1.0)

    for s in range(0, n, step):
        e = min(n, s + step)
        seg = x[s:e]
        m = len(seg)
        if m < L * 3:
            out[s:e] = seg
            continue
        mu = float(np.median(seg))
        seg_zm = seg - mu
        k_cols = m - L + 1
        # Strided Hankel view (zero-copy until SVD).
        hankel = np.lib.stride_tricks.sliding_window_view(seg_zm, L).T  # (L, K)
        # Randomized/exact compact SVD via covariance eigendecomposition (L x L, ultra fast).
        cov = (hankel @ hankel.T) / float(k_cols)
        eigvals, eigvecs = np.linalg.eigh(cov)
        order = np.argsort(eigvals)[::-1]
        eigvals = np.maximum(eigvals[order], 0.0)
        eigvecs = eigvecs[:, order]

        n_chk = min(int(n_components), L)
        keep_mask = np.ones(L, dtype=bool)
        freqs_l = np.fft.rfftfreq(max(L * 4, 256), d=1.0 / fs)
        stim_m = (freqs_l >= f_lo) & (freqs_l <= f_hi)
        phys_m = (freqs_l >= 1.0) & (freqs_l < f_lo)
        for r in range(n_chk):
            if eigvals[r] <= EPS:
                break
            u_r = eigvecs[:, r]
            spec_r = np.abs(np.fft.rfft(u_r, n=max(L * 4, 256))) ** 2
            e_stim = float(np.sum(spec_r[stim_m]))
            e_tot = e_stim + float(np.sum(spec_r[phys_m])) + EPS
            if (e_stim / e_tot) >= frac_threshold:
                keep_mask[r] = False

        if np.all(keep_mask):
            out[s:e] = seg
        else:
            u_keep = eigvecs[:, keep_mask]
            # Reconstruct only kept subspace: U_k U_k^T H
            h_clean = u_keep @ (u_keep.T @ hankel)
            out[s:e] = _diag_avg(h_clean) + mu
    return out


def remove_dbs_adaptive_comb(
    x: np.ndarray,
    fs: float,
    nominal_freq_hz: float = 130.0,
    n_harmonics: int = 3,
    mu: float = 0.002,
    include_line_hz: float | None = 50.0,
) -> np.ndarray:
    """Strictly causal adaptive harmonic comb / LMS sinusoidal canceller.

    Tracks the stimulation fundamental (and harmonics up to Nyquist, plus
    optional power-line frequency) using normalized LMS quadrature oscillators.
    """
    x = np.asarray(x, dtype=float)
    n = len(x)
    nyq = fs / 2.0
    if n < 64:
        return x.copy()

    freqs_track = []
    if nominal_freq_hz > 0.5 and nominal_freq_hz < nyq - 2.0:
        _, f_est = estimate_dbs_period_samples(
            x - np.median(x), fs, nominal_freq_hz=nominal_freq_hz, search_bw_hz=5.0
        )
        for h in range(1, n_harmonics + 1):
            fh = h * f_est
            if fh < nyq - 2.0:
                freqs_track.append(fh)
    if include_line_hz is not None and 0.5 < include_line_hz < nyq - 1.0:
        freqs_track.append(float(include_line_hz))

    if not freqs_track:
        return x.copy()

    t = np.arange(n, dtype=float) / fs
    n_osc = len(freqs_track)
    ref = np.empty((n, 2 * n_osc), dtype=float)
    for k, f0 in enumerate(freqs_track):
        ang = 2.0 * np.pi * f0 * t
        ref[:, 2 * k] = np.cos(ang)
        ref[:, 2 * k + 1] = np.sin(ang)

    # Stability bound: mu < 2 / n_osc; scale gently for NLMS-like robustness.
    step = float(min(mu, 0.25 / max(1, n_osc)))
    w = np.zeros(2 * n_osc, dtype=float)
    y = np.empty(n, dtype=float)
    for i in range(n):
        ri = ref[i]
        e = x[i] - float(np.dot(w, ri))
        y[i] = e
        w += step * e * ri
    return y
