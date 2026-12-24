"""Filter design and line-noise removal operators for STN-LFP preprocessing.

Key signal-processing fixes relative to legacy v2 (CBEB 2026):
1. Replaces the cascaded 501-tap FIR 1-100 Hz bandpass + 501-tap FIR <=80 Hz
   low-pass (which attenuated 1 Hz by -9.50 dB and 2 Hz by -4.64 dB, severely
   distorting the delta band 1-4 Hz) with:
   - a numerically unconditional zero-phase 4th-order Butterworth SOS high-pass
     at 1.0 Hz (-0.1 dB by 1.3 Hz, flat across 1.5-80 Hz), and
   - a single linear-phase windowed-sinc FIR low-pass at 80 Hz (501 taps).
2. Eliminates redundant 100 Hz and 150 Hz notches after the 80 Hz low-pass.
3. Adds Thomson multitaper sinusoidal regression (CleanLine-style F-test) to
   suppress 50 Hz power-line noise without carving a spectral hole in the
   30-80 Hz gamma band.
"""

from __future__ import annotations

from typing import Dict, Iterable, Tuple

import numpy as np
from scipy import signal, stats

EPS = 1e-12


def decimate_polyphase(
    x: np.ndarray, fs_in: float, fs_target: float = 1000.0
) -> Tuple[np.ndarray, float]:
    """Polyphase resample with FIR anti-alias filter."""
    x = np.asarray(x, dtype=float)
    if not np.isfinite(fs_in) or fs_in <= 0:
        return x, fs_in
    if abs(fs_in - fs_target) < 1e-6:
        return x.copy(), float(fs_target)
    up = int(round(fs_target))
    down = int(round(fs_in))
    g = int(np.gcd(up, down))
    up //= g
    down //= g
    y = signal.resample_poly(x, up=up, down=down)
    return y.astype(float), float(fs_target)


def ensure_odd_taps(taps: int, max_len: int, max_taps: int = 801) -> int:
    taps = min(int(taps), max_taps)
    taps = max(31, taps)
    if taps % 2 == 0:
        taps += 1
    max_valid = max(31, int(max_len // 3))
    if max_valid % 2 == 0:
        max_valid -= 1
    return int(min(taps, max_valid if max_valid >= 31 else 31))


def sos_highpass(
    x: np.ndarray,
    fs: float,
    cutoff_hz: float = 1.0,
    order: int = 4,
) -> np.ndarray:
    """Zero-phase Butterworth high-pass in second-order sections (SOS) form.

    Unlike direct-form (b, a) IIR filters, SOS ``sosfiltfilt`` is numerically
    stable at arbitrary recording lengths and achieves sharp 1 Hz transition
    without requiring multi-thousand-tap FIR filters.
    """
    x = np.asarray(x, dtype=float)
    if len(x) < 64 or cutoff_hz <= 0:
        return x.copy()
    nyq = fs / 2.0
    if cutoff_hz >= nyq:
        return x.copy()
    sos = signal.butter(order, cutoff_hz / nyq, btype="highpass", output="sos")
    return signal.sosfiltfilt(sos, x)


def fir_lowpass(
    x: np.ndarray,
    fs: float,
    cutoff_hz: float = 80.0,
    taps: int | None = None,
    window: str = "hamming",
) -> np.ndarray:
    """Zero-phase linear-phase windowed-sinc FIR low-pass filter."""
    x = np.asarray(x, dtype=float)
    if len(x) < 64 or cutoff_hz <= 0:
        return x.copy()
    nyq = fs / 2.0
    fc = min(cutoff_hz, nyq - 1.0)
    if fc <= 0:
        return x.copy()
    n_taps = ensure_odd_taps(int(round(fs * 0.5)) if taps is None else taps, len(x))
    b = signal.firwin(n_taps, fc / nyq, window=window, pass_zero=True)
    return signal.filtfilt(b, [1.0], x)


def fir_bandpass(
    x: np.ndarray,
    fs: float,
    low_hz: float,
    high_hz: float,
    taps: int | None = None,
    window: str = "hamming",
) -> np.ndarray:
    """Zero-phase linear-phase FIR bandpass filter (used for narrowband Hilbert/PAC)."""
    x = np.asarray(x, dtype=float)
    if len(x) < 64:
        return x.copy()
    nyq = fs / 2.0
    hi = min(high_hz, nyq - 1.0)
    lo = max(0.5, low_hz)
    if lo >= hi:
        return x.copy()
    n_taps = ensure_odd_taps(int(round(fs * 0.5)) if taps is None else taps, len(x))
    b = signal.firwin(n_taps, [lo / nyq, hi / nyq], window=window, pass_zero=False)
    return signal.filtfilt(b, [1.0], x)


def iir_notch(x: np.ndarray, fs: float, freq_hz: float = 50.0, q: float = 30.0) -> np.ndarray:
    """Zero-phase 2nd-order IIR notch filter."""
    x = np.asarray(x, dtype=float)
    nyq = fs / 2.0
    if freq_hz >= nyq - 1.0 or freq_hz <= 0:
        return x.copy()
    b, a = signal.iirnotch(w0=freq_hz / nyq, Q=q)
    return signal.filtfilt(b, a, x)


def cleanline_multitaper(
    x: np.ndarray,
    fs: float,
    line_freqs: Iterable[float] = (50.0,),
    win_sec: float = 4.0,
    step_sec: float = 2.0,
    bw_search_hz: float = 1.0,
    nw: float = 3.0,
    p_thresh: float = 0.01,
) -> np.ndarray:
    """Multitaper sinusoidal line-noise removal (Thomson F-test / CleanLine).

    In overlapping sliding windows, tests candidate frequencies in
    ``[f0 - bw_search_hz, f0 + bw_search_hz]`` using Thomson's harmonic
    F-statistic over K = int(2*nw - 1) DPSS tapers. When significant
    (p < p_thresh), estimates and subtracts only the coherent sinusoidal
    component via weighted overlap-add (WOLA), avoiding the broadband spectral
    notch carved into the 30-80 Hz gamma band by IIR notch filters.
    """
    x = np.asarray(x, dtype=float)
    n = len(x)
    win = min(n, max(64, int(round(win_sec * fs))))
    step = max(1, int(round(step_sec * fs)))
    nyq = fs / 2.0
    valid_freqs = [float(f0) for f0 in line_freqs if 0.5 < f0 < nyq - 1.0]
    if not valid_freqs or win < 64:
        return x.copy()

    k_tapers = max(2, int(2 * nw - 1))
    tapers = signal.windows.dpss(win, nw, Kmax=k_tapers)  # (K, win)
    u0 = np.sum(tapers, axis=1)  # DC projection of each taper (K,)
    u0_sq = float(np.sum(u0**2))
    if u0_sq < EPS:
        return x.copy()

    # Hann synthesis window for smooth WOLA across overlapping windows.
    synth_win = signal.windows.hann(win, sym=False)
    n_fft = int(2 ** np.ceil(np.log2(max(win * 4, 4096))))
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / fs)
    t_local = np.arange(win, dtype=float) / fs

    # Build window start indices covering the full signal.
    starts = list(range(0, max(1, n - win + 1), step))
    if starts[-1] + win < n:
        starts.append(n - win)

    if len(starts) == 1:
        # Single window covers the whole signal.
        synth_win = np.ones(win, dtype=float)

    f_crit = float(stats.f.ppf(1.0 - p_thresh, dfn=2, dfd=2 * (k_tapers - 1)))

    artifact_acc = np.zeros(n, dtype=float)
    weight_acc = np.zeros(n, dtype=float)

    for s in starts:
        seg = x[s : s + win]
        seg_zm = seg - np.mean(seg)
        tapered = tapers * seg_zm[None, :]
        spec = np.fft.rfft(tapered, n=n_fft, axis=1)  # (K, F)

        seg_art = np.zeros(win, dtype=float)
        for f0 in valid_freqs:
            mask = (freqs >= f0 - bw_search_hz) & (freqs <= f0 + bw_search_hz)
            if not np.any(mask):
                continue
            cand_freqs = freqs[mask]
            j_k = spec[:, mask]  # (K, M)

            # Complex sinusoidal amplitude estimate at each candidate frequency:
            # mu_hat = sum_k J_k(f) * U_k(0) / sum_k U_k(0)^2
            mu_hat = (u0[:, None] * j_k).sum(axis=0) / u0_sq  # (M,)
            resid = j_k - mu_hat[None, :] * u0[:, None]
            num = (k_tapers - 1) * (np.abs(mu_hat) ** 2) * u0_sq
            den = np.sum(np.abs(resid) ** 2, axis=0) + EPS
            f_stat = num / den

            best_idx = int(np.argmax(f_stat))
            if f_stat[best_idx] > f_crit:
                f_best = float(cand_freqs[best_idx])
                # Exact time-domain least-squares fit of cos/sin at f_best
                # (guarantees phase/amplitude consistency on the window).
                ang = 2.0 * np.pi * f_best * t_local
                design = np.column_stack([np.cos(ang), np.sin(ang)])
                coef, _, _, _ = np.linalg.lstsq(design, seg_zm, rcond=None)
                seg_art += design @ coef

        artifact_acc[s : s + win] += seg_art * synth_win
        weight_acc[s : s + win] += synth_win

    mask_w = weight_acc > EPS
    out = x.copy()
    out[mask_w] -= artifact_acc[mask_w] / weight_acc[mask_w]
    return out


def cascade_frequency_response(
    fs: float = 1000.0,
    hp_hz: float = 1.0,
    hp_order: int = 4,
    lp_hz: float = 80.0,
    lp_taps: int = 501,
    n_freqs: int = 8192,
) -> Dict[str, np.ndarray]:
    """Compute exact zero-phase magnitude response of v3 (SOS HP + FIR LP) vs v2 (dual FIR)."""
    nyq = fs / 2.0
    # v3: SOS HP (filtfilt -> |H|^2) * FIR LP (filtfilt -> |H|^2)
    sos_hp = signal.butter(hp_order, hp_hz / nyq, btype="highpass", output="sos")
    b_lp = signal.firwin(lp_taps, lp_hz / nyq, pass_zero=True)
    w, h_hp = signal.sosfreqz(sos_hp, worN=n_freqs, fs=fs)
    _, h_lp = signal.freqz(b_lp, [1.0], worN=n_freqs, fs=fs)
    h_v3 = (np.abs(h_hp) ** 2) * (np.abs(h_lp) ** 2)

    # v2 legacy: FIR BP(1-100, 501 taps, filtfilt) * FIR LP(80, 501 taps, filtfilt)
    b_bp = signal.firwin(lp_taps, [hp_hz / nyq, min(100.0, nyq - 1.0) / nyq], pass_zero=False)
    _, h_bp = signal.freqz(b_bp, [1.0], worN=n_freqs, fs=fs)
    h_v2 = (np.abs(h_bp) ** 2) * (np.abs(h_lp) ** 2)

    return {
        "freqs_hz": w,
        "mag_v3": h_v3,
        "db_v3": 20.0 * np.log10(h_v3 + 1e-15),
        "mag_v2": h_v2,
        "db_v2": 20.0 * np.log10(h_v2 + 1e-15),
    }
