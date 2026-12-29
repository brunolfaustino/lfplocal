"""Ground-truth synthetic STN-LFP generator and comparative benchmark suite.

Generates realistic multi-minute synthetic STN-LFP recordings with exact known
parameters:
- Aperiodic 1/f^chi fractal background (controllable exponent ``chi``)
- Narrowband periodic beta oscillation with known center frequency ``f_beta``,
  bandwidth ``bw_beta``, and true periodic power
- Ground-truth beta-phase to gamma-amplitude coupling (PAC)
- Controlled artifact injection regimes:
  1. ``clean``: pure physiological LFP (measures zero-artifact bias)
  2. ``spikes_drift``: high-amplitude impulsive spikes + DC steps + slow drift
     in a localized mid-record window (tests filter ringing and distant leakage)
  3. ``line_emg``: 50 Hz power-line harmonics + transient 35-80 Hz EMG bursts
     (tests CleanLine vs IIR notch and gamma/PAC preservation)
  4. ``dbs_130hz``: high-amplitude 130 Hz biphasic DBS stimulation pulse train
     with realistic timing jitter + harmonics at native fs=2048 Hz (tests
     PARRM, Template Subtraction, polyphase anti-aliasing, and v3)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Literal, Tuple

import numpy as np
from scipy import signal

from lfplocal.baselines import (
    clean_cbeb_v2,
    clean_hampel,
    clean_swt_bayes,
    clean_vmd_denoise,
    clean_wavelet_denoise,
    clean_whole_sos_iir,
    remove_dbs_adaptive_comb,
    remove_dbs_parrm,
    remove_dbs_smarta,
    remove_dbs_ssa,
    remove_dbs_template_subtraction,
)
from lfplocal.filters import decimate_polyphase, fir_bandpass
from lfplocal.pac import compute_pac_zscore
from lfplocal.pipeline import (
    PipelineConfig,
    preprocess_causal_streaming,
    preprocess_chunk_v3,
    preprocess_recording_v3,
)
from lfplocal.spectral import (
    compute_multitaper_psd,
    compute_welch_psd_masked,
    decompose_irasa,
    fit_aperiodic_periodic_fooof,
    parabolic_peak_frequency,
)

Regime = Literal["clean", "spikes_drift", "line_emg", "dbs_130hz"]


@dataclass
class SyntheticLFP:
    signal_clean: np.ndarray
    signal_noisy: np.ndarray
    fs: float
    duration_s: float
    true_exponent: float
    true_beta_freq_hz: float
    true_pac_strength: float
    regime: str
    injected_window_idx: int  # 60 s window index carrying localized artifacts


def generate_pink_noise(n: int, fs: float, exponent: float, rng: np.random.Generator) -> np.ndarray:
    """Generate exact 1/f^exponent colored Gaussian noise via spectral shaping."""
    white = rng.standard_normal(n)
    spec = np.fft.rfft(white)
    freqs = np.fft.rfftfreq(n, d=1.0 / fs)
    scale = np.zeros_like(freqs)
    pos = freqs >= 0.5
    scale[pos] = freqs[pos] ** (-0.5 * exponent)
    scale[(freqs > 0) & (freqs < 0.5)] = 0.5 ** (-0.5 * exponent)
    shaped = np.fft.irfft(spec * scale, n=n)
    shaped = shaped - np.mean(shaped)
    return shaped / (np.std(shaped) + 1e-12)


def generate_synthetic_lfp(
    duration_s: float = 180.0,
    fs: float = 1000.0,
    exponent: float = 1.6,
    beta_freq_hz: float = 21.3,
    beta_bw_hz: float = 3.0,
    beta_snr: float = 0.75,
    pac_strength: float = 0.45,
    regime: Regime = "clean",
    seed: int = 42,
) -> SyntheticLFP:
    """Synthesize a multi-chunk STN-LFP trace with known ground truth."""
    rng = np.random.default_rng(seed)
    n = int(round(duration_s * fs))
    t = np.arange(n, dtype=float) / fs

    # 1. Aperiodic 1/f^exponent background (unit SD).
    bg = generate_pink_noise(n, fs, exponent=exponent, rng=rng)

    # 2. Narrowband stochastic beta oscillation (filtered white noise -> realistic bursts).
    nyq = fs / 2.0
    lo_b = max(1.0, beta_freq_hz - beta_bw_hz / 2.0)
    hi_b = min(nyq - 1.0, beta_freq_hz + beta_bw_hz / 2.0)
    sos_b = signal.butter(4, [lo_b / nyq, hi_b / nyq], btype="bandpass", output="sos")
    beta_osc = signal.sosfiltfilt(sos_b, rng.standard_normal(n))
    beta_osc = (beta_osc / (np.std(beta_osc) + 1e-12)) * beta_snr

    # 3. Gamma carrier modulated by beta phase (ground-truth PAC).
    beta_phase = np.angle(signal.hilbert(beta_osc))
    sos_g = signal.butter(4, [55.0 / nyq, min(78.0, nyq - 2.0) / nyq], btype="bandpass", output="sos")
    gamma_base = signal.sosfiltfilt(sos_g, rng.standard_normal(n))
    gamma_base = gamma_base / (np.std(gamma_base) + 1e-12)
    mod_env = 1.0 + pac_strength * np.cos(beta_phase)
    gamma_sig = 0.18 * mod_env * gamma_base

    # Clean ground-truth physiological LFP (band-limited 1-80 Hz reference).
    clean = bg + beta_osc + gamma_sig
    noisy = clean.copy()
    inj_win = 1 if duration_s >= 180.0 else 0  # mid-record 60 s chunk

    if regime == "spikes_drift":
        # Add slow linear + sinusoidal baseline drift across the whole recording.
        noisy += 1.2 * (t / duration_s) + 0.6 * np.sin(2.0 * np.pi * 0.08 * t)
        # Inject impulsive spikes + 1.5 s burst + DC step inside mid-record chunk ONLY.
        c0 = int(inj_win * 60.0 * fs)
        c1 = min(n, c0 + int(60.0 * fs))
        # 15 sharp high-amplitude spikes (12-25 SD)
        spike_pos = rng.integers(c0 + int(2 * fs), c1 - int(2 * fs), size=15)
        for p in spike_pos:
            amp = rng.choice([-1.0, 1.0]) * rng.uniform(12.0, 25.0)
            noisy[p] += amp
            if p + 1 < n:
                noisy[p + 1] -= 0.5 * amp
        # Localized 2 s burst + DC step inside injected chunk
        b_start = c0 + int(28.0 * fs)
        b_end = min(n, b_start + int(2.0 * fs))
        noisy[b_start:b_end] += 10.0 * rng.standard_normal(b_end - b_start) + 6.0

    elif regime == "line_emg":
        # Strong 50 Hz line noise (+ 100 Hz harmonic if below Nyquist) + transient EMG bursts.
        noisy += 1.8 * np.sin(2.0 * np.pi * 50.0 * t + 0.7)
        if 100.0 < nyq - 5.0:
            noisy += 0.9 * np.sin(2.0 * np.pi * 100.0 * t + 1.3)
        sos_emg = signal.butter(4, [38.0 / nyq, min(78.0, nyq - 2.0) / nyq], btype="bandpass", output="sos")
        emg = signal.sosfiltfilt(sos_emg, rng.standard_normal(n))
        emg = emg / (np.std(emg) + 1e-12)
        # Two 3 s high-amplitude EMG bursts in mid-record chunk.
        c0 = int(inj_win * 60.0 * fs)
        for offset in (12.0, 38.0):
            s0 = c0 + int(offset * fs)
            s1 = min(n, s0 + int(3.0 * fs))
            noisy[s0:s1] += 3.5 * emg[s0:s1]

    elif regime == "dbs_130hz":
        # Realistic biphasic 130 Hz DBS pulse train with slight crystal clock offset (130.12 Hz)
        # + harmonic content + 50 Hz line noise + sparse movement spikes.
        f_dbs = 130.12
        period = fs / f_dbs
        pulse_times = np.arange(0.0, n - 5, period)
        dbs_art = np.zeros(n, dtype=float)
        for pt in pulse_times:
            idx = int(round(pt))
            if 1 <= idx < n - 3:
                # Sharp biphasic pulse with subtle jittered sub-sample amplitude
                frac = pt - idx
                dbs_art[idx] += 18.0 * (1.0 - 0.15 * abs(frac))
                dbs_art[idx + 1] -= 15.0 * (1.0 - 0.15 * abs(frac))
                dbs_art[idx + 2] -= 3.0
        # Slight low-frequency electrochemical recharge modulation (creates realistic subharmonic stress).
        noisy += dbs_art + 0.8 * np.sin(2.0 * np.pi * 50.0 * t + 0.4)
        # Plus 6 sharp transients inside mid-record chunk.
        c0 = int(inj_win * 60.0 * fs)
        c1 = min(n, c0 + int(60.0 * fs))
        for p in rng.integers(c0 + int(2 * fs), c1 - int(2 * fs), size=6):
            noisy[p] += rng.choice([-1.0, 1.0]) * 18.0

    return SyntheticLFP(
        signal_clean=clean,
        signal_noisy=noisy,
        fs=fs,
        duration_s=duration_s,
        true_exponent=exponent,
        true_beta_freq_hz=beta_freq_hz,
        true_pac_strength=pac_strength,
        regime=regime,
        injected_window_idx=inj_win,
    )


def _eval_window_metrics(
    x: np.ndarray,
    fs: float,
    artifact_mask: np.ndarray | None = None,
    use_multitaper: bool = True,
) -> Dict[str, float]:
    """Evaluate Delta, Beta, Gamma, continuous peak freq, 1/f exponent, and PAC on a 60 s window."""
    if use_multitaper:
        f, p = compute_multitaper_psd(x, fs, artifact_mask=artifact_mask)
    else:
        f, p = compute_welch_psd_masked(x, fs, artifact_mask=artifact_mask)

    den_m = (f >= 1.0) & (f <= 80.0)
    den = float(np.trapezoid(p[den_m], f[den_m])) + 1e-12
    delta = float(np.trapezoid(p[(f >= 1.0) & (f <= 4.0)], f[(f >= 1.0) & (f <= 4.0)])) / den
    beta = float(np.trapezoid(p[(f >= 13.0) & (f <= 30.0)], f[(f >= 13.0) & (f <= 30.0)])) / den
    gamma = float(np.trapezoid(p[(f >= 30.0) & (f <= 80.0)], f[(f >= 30.0) & (f <= 80.0)])) / den
    pk_f, _, _ = parabolic_peak_frequency(f, p, 13.0, 30.0)
    fp = fit_aperiodic_periodic_fooof(f, p)
    pac = compute_pac_zscore(
        x,
        fs,
        phase_band=(13.0, 30.0),
        amp_band=(30.0, 80.0),
        n_surrogates=100,
        artifact_mask=artifact_mask,
        random_state=42,
    )
    return {
        "delta_rel": delta,
        "beta_rel": beta,
        "gamma_rel": gamma,
        "peak_freq_hz": pk_f,
        "periodic_peak_freq_hz": float(fp["periodic_beta_peak_freq_hz"]),
        "aperiodic_exponent": float(fp["aperiodic_exponent"]),
        "periodic_beta_power": float(fp["periodic_beta_power"]),
        "pac_mi_z": float(pac["pac_mi_z"]),
    }


def run_cleaning_method(
    raw_native: np.ndarray,
    fs_native: float,
    method: str,
) -> Tuple[np.ndarray, float, np.ndarray | None]:
    """Run a named preprocessing method and return ``(cleaned_1000hz, 1000.0, optional_mask)``."""
    if method == "v3_ar_cleanline":
        cfg = PipelineConfig(line_method="cleanline", repair_method="ar", overlap=0.0)
        sig, fs, chunks, _ = preprocess_recording_v3(raw_native, fs_native, cfg)
        mask = np.concatenate([c.artifact_mask for c in chunks]) if chunks else None
        return sig, fs, mask

    if method == "v3_masked_cleanline":
        cfg = PipelineConfig(line_method="cleanline", repair_method="ar", overlap=0.0)
        sig, fs, chunks, _ = preprocess_recording_v3(raw_native, fs_native, cfg)
        mask = np.concatenate([c.artifact_mask for c in chunks]) if chunks else None
        return sig, fs, mask

    if method == "v3_ola50_cleanline":
        cfg = PipelineConfig(line_method="cleanline", repair_method="ar", overlap=0.50)
        sig, fs, _, _ = preprocess_recording_v3(raw_native, fs_native, cfg)
        return sig, fs, None

    if method == "v3_parrm_native":
        cfg = PipelineConfig(
            line_method="cleanline", repair_method="ar", overlap=0.0, use_parrm_native=True
        )
        sig, fs, chunks, _ = preprocess_recording_v3(raw_native, fs_native, cfg)
        mask = np.concatenate([c.artifact_mask for c in chunks]) if chunks else None
        return sig, fs, mask

    if method == "v3_smarta_native":
        cfg = PipelineConfig(
            line_method="cleanline", repair_method="ar", overlap=0.0, use_smarta_native=True
        )
        sig, fs, chunks, _ = preprocess_recording_v3(raw_native, fs_native, cfg)
        mask = np.concatenate([c.artifact_mask for c in chunks]) if chunks else None
        return sig, fs, mask

    if method == "v3_causal_streaming":
        x_dec, fs = decimate_polyphase(raw_native, fs_native, 1000.0)
        sig, mask, _ = preprocess_causal_streaming(x_dec, fs)
        return sig, fs, mask

    if method == "v3_notch_linear":
        cfg = PipelineConfig(line_method="notch", repair_method="linear", overlap=0.0)
        sig, fs, chunks, _ = preprocess_recording_v3(raw_native, fs_native, cfg)
        mask = np.concatenate([c.artifact_mask for c in chunks]) if chunks else None
        return sig, fs, mask

    # Decimate first for standard single-rate baselines (except native-rate DBS methods).
    if method == "smarta_only_lp":
        sig_s = remove_dbs_smarta(raw_native, fs_native, nominal_freq_hz=130.0)
        x, fs = decimate_polyphase(sig_s, fs_native, 1000.0)
        return clean_whole_sos_iir(x, fs), fs, None

    if method == "parrm_only_lp":
        sig_p = remove_dbs_parrm(raw_native, fs_native, nominal_freq_hz=130.0)
        x, fs = decimate_polyphase(sig_p, fs_native, 1000.0)
        return clean_whole_sos_iir(x, fs), fs, None

    if method == "template_sub_lp":
        sig_t = remove_dbs_template_subtraction(raw_native, fs_native, nominal_freq_hz=130.0)
        x, fs = decimate_polyphase(sig_t, fs_native, 1000.0)
        return clean_whole_sos_iir(x, fs), fs, None

    x_dec, fs = decimate_polyphase(raw_native, fs_native, 1000.0)
    n = len(x_dec)
    clen = int(60.0 * fs)

    if method == "vmd_denoise":
        parts = [clean_vmd_denoise(x_dec[s : min(n, s + clen)], fs) for s in range(0, n, clen)]
        return np.concatenate(parts), fs, None

    if method == "swt_bayes":
        parts = [clean_swt_bayes(x_dec[s : min(n, s + clen)], fs) for s in range(0, n, clen)]
        return np.concatenate(parts), fs, None

    if method == "ssa_only_lp":
        sig_ssa = remove_dbs_ssa(raw_native, fs_native)
        x, fs = decimate_polyphase(sig_ssa, fs_native, 1000.0)
        return clean_whole_sos_iir(x, fs), fs, None

    if method == "adaptive_comb_lp":
        sig_c = remove_dbs_adaptive_comb(raw_native, fs_native, nominal_freq_hz=130.0)
        x, fs = decimate_polyphase(sig_c, fs_native, 1000.0)
        return clean_whole_sos_iir(x, fs), fs, None

    if method == "cbeb_v2_chunk":
        parts = [clean_cbeb_v2(x_dec[s : min(n, s + clen)], fs) for s in range(0, n, clen)]
        return np.concatenate(parts), fs, None

    if method == "whole_fir_v2":
        return clean_cbeb_v2(x_dec, fs), fs, None

    if method == "whole_sos_iir":
        return clean_whole_sos_iir(x_dec, fs), fs, None

    if method == "hampel_cleanline":
        parts = [clean_hampel(x_dec[s : min(n, s + clen)], fs) for s in range(0, n, clen)]
        return np.concatenate(parts), fs, None

    if method == "wavelet_bayes":
        parts = [clean_wavelet_denoise(x_dec[s : min(n, s + clen)], fs) for s in range(0, n, clen)]
        return np.concatenate(parts), fs, None

    raise ValueError(f"Unknown method: {method}")
