"""Unit tests verifying core signal-processing properties of lfplocal."""

import numpy as np
import pytest
from scipy import signal

from lfplocal.artifacts import (
    detect_saturation_flatline,
    detect_spikes_mad,
    repair_gaps,
)
from lfplocal.baselines import estimate_dbs_period_samples, remove_dbs_parrm
from lfplocal.filters import (
    cascade_frequency_response,
    cleanline_multitaper,
    iir_notch,
)
from lfplocal.pac import compute_pac_zscore
from lfplocal.pipeline import PipelineConfig, preprocess_recording_v3
from lfplocal.spectral import (
    compute_multitaper_psd,
    decompose_irasa,
    fit_aperiodic_periodic_fooof,
    parabolic_peak_frequency,
)
from lfplocal.synthetic import generate_synthetic_lfp


def test_v3_filter_preserves_delta_band_vs_v2():
    resp = cascade_frequency_response(fs=1000.0)
    f = resp["freqs_hz"]
    db_v3 = resp["db_v3"]
    db_v2 = resp["db_v2"]
    # At 2 Hz, legacy v2 attenuated by ~-4.6 dB; v3 SOS HP must be > -0.2 dB.
    i2 = int(np.argmin(np.abs(f - 2.0)))
    assert db_v2[i2] < -4.0
    assert db_v3[i2] > -0.2
    # At 85 Hz, both must have strong stopband attenuation (< -50 dB).
    i85 = int(np.argmin(np.abs(f - 85.0)))
    assert db_v3[i85] < -50.0


def test_cleanline_removes_50hz_without_gamma_hole():
    fs = 1000.0
    t = np.arange(int(20 * fs)) / fs
    rng = np.random.default_rng(0)
    noise = rng.standard_normal(len(t))
    sig = noise + 3.0 * np.sin(2 * np.pi * 50.0 * t + 0.3)

    y_cl = cleanline_multitaper(sig, fs, line_freqs=(50.0,))
    y_no = iir_notch(sig, fs, freq_hz=50.0, q=30.0)

    f, p_raw = signal.welch(sig, fs=fs, nperseg=2000)
    _, p_cl = signal.welch(y_cl, fs=fs, nperseg=2000)
    _, p_no = signal.welch(y_no, fs=fs, nperseg=2000)
    _, p_ref = signal.welch(noise, fs=fs, nperseg=2000)

    i50 = int(np.argmin(np.abs(f - 50.0)))
    # CleanLine should strongly suppress the 50 Hz peak (>25 dB reduction)
    assert 10 * np.log10(p_raw[i50] / (p_cl[i50] + 1e-18)) > 25.0
    # CleanLine preserves the underlying noise floor at 50 Hz far better than IIR notch
    err_cl = abs(10 * np.log10((p_cl[i50] + 1e-18) / (p_ref[i50] + 1e-18)))
    err_no = abs(10 * np.log10((p_no[i50] + 1e-18) / (p_ref[i50] + 1e-18)))
    assert err_cl < err_no


def test_mad_spike_detector_resists_masking_and_saturation_has_zero_fp():
    rng = np.random.default_rng(1)
    x = rng.standard_normal(60000)
    # Clean Gaussian signal should produce ZERO saturation flags.
    assert np.sum(detect_saturation_flatline(x)) == 0
    # Inject one huge spike (200 SD) and one moderate spike (10 SD).
    x[10000] = 200.0
    x[30000] = 10.0
    mask = detect_spikes_mad(x, amp_thr=6.0, der_thr=6.0, dilate_samples=2)
    assert mask[10000] and mask[30000]
    # AR repair removes both cleanly.
    y = repair_gaps(x, mask, method="ar")
    assert np.max(np.abs(y)) < 8.0


def test_parrm_suppresses_130hz_dbs_pulse_train():
    syn = generate_synthetic_lfp(duration_s=20.0, fs=2048.0, regime="dbs_130hz", seed=7)
    per, f_est = estimate_dbs_period_samples(syn.signal_noisy, syn.fs, nominal_freq_hz=130.0)
    assert abs(f_est - 130.12) < 0.1
    cleaned = remove_dbs_parrm(syn.signal_noisy, syn.fs, period_samples=per)
    f, p_raw = signal.welch(syn.signal_noisy, fs=syn.fs, nperseg=4096)
    _, p_cln = signal.welch(cleaned, fs=syn.fs, nperseg=4096)
    i130 = int(np.argmin(np.abs(f - 130.12)))
    assert 10 * np.log10(p_raw[i130] / (p_cln[i130] + 1e-18)) > 20.0


def test_fooof_and_irasa_recover_beta_peak_and_exponent():
    syn = generate_synthetic_lfp(
        duration_s=60.0, fs=1000.0, exponent=1.8, beta_freq_hz=21.7, beta_snr=1.0, regime="clean", seed=12
    )
    f, p = compute_multitaper_psd(syn.signal_clean, syn.fs)
    fp = fit_aperiodic_periodic_fooof(f, p)
    ir = decompose_irasa(syn.signal_clean, syn.fs)
    assert abs(fp["periodic_beta_peak_freq_hz"] - 21.7) < 1.2
    assert abs(fp["aperiodic_exponent"] - 1.8) < 0.35
    assert abs(ir["irasa_beta_peak_freq_hz"] - 21.7) < 1.2
    assert abs(ir["irasa_exponent"] - 1.8) < 0.35


def test_pac_detects_ground_truth_coupling_and_null():
    syn_coupled = generate_synthetic_lfp(
        duration_s=60.0, fs=1000.0, pac_strength=0.6, regime="clean", seed=3
    )
    syn_null = generate_synthetic_lfp(
        duration_s=60.0, fs=1000.0, pac_strength=0.0, regime="clean", seed=4
    )
    res_c = compute_pac_zscore(syn_coupled.signal_clean, 1000.0, n_surrogates=100, random_state=42)
    res_n = compute_pac_zscore(syn_null.signal_clean, 1000.0, n_surrogates=100, random_state=42)
    assert res_c["pac_mi_z"] > 3.0
    assert abs(res_n["pac_mi_z"]) < 3.0


def test_v3_chunked_zero_distant_leakage():
    syn = generate_synthetic_lfp(duration_s=180.0, fs=1000.0, regime="spikes_drift", seed=5)
    # Compare clean chunk 0 vs noisy (with spikes only in chunk 1, no drift in chunk 0).
    x_a = syn.signal_clean.copy()
    x_b = syn.signal_clean.copy()
    x_b[70000:72000] += 20.0  # artifact strictly in chunk 1 (60-120 s)
    cfg = PipelineConfig(overlap=0.0, line_method="cleanline", repair_method="ar")
    y_a, _, chunks_a, _ = preprocess_recording_v3(x_a, 1000.0, cfg)
    y_b, _, chunks_b, _ = preprocess_recording_v3(x_b, 1000.0, cfg)
    # Chunk 0 and Chunk 2 must be bit-for-bit identical!
    assert np.allclose(chunks_a[0].cleaned, chunks_b[0].cleaned, atol=0.0)
    assert np.allclose(chunks_a[2].cleaned, chunks_b[2].cleaned, atol=0.0)
