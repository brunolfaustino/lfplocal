"""Unit tests verifying core signal-processing properties of lfplocal."""

from pathlib import Path

import numpy as np
import pytest
from scipy import signal

from lfplocal.artifacts import (
    detect_saturation_flatline,
    detect_spikes_mad,
    repair_gaps,
)
from lfplocal.baselines import (
    clean_swt_bayes,
    clean_vmd_denoise,
    estimate_dbs_period_samples,
    remove_dbs_adaptive_comb,
    remove_dbs_parrm,
    remove_dbs_smarta,
    remove_dbs_ssa,
    vmd_decompose,
)
from lfplocal.filters import (
    cascade_frequency_response,
    cleanline_multitaper,
    iir_notch,
)
from lfplocal.io import build_nm001029_manifest, load_brainvision_pair
from lfplocal.metrics import (
    compute_boundary_discontinuity,
    compute_spectral_preservation_metrics,
    compute_time_domain_metrics,
)
from lfplocal.pac import compute_pac_zscore
from lfplocal.pipeline import (
    PipelineConfig,
    preprocess_causal_streaming,
    preprocess_recording_v3,
)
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


def test_smarta_removes_dbs_and_subharmonic_preserving_clean_margins():
    fs = 4096.0
    n = int(12.0 * fs)
    t = np.arange(n) / fs
    rng = np.random.default_rng(11)
    clean = 0.5 * np.sin(2 * np.pi * 20.0 * t) + 0.1 * rng.standard_normal(n)
    noisy = clean.copy()
    # Inject 130 Hz biphasic pulse train with 3-pulse subharmonic cycle ONLY in [3s, 9s].
    period = fs / 130.0
    pulse_times = np.arange(int(3.0 * fs), int(9.0 * fs), period)
    for k, pt in enumerate(pulse_times):
        idx = int(round(pt))
        mod = 1.0 + 0.45 * np.cos(2 * np.pi * k / 3.0)  # 43.3 Hz subharmonic!
        noisy[idx] += 25.0 * mod
        noisy[idx + 1] -= 18.0 * mod
        noisy[idx + 2] -= 3.0 * mod

    cleaned = remove_dbs_smarta(noisy, fs, nominal_freq_hz=130.0, k_neighbors=15)
    # Uncontaminated margins [0, 2.5s] and [9.5s, 12s] must remain bit-for-bit identical.
    assert np.allclose(cleaned[: int(2.5 * fs)], clean[: int(2.5 * fs)], atol=0.0)
    assert np.allclose(cleaned[int(9.5 * fs) :], clean[int(9.5 * fs) :], atol=0.0)
    # Inside [3.5s, 8.5s], both 130 Hz fundamental and 43.3 Hz subharmonic must be strongly reduced.
    sl = slice(int(3.5 * fs), int(8.5 * fs))
    f, p_raw = signal.welch(noisy[sl], fs=fs, nperseg=int(fs * 2))
    _, p_cln = signal.welch(cleaned[sl], fs=fs, nperseg=int(fs * 2))
    i130 = int(np.argmin(np.abs(f - 130.0)))
    i43 = int(np.argmin(np.abs(f - 43.33)))
    assert 10 * np.log10((p_raw[i130] + 1e-18) / (p_cln[i130] + 1e-18)) > 20.0
    assert 10 * np.log10((p_raw[i43] + 1e-18) / (p_cln[i43] + 1e-18)) > 12.0
    assert float(np.corrcoef(cleaned[sl], clean[sl])[0, 1]) > 0.95


def test_vmd_separates_drift_beta_and_highfreq_modes():
    fs = 500.0
    t = np.arange(int(4.0 * fs)) / fs
    x = 2.0 * np.sin(2 * np.pi * 0.3 * t) + 1.0 * np.sin(2 * np.pi * 20.0 * t) + 1.5 * np.sin(2 * np.pi * 120.0 * t)
    modes, omegas = vmd_decompose(x, k_modes=4, alpha=2000.0, max_iter=120)
    freqs_hz = omegas * fs
    assert np.any(np.abs(freqs_hz - 20.0) < 2.0)
    cleaned = clean_vmd_denoise(x, fs, k_modes=5, sub_chunk_sec=4.0)
    ref_beta = np.sin(2 * np.pi * 20.0 * t)
    corr = float(np.corrcoef(cleaned[250:-250], ref_beta[250:-250])[0, 1])
    assert corr > 0.90


def test_causal_streaming_strict_causality_and_low_latency():
    fs = 1000.0
    n = int(10.0 * fs)
    rng = np.random.default_rng(21)
    t = np.arange(n) / fs
    x1 = np.sin(2 * np.pi * 20.0 * t) + 0.3 * rng.standard_normal(n) + 1.5 * np.sin(2 * np.pi * 50.0 * t)
    x1[4000] += 35.0  # sharp spike
    x2 = x1.copy()
    x2[5000:] += 50.0 * rng.standard_normal(n - 5000)  # massive perturbation strictly after t=5.0 s

    y1, mask1, info1 = preprocess_causal_streaming(x1, fs)
    y2, _, _ = preprocess_causal_streaming(x2, fs)
    # Strict mathematical causality: future perturbation must have ZERO effect before t=5.0 s.
    assert np.allclose(y1[:5000], y2[:5000], atol=0.0)
    assert mask1[4000]
    assert info1["algorithmic_lookahead_ms"] == 0.0
    assert 0.0 < info1["beta_group_delay_ms"] < 25.0


def test_metrics_time_spectral_and_boundary():
    syn = generate_synthetic_lfp(duration_s=120.0, fs=1000.0, regime="clean", seed=9)
    td = compute_time_domain_metrics(syn.signal_clean, syn.signal_clean)
    assert td["rmse"] < 1e-12
    assert td["pearson_r"] > 0.999999
    sp = compute_spectral_preservation_metrics(syn.signal_clean, syn.signal_clean, fs=1000.0)
    assert sp["lsd_1_80_db"] < 1e-9
    assert sp["fooof_exponent_err"] < 1e-9
    b_ratio = compute_boundary_discontinuity(syn.signal_clean, fs=1000.0, chunk_sec=60.0)
    assert 0.0 < b_ratio < 5.0


def test_nm001029_brainvision_loader_if_present():
    root = Path("/Users/brunofaustino/Documents/DBS-MED/Consolidated/nm001029")
    if not root.exists():
        pytest.skip("nm001029 dataset not present locally")
    man = build_nm001029_manifest(root)
    assert len(man) == 45
    orig, stim, fs, _ = load_brainvision_pair(Path(man.iloc[0].vhdr_path))
    assert abs(fs - 22000.0) < 1.0
    assert len(orig) == len(stim) > 1_000_000
    assert np.allclose(orig[: int(9 * fs)], stim[: int(9 * fs)], atol=1e-6)
    assert np.std(stim[int(15 * fs) : int(45 * fs)] - orig[int(15 * fs) : int(45 * fs)]) > 100.0


def test_swt_ssa_and_adaptive_comb_baselines():
    fs = 1000.0
    n = int(10.0 * fs)
    t = np.arange(n) / fs
    rng = np.random.default_rng(31)
    clean = np.sin(2 * np.pi * 20.0 * t) + 0.2 * rng.standard_normal(n)
    noisy = clean + 2.0 * np.sin(2 * np.pi * 50.0 * t)
    noisy[5000] += 15.0

    y_swt = clean_swt_bayes(noisy, fs)
    assert len(y_swt) == n
    assert float(np.corrcoef(y_swt[1000:-1000], clean[1000:-1000])[0, 1]) > 0.92

    # High-freq DBS pulse train for SSA & adaptive comb
    noisy_dbs = clean + 10.0 * np.sin(2 * np.pi * 130.0 * t)
    y_ssa = remove_dbs_ssa(noisy_dbs, fs, stim_band_hz=(80.0, 300.0))
    y_comb = remove_dbs_adaptive_comb(noisy_dbs, fs, nominal_freq_hz=130.0, n_harmonics=2, mu=0.01)
    f, p_raw = signal.welch(noisy_dbs[2000:], fs=fs, nperseg=2000)
    _, p_ssa = signal.welch(y_ssa[2000:], fs=fs, nperseg=2000)
    _, p_comb = signal.welch(y_comb[2000:], fs=fs, nperseg=2000)
    i130 = int(np.argmin(np.abs(f - 130.0)))
    assert 10 * np.log10((p_raw[i130] + 1e-18) / (p_ssa[i130] + 1e-18)) > 15.0
    assert 10 * np.log10((p_raw[i130] + 1e-18) / (p_comb[i130] + 1e-18)) > 20.0
