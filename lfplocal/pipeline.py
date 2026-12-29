"""v3 Localized Chunked / Overlap-Add (OLA) Preprocessing Pipeline for STN-LFP.

Key design upgrades over CBEB 2026 (v2):
1. Pre-filter robust MAD despiking + conditional saturation/flatline repair
   runs BEFORE band-limiting so extreme spikes do not cause ~1 s filter ringing.
2. Accurate 1 Hz high-pass (4th-order Butterworth SOS ``sosfiltfilt``) replaces
   the 501-tap FIR bandpass that attenuated 1 Hz by -9.50 dB and 2 Hz by -4.64 dB.
3. Single linear-phase 80 Hz FIR low-pass (removes redundant 1-100 Hz BP +
   100/150 Hz notches).
4. Thomson multitaper sinusoidal removal (CleanLine) at 50 Hz replaces the IIR
   notch by default, preserving the 30-80 Hz gamma spectrum for PSD and PAC.
5. Replaces the unconditional 99.95th-percentile amplitude cap with conditional
   saturation/flatline detection + post-filter rolling-MAD check.
6. Supports AR (Yule-Walker), PCHIP, linear, or segment-masking gap handling.
7. Supports both exact-isolation non-overlapping chunks (``overlap=0.0``) and
   tapered Overlap-Add (OLA) reconstruction (``overlap=0.25`` or ``0.50``).
8. Optional native-rate PARRM stimulation-artifact removal before decimation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Literal, Tuple

import numpy as np
from scipy import signal

from lfplocal.artifacts import (
    RepairMethod,
    detect_rolling_mad_outliers,
    detect_saturation_flatline,
    detect_spikes_mad,
    repair_gaps,
)
from lfplocal.baselines import remove_dbs_parrm, remove_dbs_smarta
from lfplocal.filters import (
    cleanline_multitaper,
    decimate_polyphase,
    fir_lowpass,
    iir_notch,
    sos_highpass,
)

EPS = 1e-12


@dataclass
class PipelineConfig:
    """Explicit, auditable parameter configuration for the v3 pipeline."""

    target_fs_hz: float = 1000.0
    chunk_sec: float = 60.0
    overlap: float = 0.0  # 0.0 for exact chunk isolation; 0.25/0.50 for tapered OLA
    hp_hz: float = 1.0
    hp_order: int = 4
    lp_hz: float = 80.0
    lp_taps: int = 501
    line_method: Literal["cleanline", "notch", "none"] = "cleanline"
    line_freqs_hz: Tuple[float, ...] = (50.0,)
    notch_q: float = 30.0
    pre_spike_thr_mad: float = 6.0
    pre_spike_dilate: int = 5
    post_rolling_win_sec: float = 0.5
    post_rolling_thr_mad: float = 5.0
    repair_method: RepairMethod = "ar"
    ar_order: int = 16
    use_parrm_native: bool = False
    use_smarta_native: bool = False
    parrm_nominal_freq_hz: float = 130.0


@dataclass
class ChunkCleanResult:
    cleaned: np.ndarray
    artifact_mask: np.ndarray
    status: str
    fallback_reason: str
    audit: Dict[str, float] = field(default_factory=dict)


def preprocess_chunk_v3(
    raw_chunk: np.ndarray,
    fs: float,
    cfg: PipelineConfig | None = None,
) -> ChunkCleanResult:
    """Apply the fixed, ringing-free, MAD-robust v3 sequence to one chunk."""
    cfg = cfg or PipelineConfig()
    raw = np.asarray(raw_chunk, dtype=float)
    n = len(raw)
    if n < 64:
        return ChunkCleanResult(
            cleaned=raw - np.nanmean(raw),
            artifact_mask=np.zeros(n, dtype=bool),
            status="fallback",
            fallback_reason="too_short",
            audit={"total_masked_pct": 0.0},
        )

    try:
        # Step 1: DC offset removal (median-centered to resist spikes).
        x = raw - float(np.nanmedian(raw))

        # Step 2: Pre-filter saturation/flatline + robust MAD spike detection & repair
        # (runs BEFORE long-FIR/SOS filtering to prevent impulse ringing).
        sat_mask = detect_saturation_flatline(x)
        pre_spike_mask = detect_spikes_mad(
            x,
            amp_thr=cfg.pre_spike_thr_mad,
            der_thr=cfg.pre_spike_thr_mad,
            dilate_samples=cfg.pre_spike_dilate,
        )
        pre_mask = sat_mask | pre_spike_mask
        # For pre-filter repair, always interpolate masked spikes before filtering
        # (even if downstream feature extraction uses artifact masking).
        pre_repair = "linear" if cfg.repair_method == "none" else cfg.repair_method
        if np.any(pre_mask):
            x = repair_gaps(x, pre_mask, method=pre_repair, ar_order=cfg.ar_order)

        # Step 3: Zero-phase SOS Butterworth high-pass (accurate 1 Hz transition, preserves Delta).
        x = sos_highpass(x, fs, cutoff_hz=cfg.hp_hz, order=cfg.hp_order)

        # Step 4: Single linear-phase FIR low-pass (<=80 Hz).
        x = fir_lowpass(x, fs, cutoff_hz=cfg.lp_hz, taps=cfg.lp_taps)

        # Step 5: Line-noise removal (CleanLine multitaper F-test or IIR notch).
        if cfg.line_method == "cleanline":
            x = cleanline_multitaper(x, fs, line_freqs=cfg.line_freqs_hz)
        elif cfg.line_method == "notch":
            for f0 in cfg.line_freqs_hz:
                x = iir_notch(x, fs, freq_hz=f0, q=cfg.notch_q)

        # Step 6: Linear detrending of residual chunk slope.
        x = signal.detrend(x, type="linear")

        # Step 7: Post-filter residual rolling-MAD outlier guard.
        post_mask = detect_rolling_mad_outliers(
            x,
            fs,
            win_sec=cfg.post_rolling_win_sec,
            z_thr=cfg.post_rolling_thr_mad,
        )
        if np.any(post_mask) and cfg.repair_method != "none":
            x = repair_gaps(x, post_mask, method=cfg.repair_method, ar_order=cfg.ar_order)

        total_mask = pre_mask | post_mask

        # Step 8: Auditable finiteness/variance check with fallback.
        if not np.all(np.isfinite(x)) or float(np.std(x)) < EPS:
            return ChunkCleanResult(
                cleaned=raw - float(np.nanmean(raw)),
                artifact_mask=total_mask,
                status="fallback",
                fallback_reason="invalid_after_processing",
                audit={
                    "sat_pct": float(np.mean(sat_mask) * 100.0),
                    "pre_spike_pct": float(np.mean(pre_spike_mask) * 100.0),
                    "post_outlier_pct": float(np.mean(post_mask) * 100.0),
                    "total_masked_pct": float(np.mean(total_mask) * 100.0),
                },
            )

        return ChunkCleanResult(
            cleaned=x,
            artifact_mask=total_mask,
            status="ok",
            fallback_reason="",
            audit={
                "sat_pct": float(np.mean(sat_mask) * 100.0),
                "pre_spike_pct": float(np.mean(pre_spike_mask) * 100.0),
                "post_outlier_pct": float(np.mean(post_mask) * 100.0),
                "total_masked_pct": float(np.mean(total_mask) * 100.0),
            },
        )
    except Exception as exc:  # noqa: BLE001
        return ChunkCleanResult(
            cleaned=np.nan_to_num(raw - float(np.nanmean(raw))),
            artifact_mask=np.zeros(n, dtype=bool),
            status="fallback",
            fallback_reason=f"exception:{type(exc).__name__}",
            audit={"total_masked_pct": 0.0},
        )


def preprocess_recording_v3(
    raw_native: np.ndarray,
    fs_native: float,
    cfg: PipelineConfig | None = None,
) -> Tuple[np.ndarray, float, List[ChunkCleanResult], np.ndarray]:
    """Full recording v3 preprocessing: optional native PARRM -> decimate -> chunk/OLA.

    Returns ``(reconstructed_signal, fs, chunk_results, decimated_raw)``.
    When ``cfg.overlap == 0.0``, chunks are strictly non-overlapping (exact
    zero-leakage isolation). When ``cfg.overlap > 0``, overlapping chunks are
    blended with a cosine-tapered overlap-add (OLA) window to remove boundary
    discontinuities.
    """
    cfg = cfg or PipelineConfig()
    sig = np.asarray(raw_native, dtype=float)
    if cfg.use_smarta_native and fs_native > 2.5 * cfg.parrm_nominal_freq_hz:
        sig = remove_dbs_smarta(sig, fs_native, nominal_freq_hz=cfg.parrm_nominal_freq_hz)
    elif cfg.use_parrm_native and fs_native > 2.5 * cfg.parrm_nominal_freq_hz:
        sig = remove_dbs_parrm(sig, fs_native, nominal_freq_hz=cfg.parrm_nominal_freq_hz)

    raw_dec, fs = decimate_polyphase(sig, fs_native, cfg.target_fs_hz)
    n = len(raw_dec)
    chunk_len = int(round(cfg.chunk_sec * fs))
    min_chunk = max(128, int(round(fs * 5.0)))

    if cfg.overlap <= 0.0 or n <= chunk_len:
        results: List[ChunkCleanResult] = []
        pieces: List[np.ndarray] = []
        for start in range(0, n, chunk_len):
            stop = min(n, start + chunk_len)
            seg = raw_dec[start:stop]
            if len(seg) < min_chunk and len(results) > 0:
                continue
            res = preprocess_chunk_v3(seg, fs, cfg)
            results.append(res)
            pieces.append(res.cleaned)
        recon = np.concatenate(pieces) if pieces else raw_dec - np.mean(raw_dec)
        return recon, fs, results, raw_dec

    # Tapered Overlap-Add (OLA) mode.
    step = max(1, int(round(chunk_len * (1.0 - cfg.overlap))))
    starts = list(range(0, max(1, n - chunk_len + 1), step))
    if starts[-1] + chunk_len < n:
        starts.append(max(0, n - chunk_len))

    acc = np.zeros(n, dtype=float)
    w_acc = np.zeros(n, dtype=float)
    results = []
    for s in starts:
        e = min(n, s + chunk_len)
        seg = raw_dec[s:e]
        res = preprocess_chunk_v3(seg, fs, cfg)
        results.append(res)
        # Raised-cosine Tukey taper over overlap edges.
        alpha = min(0.99, 2.0 * cfg.overlap)
        win = signal.windows.tukey(len(seg), alpha=alpha)
        win = np.maximum(win, 1e-4)
        acc[s:e] += res.cleaned * win
        w_acc[s:e] += win

    recon = np.divide(acc, w_acc, out=np.zeros_like(acc), where=w_acc > EPS)
    return recon, fs, results, raw_dec


def preprocess_causal_streaming(
    raw: np.ndarray,
    fs: float,
    hp_hz: float = 1.0,
    hp_order: int = 4,
    lp_hz: float = 80.0,
    lp_order: int = 4,
    line_freq_hz: float = 50.0,
    mad_win_sec: float = 2.0,
    spike_thr_mad: float = 6.0,
    lms_mu: float = 0.005,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
    """Strictly causal (zero-lookahead) streaming variant of lfplocal for real-time aDBS.

    Uses zero future samples at every stage:
    1. Strictly causal trailing-window MAD spike detection & sample-and-hold/AR(1)
       causal prediction before filtering (prevents impulse ringing).
    2. Causal SOS Butterworth high-pass (1 Hz) + causal SOS Butterworth low-pass (80 Hz)
       via ``scipy.signal.sosfilt`` (low beta-band group delay, ~8-15 ms).
    3. Causal adaptive LMS sinusoidal line canceller at ``line_freq_hz`` (zero
       broadband gamma hole and zero lookahead delay).

    Returns ``(cleaned, spike_mask, latency_info)``.
    """
    x = np.asarray(raw, dtype=float)
    n = len(x)
    nyq = fs / 2.0
    if n < 32:
        return x.copy(), np.zeros(n, dtype=bool), {"algorithmic_lookahead_ms": 0.0, "beta_group_delay_ms": 0.0}

    # Step 1: Strictly causal trailing-window MAD despiker (past-only rolling statistics).
    win = max(32, int(round(mad_win_sec * fs)))
    import pandas as pd

    s = pd.Series(x)
    # Shift by 1 sample so detection at time t depends STRICTLY on samples <= t-1 (strictly causal).
    prev = s.shift(1)
    rmed = prev.rolling(win, min_periods=16).median().to_numpy(copy=True)
    init_n = min(n, 17)
    for idx in range(init_n):
        if idx == 0:
            rmed[idx] = x[0]
        else:
            rmed[idx] = float(np.median(x[:idx]))

    abs_dev = pd.Series(np.abs(prev.to_numpy() - rmed))
    rmad = abs_dev.rolling(win, min_periods=16).median().to_numpy(copy=True)
    for idx in range(init_n):
        if idx <= 1:
            rmad[idx] = 1.0
        else:
            hist = x[:idx]
            rmad[idx] = float(np.median(np.abs(hist - np.median(hist)))) + EPS

    scale = np.maximum(rmad / 0.6744897501960817, 1e-6)
    dx = np.diff(x, prepend=x[0])
    dx_prev = pd.Series(dx).shift(1)
    d_med = dx_prev.rolling(win, min_periods=16).median().to_numpy(copy=True)
    for idx in range(init_n):
        if idx <= 1:
            d_med[idx] = 0.0
        else:
            d_med[idx] = float(np.median(dx[1:idx]))
    d_abs_dev = pd.Series(np.abs(dx_prev.to_numpy() - d_med))
    d_mad = d_abs_dev.rolling(win, min_periods=16).median().to_numpy(copy=True)
    for idx in range(init_n):
        if idx <= 1:
            d_mad[idx] = 1.0
        else:
            hist = dx[1:idx]
            d_mad[idx] = float(np.median(np.abs(hist - np.median(hist)))) + EPS
    d_scale = np.maximum(d_mad / 0.6744897501960817, 1e-6)

    spike_mask = np.zeros(n, dtype=bool)
    y = x.copy()
    last_clean = x[0]
    last_slope = 0.0
    for i in range(1, n):
        z_a = abs(x[i] - rmed[i]) / scale[i]
        z_d = abs((x[i] - last_clean) - d_med[i]) / d_scale[i]
        if i >= 16 and (z_a > spike_thr_mad or z_d > spike_thr_mad):
            spike_mask[i] = True
            # Causal damped linear prediction from last clean state.
            y[i] = last_clean + 0.5 * last_slope
        else:
            last_slope = x[i] - last_clean
            last_clean = x[i]

    # Step 2: Strictly causal SOS Butterworth high-pass + low-pass (zero future samples).
    sos_hp = signal.butter(hp_order, hp_hz / nyq, btype="highpass", output="sos")
    sos_lp = signal.butter(lp_order, min(lp_hz, nyq - 1.0) / nyq, btype="lowpass", output="sos")
    y = signal.sosfilt(sos_hp, y - y[0])
    y = signal.sosfilt(sos_lp, y)

    # Step 3: Strictly causal LMS adaptive sinusoidal canceller at line_freq_hz.
    if 0.5 < line_freq_hz < nyq - 1.0 and lms_mu > 0.0:
        t = np.arange(n, dtype=float) / fs
        ang = 2.0 * np.pi * line_freq_hz * t
        c_vec = np.cos(ang)
        s_vec = np.sin(ang)
        w_c = 0.0
        w_s = 0.0
        y_out = np.empty(n, dtype=float)
        for i in range(n):
            ref_c = c_vec[i]
            ref_s = s_vec[i]
            err = y[i] - (w_c * ref_c + w_s * ref_s)
            y_out[i] = err
            w_c += lms_mu * err * ref_c
            w_s += lms_mu * err * ref_s
        y = y_out

    # Compute analytical beta-band (20 Hz) group delay of the causal SOS cascade.
    b_hp, a_hp = signal.sos2tf(sos_hp)
    b_lp, a_lp = signal.sos2tf(sos_lp)
    w_grid = np.array([2.0 * np.pi * 20.0 / fs])
    _, gd_hp = signal.group_delay((b_hp, a_hp), w=w_grid)
    _, gd_lp = signal.group_delay((b_lp, a_lp), w=w_grid)
    beta_gd_ms = float((gd_hp[0] + gd_lp[0]) * 1000.0 / fs)

    latency_info = {
        "algorithmic_lookahead_ms": 0.0,
        "beta_group_delay_ms": beta_gd_ms,
        "spike_masked_pct": float(np.mean(spike_mask) * 100.0),
    }
    return y, spike_mask, latency_info
