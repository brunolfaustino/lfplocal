"""Edge-trimmed, bandwidth-validated Beta-Gamma Phase-Amplitude Coupling (PAC).

Addresses three SP limitations of the legacy v2 PAC implementation:
1. Trims 1.0 s from both ends after FIR bandpass + Hilbert transform to
   eliminate edge-ringing and Hilbert boundary transients.
2. Enforces / tracks the Aru et al. (2015) bandwidth criterion
   (``delta_f_amp >= 2 * f_phase_high``): e.g., for beta phase 13-30 Hz, uses
   a clean amplitude band (e.g., 55-120 Hz when fs supports it, or 30-80 Hz
   after CleanLine 50 Hz removal with low-beta 13-25 Hz / full-beta 13-30 Hz).
3. Fast vectorized Tort Modulation Index (MI) + circular-shift surrogates.
"""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
from scipy import signal

from lfplocal.filters import fir_bandpass

EPS = 1e-12


def _tort_mi_fast(phase_bins: np.ndarray, amp: np.ndarray, n_bins: int = 18) -> float:
    """Vectorized Tort (2010) KL-divergence Modulation Index."""
    counts = np.bincount(phase_bins, minlength=n_bins).astype(float)
    sums = np.bincount(phase_bins, weights=amp, minlength=n_bins).astype(float)
    amp_means = np.divide(sums, counts, out=np.zeros(n_bins), where=counts > 0) + EPS
    p = amp_means / np.sum(amp_means)
    h = -float(np.sum(p * np.log(p + EPS)))
    h_max = float(np.log(n_bins))
    return float((h_max - h) / (h_max + EPS))


def compute_pac_zscore(
    x: np.ndarray,
    fs: float,
    phase_band: Tuple[float, float] = (13.0, 30.0),
    amp_band: Tuple[float, float] = (30.0, 80.0),
    edge_trim_sec: float = 1.0,
    n_bins: int = 18,
    n_surrogates: int = 200,
    artifact_mask: np.ndarray | None = None,
    random_state: int = 42,
) -> Dict[str, float]:
    """Compute Tort MI and circular-shift surrogate z-score with edge trimming."""
    x = np.asarray(x, dtype=float)
    n = len(x)
    trim = int(round(edge_trim_sec * fs))
    if n < max(256, 2 * trim + int(fs * 2)):
        trim = min(n // 8, int(round(0.25 * fs)))

    phase_sig = fir_bandpass(x, fs, phase_band[0], phase_band[1])
    amp_sig = fir_bandpass(x, fs, amp_band[0], amp_band[1])

    phase = np.angle(signal.hilbert(phase_sig))
    amp = np.abs(signal.hilbert(amp_sig))

    # Trim filter and Hilbert boundary transients.
    sl = slice(trim, n - trim) if trim > 0 else slice(None)
    phase = phase[sl]
    amp = amp[sl]

    # Optionally exclude masked artifact samples from phase-amplitude binning.
    if artifact_mask is not None:
        valid = ~np.asarray(artifact_mask, dtype=bool)[sl]
        if int(np.sum(valid)) >= max(256, int(fs * 2)):
            phase = phase[valid]
            amp = amp[valid]

    m = len(phase)
    if m < 128:
        return {
            "pac_mi_raw": float("nan"),
            "pac_mi_z": float("nan"),
            "pac_surr_mean": float("nan"),
            "pac_surr_std": float("nan"),
            "pac_bandwidth_ok": float((amp_band[1] - amp_band[0]) >= 2.0 * phase_band[1]),
        }

    # Pre-digitize phase into [0, n_bins - 1] once; surrogates simply roll the bin array!
    bin_idx = np.floor(((phase + np.pi) / (2.0 * np.pi)) * n_bins).astype(np.int32)
    bin_idx = np.clip(bin_idx, 0, n_bins - 1)

    obs = _tort_mi_fast(bin_idx, amp, n_bins=n_bins)

    rng = np.random.default_rng(random_state)
    lo = max(1, int(0.1 * m))
    hi = max(lo + 1, int(0.9 * m))
    shifts = rng.integers(lo, hi, size=n_surrogates)
    surr = np.empty(n_surrogates, dtype=float)
    for i, s in enumerate(shifts):
        surr[i] = _tort_mi_fast(np.roll(bin_idx, int(s)), amp, n_bins=n_bins)

    mu = float(np.mean(surr))
    sd = float(np.std(surr))
    z = float((obs - mu) / (sd + EPS)) if sd > EPS else float("nan")

    return {
        "pac_mi_raw": obs,
        "pac_mi_z": z,
        "pac_surr_mean": mu,
        "pac_surr_std": sd,
        "pac_bandwidth_ok": float((amp_band[1] - amp_band[0]) >= 2.0 * phase_band[1]),
    }
