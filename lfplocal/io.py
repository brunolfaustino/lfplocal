"""Dataset I/O and harmonic-aware signal-quality audit for Bodleian/BNDU STN-LFP."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple

import h5py
import numpy as np
import pandas as pd
from scipy import signal
from scipy.io import loadmat

from lfplocal.artifacts import MAD_SCALE

EPS = 1e-12


def normalize_title(title: str) -> str:
    return "".join(ch for ch in str(title).upper() if ch.isalnum())


def parse_med_filename(mat_file: Path) -> Tuple[str, str, str]:
    parts = mat_file.stem.split("_")
    if len(parts) < 3:
        raise ValueError(f"Unexpected medication filename: {mat_file.name}")
    subject = parts[0].upper()
    hemi = "leSTN" if "le" in parts[1].lower() else "riSTN"
    return subject, hemi, parts[2].upper()


def _decode_utf16(ds: h5py.Dataset) -> str:
    return "".join(chr(int(c)) for c in ds[()].flatten() if int(c) != 0)


def _select_med_idx(titles: List[str], hemisphere: str) -> int:
    norm = [normalize_title(t) for t in titles]
    if len(norm) == 1:
        return 0
    pref = ["LE02", "L02", "L13", "LV13"] if hemisphere == "leSTN" else ["R02", "R13", "RV13"]
    prefix = "L" if hemisphere == "leSTN" else "R"
    for p in pref:
        if p in norm:
            return norm.index(p)
    for i, t in enumerate(norm):
        if t.startswith(prefix) and any(ch.isdigit() for ch in t):
            return i
    raise ValueError(f"Channel not found for {hemisphere} in {titles}")


def load_med_mat_signal(mat_file: Path, hemisphere: str) -> Tuple[np.ndarray, float]:
    try:
        with h5py.File(mat_file, "r") as h:
            fs = float(np.array(h["SmrData/Fs"])[0, 0])
            refs = h["SmrData/WvTits"][0]
            titles = [_decode_utf16(h[r]) for r in refs]
            idx = _select_med_idx(titles, hemisphere)
            wv = h["SmrData/WvData"]
            sig = np.asarray(wv[:, idx] if wv.shape[1] == len(titles) else wv[idx, :], dtype=float)
            return sig.squeeze(), fs
    except OSError:
        md = loadmat(str(mat_file), squeeze_me=True, struct_as_record=False)
        smr = md["SmrData"]
        fs = float(smr.Fs)
        titles = [str(t) for t in np.atleast_1d(smr.WvTits)]
        idx = _select_med_idx(titles, hemisphere)
        wv = np.asarray(smr.WvData)
        if wv.ndim == 1:
            return np.asarray(wv, dtype=float).squeeze(), fs
        sig = wv[idx, :] if wv.shape[0] == len(titles) else wv[:, idx]
        return np.asarray(sig, dtype=float).squeeze(), fs


def build_bodleian_manifest(raw_root: Path) -> pd.DataFrame:
    rows = []
    dbs_dir = raw_root / "DBS" / "readable"
    meta = json.loads((dbs_dir / "dataset_metadata.json").read_text())
    for ch in meta["channels"]:
        cid = int(ch["channel"])
        fs = float(ch["sampling_rate_hz"])
        fp = dbs_dir / ch["file"]
        for col, grp, cond in (("baseline_uV", "Baseline", "DBS OFF"), ("dbs_on_uV", "DBS", "DBS ON")):
            rows.append(
                {
                    "record_id": f"dbs_channel_{cid:02d}_{grp.lower()}",
                    "pair_key": f"dbs_channel_{cid:02d}",
                    "subject_id": f"Channel_{cid:02d}",
                    "cohort": "DBS",
                    "state": "OFF" if grp == "Baseline" else "ON",
                    "group_label": grp,
                    "condition_label": cond,
                    "hemisphere": "unknown",
                    "data_format": "dbs_csv",
                    "source_column": col,
                    "sampling_rate_hz_meta": fs,
                    "source_path": str(fp),
                }
            )
    for folder, grp, cond, st in (
        ("Human- Meds- OFF", "Baseline", "Med OFF", "OFF"),
        ("Human- Meds- ON", "Medication", "Med ON", "ON"),
    ):
        for mat_file in sorted((raw_root / folder).glob("*.mat")):
            subj, hemi, _ = parse_med_filename(mat_file)
            rows.append(
                {
                    "record_id": f"med_{subj.lower()}_{hemi}_{grp.lower()}",
                    "pair_key": f"med_{subj.lower()}_{hemi}",
                    "subject_id": subj,
                    "cohort": "Medication",
                    "state": st,
                    "group_label": grp,
                    "condition_label": cond,
                    "hemisphere": hemi,
                    "data_format": "med_mat",
                    "source_column": "",
                    "sampling_rate_hz_meta": np.nan,
                    "source_path": str(mat_file),
                }
            )
    return pd.DataFrame(rows).sort_values(["cohort", "pair_key", "state"]).reset_index(drop=True)


def load_record_from_row(row) -> Tuple[np.ndarray, float]:
    if row.data_format == "dbs_csv":
        df = pd.read_csv(row.source_path)
        x = df[row.source_column].to_numpy(dtype=float)
        return x, float(row.sampling_rate_hz_meta)
    return load_med_mat_signal(Path(row.source_path), row.hemisphere)


def compute_quality_metrics(
    raw_dec: np.ndarray,
    cleaned: np.ndarray,
    fs: float,
    stim_harmonics_hz: Tuple[float, ...] = (130.0, 260.0, 390.0),
    harmonic_guard_hz: float = 8.0,
) -> Dict[str, float]:
    """Compute raw physiological SNR (both raw and DBS-harmonic-excluded), drift, and EMG ratio."""
    freqs, p_raw = signal.welch(raw_dec, fs=fs, nperseg=min(len(raw_dec), int(fs * 2)))
    sig_m = (freqs >= 5.0) & (freqs <= 45.0)
    noi_m = (freqs >= 200.0) & (freqs <= 400.0)
    p_sig = float(np.trapezoid(p_raw[sig_m], freqs[sig_m])) + EPS
    p_noi = float(np.trapezoid(p_raw[noi_m], freqs[noi_m])) + EPS
    snr_raw = float(10.0 * np.log10(p_sig / p_noi))

    # Harmonic-excluded noise floor (removes deterministic 260/390 Hz DBS harmonics).
    noi_clean_m = noi_m.copy()
    for fh in stim_harmonics_hz:
        noi_clean_m &= ~((freqs >= fh - harmonic_guard_hz) & (freqs <= fh + harmonic_guard_hz))
    # Also exclude 50 Hz harmonics (200, 250, 300, 350, 400 Hz).
    for fl in (200.0, 250.0, 300.0, 350.0, 400.0):
        noi_clean_m &= ~((freqs >= fl - 3.0) & (freqs <= fl + 3.0))
    p_noi_clean = float(np.trapezoid(p_raw[noi_clean_m], freqs[noi_clean_m])) + EPS
    # Scale by bandwidth ratio so dB scale is directly comparable.
    bw_ratio = (200.0 / max(1.0, float(np.trapezoid(noi_clean_m.astype(float), freqs))))
    snr_harm_excl = float(10.0 * np.log10(p_sig / (p_noi_clean * bw_ratio + EPS)))

    # Drift and EMG on cleaned signal.
    n = len(cleaned)
    k = max(1, int(0.1 * n))
    drift = float(abs(np.mean(cleaned[-k:]) - np.mean(cleaned[:k])) / (np.std(cleaned) + EPS) * 100.0)

    fc, pc = signal.welch(cleaned, fs=fs, nperseg=min(n, int(fs * 2)))
    emg_num = float(np.trapezoid(pc[(fc >= 35.0) & (fc <= 80.0)], fc[(fc >= 35.0) & (fc <= 80.0)]))
    emg_den = float(np.trapezoid(pc[(fc >= 1.0) & (fc <= 80.0)], fc[(fc >= 1.0) & (fc <= 80.0)])) + EPS
    emg_ratio = float(emg_num / emg_den)

    med = float(np.median(cleaned))
    mad = float(np.median(np.abs(cleaned - med))) + EPS
    outlier_pct = float(np.mean(np.abs(MAD_SCALE * (cleaned - med) / mad) > 4.0) * 100.0)

    return {
        "snr_physiological_db": snr_raw,
        "snr_harmonic_excluded_db": snr_harm_excl,
        "drift_pct": drift,
        "emg_ratio_35_80_over_1_80": emg_ratio,
        "outlier_pct": outlier_pct,
    }
