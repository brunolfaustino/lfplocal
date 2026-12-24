# `lfplocal`

**Localized, artifact-resilient preprocessing, aperiodic--periodic ($1/f^\chi$) spectral parameterization, synthetic ground-truth benchmarking, and small-$n$ hierarchical inference for monochannel/bipolar subthalamic LFP recordings.**

Companion open-source Python package for our *IEEE Transactions on Neural Systems and Rehabilitation Engineering (TNSRE)* submission (preliminary within-cohort preprocessing concepts were presented in part at CBEB 2026, *IEEE Xplore, in press*).

---

## Key Features

- **Ringing-Free Localized Preprocessing (`lfplocal.pipeline`, `lfplocal.filters`, `lfplocal.artifacts`):**
  - Pre-filter robust median/MAD despiking + conditional ADC saturation/flatline detection (zero false positives on clean LFP, preventing $\sim 1$~s impulse ringing).
  - Forward--backward Yule--Walker autoregressive (`AR(16)`), PCHIP, linear, or segment-masked gap handling.
  - Zero-phase 4th-order Butterworth SOS high-pass (`1 Hz`, preserving Delta `1–4 Hz`) + single linear-phase `80 Hz` FIR low-pass (`501` taps).
  - Thomson multitaper sinusoidal line-noise removal (`cleanline_multitaper`, eliminating the `50 Hz` gamma-band spectral hole of IIR notches).
  - Exact zero-leakage non-overlapping chunks (`overlap=0.0`) or cosine-tapered Overlap-Add (`OLA`, `overlap=0.50`).
  - Optional native-rate **PARRM** stimulation artifact removal prior to polyphase decimation.
- **Single-Channel Literature Baselines (`lfplocal.baselines`):**
  - Legacy CBEB `v2` cleaner, whole-signal FIR & SOS-IIR, time-domain Hampel filter, Wavelet DWT BayesShrink denoising, Moving-Block Template Subtraction, and **PARRM** (Dastin-van Rijn *et al.*, 2021).
- **Spectral Parameterization & PAC (`lfplocal.spectral`, `lfplocal.pac`):**
  - Windowed Thomson multitaper PSD (and artifact-masked Welch PSD) with continuous sub-bin parabolic peak interpolation.
  - Dual $1/f^\chi$ aperiodic--periodic decomposition: **FOOOF/`specparam`-style** nonlinear least squares and **IRASA** (Wen & Liu, 2016).
  - Low-beta (`13–20 Hz`) and high-beta (`20–30 Hz`) sub-bands.
  - Edge-trimmed, bandwidth-checked Tort Modulation Index PAC with circular-shift surrogate $z$-scoring.
- **Synthetic Ground-Truth Benchmark (`lfplocal.synthetic`) & Hierarchical Inference (`lfplocal.inference`):**
  - Four-regime synthetic STN-LFP generator (`clean`, `spikes_drift`, `line_emg`, `dbs_130hz` at `2048 Hz`) + $1/f^\chi$ slope stress test.
  - BCa bootstrap, paired/cluster sign-flip and label permutations, cluster percentile bootstrap, Linear Mixed-Effects Models (LMM), and Benjamini--Hochberg FDR.

---

## Installation

```bash
git clone https://github.com/brunolfaustino/lfplocal.git
cd lfplocal
pip install -e ".[dev]"
pytest -v
```

---

## Reproducing the Paper

### 1. Ground-Truth Synthetic Benchmark (no external data required)
```bash
PYTHONPATH=. python3 experiments/run_synthetic_benchmark.py --seeds 12
```
Summary outputs are included in [`results/synthetic_benchmark/benchmark_report.md`](results/synthetic_benchmark/benchmark_report.md).

### 2. Empirical Bodleian/BNDU STN-LFP Re-Evaluation
Download the open Bodleian/BNDU STN-LFP dataset (CC BY-SA 4.0, DOI: `10.5287/bodleian:mzJ7YwXvo`) and pass its path to:
```bash
PYTHONPATH=. python3 experiments/run_bodleian_v3_analysis.py --raw-root /path/to/bodleian/raw
PYTHONPATH=. python3 experiments/generate_figures.py
```
Pre-computed aggregate tables, reports, and publication figures (300 DPI) are archived in [`results/`](results/).

---

## Repository Structure

```text
lfplocal/
├── lfplocal/          # Core Python package (filters, artifacts, baselines, pipeline, spectral, pac, synthetic, inference, io)
├── tests/             # Pytest unit test suite verifying filter flatness, CleanLine, MAD/AR, PARRM, FOOOF/IRASA, PAC, zero leakage
├── experiments/       # Reproducible benchmark, Bodleian v3 empirical analysis, and 300-DPI figure scripts
├── results/           # Summary CSV tables, Markdown reports, and publication figures (no raw patient data)
├── pyproject.toml
└── LICENSE
```

---

## Citation

If you use `lfplocal` or its synthetic STN-LFP benchmark in your research, please cite:

```bibtex
@article{faustino2026tnsre,
  author  = {Faustino, Bruno Luiz and de Albuquerque, Victor Hugo C.},
  title   = {Localized Artifact-Resilient Preprocessing and Aperiodic-Periodic Spectral Parameterization for Subthalamic Local Field Potentials: Dissociating Levodopa and Deep Brain Stimulation Biomarkers in Parkinson's Disease},
  journal = {IEEE Trans. Neural Syst. Rehabil. Eng.},
  year    = {2026},
  note    = {Submitted}
}

@inproceedings{faustino2026cbeb,
  author    = {Faustino, Bruno Luiz and Oliveira, Guilherme Lawrence Rebou{\c{c}}as and de Albuquerque, Victor Hugo C.},
  title     = {A Robust Chunked Preprocessing and Inference Pipeline for Long Subthalamic LFP Recordings: Beta-Band Effects of Levodopa and Deep Brain Stimulation in Parkinson's Disease},
  booktitle = {Proc. Brazilian Congress on Biomedical Engineering (CBEB)},
  publisher = {IEEE Xplore},
  year      = {2026},
  note      = {In press}
}
```
