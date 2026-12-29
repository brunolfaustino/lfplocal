# `lfplocal`

**Localized, artifact-resilient preprocessing, aperiodic-periodic ($1/f^\chi$) spectral parameterization, multi-dataset benchmarking, and strictly causal streaming for single-channel non-stationary neural recordings.**

Companion open-source Python package for our *IEEE Open Journal of Signal Processing (OJSP)* submission: *"Localized Artifact-Resilient Preprocessing and Aperiodic-Periodic Spectral Parameterization for Single-Channel Non-Stationary Neural Signals: Theory, Multi-Dataset Benchmarking, and Subthalamic LFP Validation"* (preliminary within-cohort preprocessing concepts were presented in part at CBEB 2026, *IEEE Xplore, in press*).

---

## Key Features

- **Ringing-Free Localized Preprocessing (`lfplocal.pipeline`, `lfplocal.filters`, `lfplocal.artifacts`):**
  - Optional native-rate stimulation pulse suppression prior to polyphase anti-aliasing decimation: **PARRM** or high-pass-embedded **SMARTA** (`use_smarta_native=True`, computing Gavish-Donoho optimal singular-value shrinkage on $>80\text{ Hz}$ pulse morphology with temporal-exclusion guard $|i-j| \ge 30$).
  - Pre-filter robust median/MAD despiking + conditional ADC saturation/flatline detection (preventing $\sim 1\text{ s}$ filter-induced impulse ringing).
  - Forward-backward Yule-Walker autoregressive (`AR(16)`), PCHIP, linear, or segment-masked gap repair.
  - Zero-phase 4th-order Butterworth SOS high-pass (`1 Hz`, preserving Delta `1-4 Hz`) + single linear-phase `80 Hz` FIR low-pass (`501` taps).
  - Thomson multitaper sinusoidal line-noise removal (`cleanline_multitaper`, eliminating the `50 Hz` gamma-band spectral hole of IIR notches).
  - Exact zero-leakage non-overlapping chunks (`overlap=0.0`) or raised-cosine Overlap-Add (`OLA`, `overlap=0.50`).
  - **Strictly Causal Streaming Variant (`preprocess_causal_streaming`):** $0.0\text{ ms}$ algorithmic lookahead, $6.29\text{ ms}$ beta-band group delay at $20\text{ Hz}$, causal 4th-order Butterworth SOS cascade, trailing-window MAD despiking, and causal LMS sinusoidal line canceller.
- **12+ Single-Channel Literature Baselines (`lfplocal.baselines`):**
  - High-pass-embedded **SMARTA**, **PARRM**, **VMD** (Dragomiretskiy & Zosso, 2014), Hankel-matrix **SSA**, **SWT BayesShrink**, **DWT BayesShrink**, **Adaptive Comb LMS**, Moving-Block Template Subtraction, Hampel Filter, Whole-Record SOS-IIR, Whole-Record FIR, and Legacy Chunked FIR.
- **Spectral Parameterization, PAC & Evaluation Metrics (`lfplocal.spectral`, `lfplocal.pac`, `lfplocal.metrics`):**
  - Windowed Thomson multitaper PSD with sub-bin parabolic peak interpolation.
  - Dual $1/f^\chi$ aperiodic-periodic decomposition: **FOOOF/`specparam`-style** nonlinear least squares and **IRASA** (Wen & Liu, 2016).
  - Edge-trimmed, bandwidth-checked Tort Modulation Index PAC with circular-shift surrogate $z$-scoring.
  - Comprehensive time-domain (`RMSE`, `NRMSE`, `MAE`, `Pearson r`, `SNR_in/out`, `Delta-SNR`), spectral (`LSD`, band errors), $1/f^\chi$ (`|Delta chi|`, peak bias), and chunk-boundary discontinuity metrics.
- **Multi-Dataset I/O, Synthetic Benchmark & Hierarchical Inference (`lfplocal.io`, `lfplocal.synthetic`, `lfplocal.inference`):**
  - Pure-NumPy BrainVision reader for **NEMAR `nm001029`** (45 recordings, 22 kHz real agar-phantom DBS) and MAT/HDF5 loader for **Bodleian/BNDU** STN-LFP cohorts.
  - Four-regime synthetic generator (`clean`, `spikes_drift`, `line_emg`, `dbs_130hz`) + $1/f^\chi$ stress test.
  - BCa bootstrap, paired/cluster sign-flip and label permutations, cluster percentile bootstrap, Linear Mixed-Effects Models (LMM), Cliff's $\delta$, and Benjamini-Hochberg FDR.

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

### 1. Ground-Truth Synthetic Benchmark, Ablation, Sensitivity & Scaling (no external data required)
```bash
PYTHONPATH=. python3 experiments/run_synthetic_benchmark.py --seeds 12
PYTHONPATH=. python3 experiments/run_ablation_sensitivity_scaling.py --seeds 12 --sweep-seeds 8
```
Summary outputs are included in [`results/synthetic_benchmark/`](results/synthetic_benchmark/) and [`results/ojsp_phase2/ablation_scaling/`](results/ojsp_phase2/ablation_scaling/).

### 2. Semi-Synthetic Real-LFP Benchmark on NEMAR `nm001029` (45 recordings, 22 kHz)
Download the public NEMAR `nm001029` dataset (CC0-1.0, DOI: `10.82901/nemar.nm001029`) and run:
```bash
PYTHONPATH=. python3 experiments/run_nm001029_benchmark.py --data-root /path/to/nm001029
PYTHONPATH=. python3 experiments/generate_ojsp_phase2_figures.py
```
Pre-computed tables, paired Wilcoxon + Cliff's $\delta$ + BH-FDR statistics, and 300-DPI figures are archived in [`results/ojsp_phase2/`](results/ojsp_phase2/).

### 3. Empirical Bodleian/BNDU STN-LFP Validation
Download the public Bodleian/BNDU STN-LFP dataset (CC BY-SA 4.0, DOI: `10.5287/bodleian:mzJ7YwXvo`) and run:
```bash
PYTHONPATH=. python3 experiments/run_bodleian_v3_analysis.py --raw-root /path/to/bodleian/raw
PYTHONPATH=. python3 experiments/generate_figures.py
```
Pre-computed aggregate tables, reports, and publication figures (300 DPI) are archived in [`results/bodleian_v3/`](results/bodleian_v3/) and [`results/figures/`](results/figures/).

---

## Repository Structure

```text
lfplocal/
├── lfplocal/          # Core package (filters, artifacts, baselines, pipeline, spectral, pac, metrics, synthetic, inference, io)
├── tests/             # Pytest unit suite (13 tests covering filter flatness, CleanLine, MAD/AR, PARRM, SMARTA, VMD, SSA, SWT, causal streaming, FOOOF/IRASA, PAC)
├── experiments/       # Reproducible scripts for synthetic, ablation/scaling, NEMAR nm001029, Bodleian/BNDU, and 300-DPI figures
├── results/           # Summary CSV tables, Markdown reports, and 300-DPI figures (no raw patient data)
├── pyproject.toml
└── LICENSE
```

---

## Citation

If you use `lfplocal` or its benchmarks in your research, please cite:

```bibtex
@article{faustino2026ojsp,
  author  = {Faustino, Bruno Luiz and de Albuquerque, Victor Hugo C.},
  title   = {Localized Artifact-Resilient Preprocessing and Aperiodic-Periodic Spectral Parameterization for Single-Channel Non-Stationary Neural Signals: Theory, Multi-Dataset Benchmarking, and Subthalamic LFP Validation},
  journal = {IEEE Open Journal of Signal Processing},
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
