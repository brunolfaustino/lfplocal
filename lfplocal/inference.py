"""Small-n nonparametric and hierarchical inference utilities for STN-LFP.

Provides:
- BCa bootstrap confidence intervals for medians and median differences
- Paired sign-flip and independent group-label permutation tests
- Benjamini-Hochberg FDR control
- Cluster percentile bootstrap (honouring known subject IDs in Medication and
  synthetic k=1..4 virtual subjects in DBS)
- Linear Mixed-Effects Model (LMM) via statsmodels for subject-clustered
  Medication comparisons (hemispheres nested within subjects).
"""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.formula.api as smf

EPS = 1e-12


def _safe_percentile(boots: np.ndarray, alpha: float) -> Tuple[float, float]:
    lo, hi = np.percentile(boots, [100.0 * alpha / 2.0, 100.0 * (1.0 - alpha / 2.0)])
    return float(lo), float(hi)


def _bca_quantiles(z0: float, a_acc: float, alpha: float) -> Tuple[float, float]:
    z_lo = stats.norm.ppf(alpha / 2.0)
    z_hi = stats.norm.ppf(1.0 - alpha / 2.0)
    den_lo = 1.0 - a_acc * (z0 + z_lo)
    den_hi = 1.0 - a_acc * (z0 + z_hi)
    den_lo = den_lo if abs(den_lo) > EPS else EPS
    den_hi = den_hi if abs(den_hi) > EPS else EPS
    a1 = float(np.clip(stats.norm.cdf(z0 + (z0 + z_lo) / den_lo), 1e-6, 1.0 - 1e-6))
    a2 = float(np.clip(stats.norm.cdf(z0 + (z0 + z_hi) / den_hi), 1e-6, 1.0 - 1e-6))
    return a1, a2


def bca_ci_median(
    values: np.ndarray, n_boot: int = 2000, alpha: float = 0.05, random_state: int = 42
) -> Tuple[float, float, float]:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    n = len(values)
    if n < 2:
        return float("nan"), float("nan"), float("nan")
    theta_hat = float(np.median(values))
    rng = np.random.default_rng(random_state)
    boots = np.median(values[rng.integers(0, n, size=(n_boot, n))], axis=1)
    prop = float(np.mean(boots < theta_hat))
    if prop <= 0.0 or prop >= 1.0:
        lo, hi = _safe_percentile(boots, alpha)
        return theta_hat, lo, hi
    z0 = float(stats.norm.ppf(prop))
    jack = np.array([np.median(np.delete(values, i)) for i in range(n)])
    jm = jack.mean()
    den = 6.0 * float(np.sum((jm - jack) ** 2)) ** 1.5
    a_acc = float(np.sum((jm - jack) ** 3)) / den if den > EPS else 0.0
    a1, a2 = _bca_quantiles(z0, a_acc, alpha)
    return theta_hat, float(np.percentile(boots, 100.0 * a1)), float(np.percentile(boots, 100.0 * a2))


def bca_ci_between_median_diff(
    a: np.ndarray, b: np.ndarray, n_boot: int = 2000, alpha: float = 0.05, random_state: int = 42
) -> Tuple[float, float, float]:
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    na, nb = len(a), len(b)
    if na < 2 or nb < 2:
        return float("nan"), float("nan"), float("nan")
    theta_hat = float(np.median(a) - np.median(b))
    rng = np.random.default_rng(random_state)
    boots = np.median(a[rng.integers(0, na, size=(n_boot, na))], axis=1) - np.median(
        b[rng.integers(0, nb, size=(n_boot, nb))], axis=1
    )
    prop = float(np.mean(boots < theta_hat))
    if prop <= 0.0 or prop >= 1.0:
        lo, hi = _safe_percentile(boots, alpha)
        return theta_hat, lo, hi
    z0 = float(stats.norm.ppf(prop))
    ma, mb = float(np.median(a)), float(np.median(b))
    jack = np.concatenate(
        [[np.median(np.delete(a, i)) - mb for i in range(na)], [ma - np.median(np.delete(b, j)) for j in range(nb)]]
    )
    jm = jack.mean()
    den = 6.0 * float(np.sum((jm - jack) ** 2)) ** 1.5
    a_acc = float(np.sum((jm - jack) ** 3)) / den if den > EPS else 0.0
    a1, a2 = _bca_quantiles(z0, a_acc, alpha)
    return theta_hat, float(np.percentile(boots, 100.0 * a1)), float(np.percentile(boots, 100.0 * a2))


def permutation_paired_sign_flip(
    deltas: np.ndarray, n_perm: int = 10000, random_state: int = 42
) -> Tuple[float, float]:
    deltas = np.asarray(deltas, dtype=float)
    deltas = deltas[np.isfinite(deltas)]
    n = len(deltas)
    if n < 2:
        return float("nan"), float("nan")
    obs = float(np.median(deltas))
    rng = np.random.default_rng(random_state)
    signs = rng.choice([-1.0, 1.0], size=(n_perm, n))
    perm = np.median(signs * deltas, axis=1)
    p = float((np.sum(np.abs(perm) >= abs(obs) - 1e-15) + 1) / (n_perm + 1))
    return obs, p


def permutation_cluster_sign_flip(
    deltas: np.ndarray, cluster_ids: np.ndarray, n_perm: int = 10000, random_state: int = 42
) -> Tuple[float, float]:
    """Cluster-level sign-flip permutation test (flips sign per subject, respecting hemisphere correlation)."""
    deltas = np.asarray(deltas, dtype=float)
    cluster_ids = np.asarray(cluster_ids)
    fin = np.isfinite(deltas)
    deltas, cluster_ids = deltas[fin], cluster_ids[fin]
    if len(deltas) < 2:
        return float("nan"), float("nan")
    uniq, inv = np.unique(cluster_ids, return_inverse=True)
    n_c = len(uniq)
    if n_c < 2:
        return float(np.median(deltas)), float("nan")
    obs = float(np.median(deltas))
    rng = np.random.default_rng(random_state)
    c_signs = rng.choice([-1.0, 1.0], size=(n_perm, n_c))
    obs_signs = c_signs[:, inv]
    perm = np.median(obs_signs * deltas[None, :], axis=1)
    p = float((np.sum(np.abs(perm) >= abs(obs) - 1e-15) + 1) / (n_perm + 1))
    return obs, p


def permutation_between_median_diff(
    a: np.ndarray, b: np.ndarray, n_perm: int = 10000, random_state: int = 42
) -> Tuple[float, float]:
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    na, nb = len(a), len(b)
    if na < 2 or nb < 2:
        return float("nan"), float("nan")
    obs = float(np.median(a) - np.median(b))
    pool = np.concatenate([a, b])
    rng = np.random.default_rng(random_state)
    perm = np.empty(n_perm, dtype=float)
    buf = pool.copy()
    for i in range(n_perm):
        rng.shuffle(buf)
        perm[i] = np.median(buf[:na]) - np.median(buf[na:])
    p = float((np.sum(np.abs(perm) >= abs(obs) - 1e-15) + 1) / (n_perm + 1))
    return obs, p


def cluster_percentile_ci_median(
    values: np.ndarray,
    cluster_ids: np.ndarray,
    n_boot: int = 2000,
    alpha: float = 0.05,
    random_state: int = 42,
) -> Tuple[float, float, float]:
    values = np.asarray(values, dtype=float)
    cluster_ids = np.asarray(cluster_ids)
    fin = np.isfinite(values)
    values, cluster_ids = values[fin], cluster_ids[fin]
    if len(values) < 2:
        return float("nan"), float("nan"), float("nan")
    obs = float(np.median(values))
    uniq = np.unique(cluster_ids)
    nc = len(uniq)
    if nc < 2:
        return obs, float("nan"), float("nan")
    by_c = [np.where(cluster_ids == c)[0] for c in uniq]
    rng = np.random.default_rng(random_state)
    boots = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        draw = rng.integers(0, nc, size=nc)
        idx = np.concatenate([by_c[s] for s in draw])
        boots[b] = float(np.median(values[idx]))
    lo, hi = _safe_percentile(boots, alpha)
    return obs, lo, hi


def cluster_percentile_ci_between(
    a_vals: np.ndarray,
    a_clusters: np.ndarray,
    b_vals: np.ndarray,
    b_clusters: np.ndarray,
    n_boot: int = 2000,
    alpha: float = 0.05,
    random_state: int = 42,
) -> Tuple[float, float, float]:
    a_vals, a_clusters = np.asarray(a_vals, dtype=float), np.asarray(a_clusters)
    b_vals, b_clusters = np.asarray(b_vals, dtype=float), np.asarray(b_clusters)
    fa, fb = np.isfinite(a_vals), np.isfinite(b_vals)
    a_vals, a_clusters = a_vals[fa], a_clusters[fa]
    b_vals, b_clusters = b_vals[fb], b_clusters[fb]
    if len(a_vals) < 2 or len(b_vals) < 2:
        return float("nan"), float("nan"), float("nan")
    obs = float(np.median(a_vals) - np.median(b_vals))
    ua, ub = np.unique(a_clusters), np.unique(b_clusters)
    if len(ua) < 2 or len(ub) < 2:
        return obs, float("nan"), float("nan")
    by_a = [np.where(a_clusters == c)[0] for c in ua]
    by_b = [np.where(b_clusters == c)[0] for c in ub]
    rng = np.random.default_rng(random_state)
    boots = np.empty(n_boot, dtype=float)
    for k in range(n_boot):
        ia = np.concatenate([by_a[s] for s in rng.integers(0, len(ua), size=len(ua))])
        ib = np.concatenate([by_b[s] for s in rng.integers(0, len(ub), size=len(ub))])
        boots[k] = float(np.median(a_vals[ia]) - np.median(b_vals[ib]))
    lo, hi = _safe_percentile(boots, alpha)
    return obs, lo, hi


def random_cluster_assignment(n_obs: int, k: int, random_state: int) -> np.ndarray:
    rng = np.random.default_rng(random_state)
    n_c = max(1, int(np.ceil(n_obs / max(1, k))))
    perm = rng.permutation(n_obs)
    out = np.empty(n_obs, dtype=int)
    for i, idx in enumerate(perm):
        out[idx] = i % n_c
    return out


def benjamini_hochberg(pvals: np.ndarray) -> np.ndarray:
    p = np.asarray(pvals, dtype=float)
    n = len(p)
    if n == 0:
        return p.copy()
    order = np.argsort(p)
    ranked = np.empty(n, dtype=int)
    ranked[order] = np.arange(1, n + 1)
    adj = np.minimum(p * n / ranked, 1.0)
    s_adj = np.minimum.accumulate(adj[order][::-1])[::-1]
    out = np.empty(n, dtype=float)
    out[order] = s_adj
    return out


def fit_lmm_subject_delta(deltas: np.ndarray, subject_ids: np.ndarray) -> Dict[str, float]:
    """Random-intercept Linear Mixed-Effects Model for paired deltas nested in subjects.

    Model: ``delta ~ 1 + (1 | subject)``. Tests whether the population-level
    mean ON-OFF difference departs from zero while accounting for bilateral
    hemisphere correlation within subjects.
    """
    df = pd.DataFrame({"delta": np.asarray(deltas, dtype=float), "subject": np.asarray(subject_ids)})
    df = df.dropna()
    if len(df) < 4 or df["subject"].nunique() < 3:
        return {"lmm_intercept": float("nan"), "lmm_se": float("nan"), "lmm_p": float("nan")}
    try:
        md = smf.mixedlm("delta ~ 1", df, groups=df["subject"])
        mdf = md.fit(reml=True, method="lbfgs")
        est = float(mdf.fe_params["Intercept"])
        se = float(mdf.bse_fe["Intercept"])
        p = float(mdf.pvalues["Intercept"])
        return {"lmm_intercept": est, "lmm_se": se, "lmm_p": p}
    except Exception:
        return {"lmm_intercept": float("nan"), "lmm_se": float("nan"), "lmm_p": float("nan")}
