"""Regression and the reassignment permutation null.

The inferential workhorse here is not the t-statistic, it is the permutation
test in :func:`permutation_test`. Its null is the one the archive itself
sampled from: *any bijection of the fixed label set onto the graph's nodes is
as good as any other*. Resampling that bijection holds the graph structure, the
label set, the node count and the task difficulty exactly fixed, so a
significant result cannot be a size effect wearing a disguise. Nothing about it
depends on normal errors or on n being large, which matters at n=36.

OLS is hand-rolled to keep the dependency footprint at numpy/scipy; the design
matrices here are tiny and well conditioned.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np
from scipy import stats as sps


@dataclass(frozen=True)
class OLSResult:
    names: tuple[str, ...]
    beta: np.ndarray
    se: np.ndarray
    tstat: np.ndarray
    pvalue: np.ndarray
    r2: np.ndarray
    n: int
    df_resid: int

    def coefficient(self, name: str) -> tuple[float, float, float]:
        i = self.names.index(name)
        return float(self.beta[i]), float(self.se[i]), float(self.pvalue[i])


def ols(y: np.ndarray, X: np.ndarray, names: Sequence[str]) -> OLSResult:
    """Ordinary least squares with classical standard errors."""

    y = np.asarray(y, dtype=float).ravel()
    X = np.asarray(X, dtype=float)
    n, k = X.shape
    if n <= k:
        raise ValueError(f"n={n} observations cannot fit k={k} parameters")

    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    df_resid = n - k
    sigma2 = float(resid @ resid) / df_resid
    xtx_inv = np.linalg.pinv(X.T @ X)
    se = np.sqrt(np.maximum(np.diag(xtx_inv) * sigma2, 0.0))
    with np.errstate(divide="ignore", invalid="ignore"):
        tstat = np.where(se > 0, beta / se, np.nan)
    pvalue = 2.0 * sps.t.sf(np.abs(tstat), df_resid)
    ss_res = float(resid @ resid)
    ss_tot = float(((y - y.mean()) ** 2).sum())
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else np.nan
    return OLSResult(
        names=tuple(names),
        beta=beta,
        se=se,
        tstat=tstat,
        pvalue=pvalue,
        r2=np.asarray(r2),
        n=n,
        df_resid=df_resid,
    )


def zscore(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    sd = np.nanstd(values)
    if not np.isfinite(sd) or sd == 0:
        return np.zeros_like(values)
    return (values - np.nanmean(values)) / sd


def build_design(
    feature: np.ndarray,
    controls: dict[str, np.ndarray] | None = None,
    standardise: bool = True,
) -> tuple[np.ndarray, tuple[str, ...]]:
    """``[intercept, feature, *controls]`` with continuous columns z-scored.

    Standardising makes the feature coefficient read as "outcome change per SD
    of geometry", which is the only scale on which different embedding spaces
    are comparable.
    """

    columns = [np.ones(len(feature))]
    names = ["const"]
    columns.append(zscore(feature) if standardise else np.asarray(feature, float))
    names.append("feature")
    for name, values in (controls or {}).items():
        values = np.asarray(values, dtype=float)
        columns.append(zscore(values) if standardise else values)
        names.append(name)
    return np.column_stack(columns), tuple(names)


def permutation_test(
    y: np.ndarray,
    observed_feature: np.ndarray,
    null_feature_draws: Callable[[np.random.Generator], np.ndarray],
    controls: dict[str, np.ndarray] | None = None,
    iterations: int = 10_000,
    seed: int = 20_260_724,
) -> dict[str, float]:
    """Two-sided permutation p-value for the feature coefficient.

    ``null_feature_draws`` must return one feature vector (one value per graph)
    recomputed under a fresh random reassignment of labels to nodes. The
    outcomes ``y`` are never touched, so the null is specifically "geometry of
    the assignment is unrelated to the outcome", not "the graphs are
    exchangeable".
    """

    y = np.asarray(y, dtype=float)
    finite = np.isfinite(y) & np.isfinite(observed_feature)
    if controls:
        for values in controls.values():
            finite &= np.isfinite(np.asarray(values, dtype=float))
    if finite.sum() < 5:
        return {
            "beta": np.nan,
            "p_permutation": np.nan,
            "p_analytic": np.nan,
            "n": int(finite.sum()),
            "iterations": 0,
            "null_sd": np.nan,
        }

    sub_controls = (
        {name: np.asarray(v, float)[finite] for name, v in controls.items()}
        if controls
        else None
    )
    X, names = build_design(observed_feature[finite], sub_controls)
    fit = ols(y[finite], X, names)
    beta_obs, _, p_analytic = fit.coefficient("feature")

    rng = np.random.default_rng(seed)
    null = np.empty(iterations, dtype=float)
    completed = 0
    for i in range(iterations):
        draw = null_feature_draws(rng)
        draw = np.asarray(draw, dtype=float)
        ok = finite & np.isfinite(draw)
        if ok.sum() < 5:
            null[i] = np.nan
            continue
        controls_i = (
            {name: np.asarray(v, float)[ok] for name, v in controls.items()}
            if controls
            else None
        )
        Xi, names_i = build_design(draw[ok], controls_i)
        try:
            null[i] = ols(y[ok], Xi, names_i).coefficient("feature")[0]
        except (np.linalg.LinAlgError, ValueError):
            null[i] = np.nan
        completed += 1

    null = null[np.isfinite(null)]
    if null.size == 0:
        p_perm = np.nan
    else:
        # +1 correction keeps the test valid (Phipson & Smyth 2010).
        extreme = int((np.abs(null) >= abs(beta_obs)).sum())
        p_perm = (extreme + 1) / (null.size + 1)

    return {
        "beta": float(beta_obs),
        "p_permutation": float(p_perm),
        "p_analytic": float(p_analytic),
        "n": int(finite.sum()),
        "iterations": int(null.size),
        "null_sd": float(null.std()) if null.size else np.nan,
        "r2": float(fit.r2),
    }


def holm(pvalues: Sequence[float]) -> np.ndarray:
    """Holm-Bonferroni step-down adjustment, NaN-safe."""

    p = np.asarray(pvalues, dtype=float)
    out = np.full(p.shape, np.nan)
    valid = np.flatnonzero(np.isfinite(p))
    if valid.size == 0:
        return out
    order = valid[np.argsort(p[valid])]
    m = len(order)
    running = 0.0
    for rank, idx in enumerate(order):
        adjusted = (m - rank) * p[idx]
        running = max(running, adjusted)
        out[idx] = min(1.0, running)
    return out


def spearman(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 3:
        return float("nan"), float("nan")
    result = sps.spearmanr(x[ok], y[ok])
    return float(result.statistic), float(result.pvalue)
