"""Uji statistik: Diebold-Mariano (HAC Newey-West + koreksi HLN), Holm, bootstrap blok, Wilcoxon, ADF."""
from __future__ import annotations

import numpy as np
from scipy import stats as st


def nw_var_mean(d: np.ndarray, lags=None) -> float:
    n = len(d)
    m = int(4 * (n / 100) ** (2 / 9)) if lags in (None, "auto") else int(lags)
    dc = d - d.mean()
    s = dc @ dc / n
    for k in range(1, m + 1):
        s += 2 * (1 - k / (m + 1)) * (dc[k:] @ dc[:-k] / n)
    return max(s, 1e-300) / n


def dm_test(loss_a, loss_b, lags="auto") -> dict:
    """d = loss_a - loss_b; statistik negatif -> A lebih baik. Horizon 1, koreksi HLN, t(n-1)."""
    d = np.asarray(loss_a, float) - np.asarray(loss_b, float)
    n = len(d)
    if n < 30 or not np.isfinite(d).all() or np.allclose(d, 0):
        return {"dm_stat": np.nan, "dm_p": np.nan, "n": n, "mean_d": float(d.mean()) if n else np.nan}
    stat = d.mean() / np.sqrt(nw_var_mean(d, lags)) * np.sqrt((n - 1) / n)
    return {"dm_stat": float(stat), "dm_p": float(2 * st.t.sf(abs(stat), n - 1)),
            "n": n, "mean_d": float(d.mean())}


def holm(p) -> np.ndarray:
    p = np.asarray(p, float)
    out = np.full(len(p), np.nan)
    ok = np.flatnonzero(np.isfinite(p))
    order = ok[np.argsort(p[ok])]
    m, run = len(order), 0.0
    for i, j in enumerate(order):
        run = max(run, min(1.0, (m - i) * p[j]))
        out[j] = run
    return out


def block_bootstrap_delta(ea, eb, block=24, B=1000, seed=0, alpha=0.05) -> dict:
    """Selisih MAE dan RMSE (A - B) dengan CI bootstrap blok tak tumpang tindih."""
    ea, eb = np.asarray(ea, float), np.asarray(eb, float)
    n = len(ea)
    nb = int(np.ceil(n / block))
    edges = np.arange(0, nb * block, block)
    seg = lambda x: np.add.reduceat(x, edges)
    sz = np.diff(np.append(edges, n)).astype(float)
    S = {"aa": seg(np.abs(ea)), "ab": seg(np.abs(eb)), "sa": seg(ea ** 2), "sb": seg(eb ** 2)}
    idx = np.random.default_rng(seed).integers(0, nb, size=(B, nb))
    tot = sz[idx].sum(1)
    g = lambda k: S[k][idx].sum(1)
    mae = g("aa") / tot - g("ab") / tot
    rmse = np.sqrt(g("sa") / tot) - np.sqrt(g("sb") / tot)
    lo, hi = 100 * alpha / 2, 100 * (1 - alpha / 2)
    return {"d_mae": float(np.abs(ea).mean() - np.abs(eb).mean()),
            "d_mae_lo": float(np.percentile(mae, lo)), "d_mae_hi": float(np.percentile(mae, hi)),
            "d_rmse": float(np.sqrt((ea ** 2).mean()) - np.sqrt((eb ** 2).mean())),
            "d_rmse_lo": float(np.percentile(rmse, lo)), "d_rmse_hi": float(np.percentile(rmse, hi))}


def wilcoxon_folds(deltas) -> dict:
    d = np.asarray(deltas, float)
    d = d[np.isfinite(d)]
    if len(d) < 3 or np.allclose(d, 0):
        return {"wilcoxon_p": np.nan, "n_folds": len(d)}
    return {"wilcoxon_p": float(st.wilcoxon(d).pvalue), "n_folds": len(d)}


def adf_pvalue(d) -> float:
    try:
        from statsmodels.tsa.stattools import adfuller
        return float(adfuller(np.asarray(d, float), maxlag=12, autolag=None)[1])
    except Exception:
        return np.nan
