"""Walk-forward (jendela latih membesar) dan persiapan data per lipatan.

Semua statistik yang dipelajari (median pengisi, scaler, Isolation Forest, persentil winsorizing)
dihitung HANYA dari baris dengan slot <= train_end (tidak ada data uji; lihat tests/test_leakage.py).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view
from sklearn.ensemble import IsolationForest

from .common import HOUR_MS, grid_spec
from .variants import BIG, VariantFrame


@dataclass
class Fold:
    k: int
    start: int   # slot awal blok uji (inklusif)
    end: int     # slot akhir blok uji (eksklusif)


@dataclass
class FoldData:
    Xtr: np.ndarray
    ytr: np.ndarray
    Xva: np.ndarray
    yva: np.ndarray
    Xte: np.ndarray
    te_slot: np.ndarray
    te_base: np.ndarray
    state: dict


def make_folds(cfg) -> list[Fold]:
    s0, N = grid_spec(cfg)
    w = cfg["walkforward"]
    t0 = pd.Timestamp(w["first_test_start"], tz="UTC")
    slot = lambda t: int((t.timestamp() * 1000 - s0) // HOUR_MS)
    out = []
    for k in range(w["n_folds"]):
        a = t0 + pd.DateOffset(months=w["fold_months"] * k)
        b = t0 + pd.DateOffset(months=w["fold_months"] * (k + 1))
        if slot(a) >= N:
            break
        out.append(Fold(k, slot(a), min(slot(b), N)))
    return out


def winsorize_anomalies(feat, imputed, row_train, cfg, seed):
    """V4: tandai anomali (IF + aturan z), winsorize return pada persentil 1/99 return latih."""
    a = cfg["anomaly"]
    lr = feat[:, 0]
    usable = (~imputed) & np.isfinite(feat[:, :5]).all(axis=1)
    tr = row_train & usable
    flags = np.zeros(len(feat), bool)
    if tr.sum() >= 100:
        iso = IsolationForest(n_estimators=a["if_n_estimators"], contamination=a["if_contamination"],
                              random_state=seed, n_jobs=1).fit(feat[tr, :5])
        flags[usable] = iso.predict(feat[usable, :5]) == -1
        fin = row_train & np.isfinite(lr)
        mu, sd = lr[fin].mean(), lr[fin].std()
        with np.errstate(invalid="ignore"):
            flags |= usable & (np.abs(lr - mu) > a["stat_rule_z"] * sd)
    fin = row_train & np.isfinite(lr)
    q01, q99 = np.percentile(lr[fin], [1, 99]) if fin.any() else (-np.inf, np.inf)
    lrw = np.where(flags & np.isfinite(lr), np.clip(lr, q01, q99), lr)
    f2 = feat.copy()
    f2[:, 0] = lrw
    return f2, np.append(lrw[1:], np.nan), flags, (q01, q99)


def prepare(vf: VariantFrame, fold: Fold, L: int, cfg, variant: str, seed: int = 0) -> FoldData:
    _, N = grid_spec(cfg)
    val_hours = cfg["walkforward"]["val_months"] * 30 * 24
    train_end = fold.start - L                  # jeda L jam: jendela uji tak menyentuh target latih
    val_start = train_end - val_hours
    feat = vf.feat.copy()
    y = vf.y.copy()
    row_train = vf.slot <= train_end
    q = (np.nan, np.nan)
    if variant == "V4":
        feat, y, _, q = winsorize_anomalies(feat, vf.imputed, row_train, cfg, seed)
    with np.errstate(all="ignore"):
        med = np.nanmedian(np.where(row_train[:, None], feat, np.nan), axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    feat = np.where(np.isfinite(feat), feat, med)             # V1: isi median data latih
    mean, std = feat[row_train].mean(0), feat[row_train].std(0)
    std = np.where(std < 1e-12, 1.0, std)
    Z = ((feat - mean) / std).astype(np.float32)
    F = Z.shape[1]
    state = {"median": med, "mean": mean, "std": std, "winsor_q": q, "train_end": train_end}
    empty = np.zeros((0, L, F), np.float32)
    if len(Z) < L:
        return FoldData(empty, np.array([]), empty, np.array([]), empty, np.array([], int),
                        np.array([]), state)
    W = sliding_window_view(Z, (L, F))[:, 0]                  # (n-L+1, L, F) -> baris r=i+L-1
    sl, sn, yy, cb = vf.slot[L - 1:], vf.slot_next[L - 1:], y[L - 1:], vf.close_base[L - 1:]
    ok = np.isfinite(yy)
    tr = ok & (sn <= val_start)
    va = ok & (sn > val_start) & (sn <= train_end)
    te = (sl >= fold.start) & (sl < min(fold.end, N - 1))
    idx = np.flatnonzero(te)[::-1]                            # satu sampel per slot (yang terakhir)
    _, first = np.unique(sl[idx], return_index=True)
    idx = np.sort(idx[first])
    return FoldData(W[tr], yy[tr], W[va], yy[va], W[idx], sl[idx], cb[idx], state)
