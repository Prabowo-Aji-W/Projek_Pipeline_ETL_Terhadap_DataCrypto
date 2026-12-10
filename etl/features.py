"""Fitur kausal: hanya memakai candle yang sudah tutup sampai t (tanpa kebocoran)."""
from __future__ import annotations

import numpy as np

from .common import HOUR_MS

FEATURES = ["logret", "range", "dlogvol", "dlogntr", "taker_ratio", "hour_sin", "hour_cos"]
N_FEAT = len(FEATURES)


def compute_features(open_time_ms, high, low, close, volume, n_trades, taker_base) -> np.ndarray:
    """Matriks (n, 7) pada urutan baris. Nilai tak terdefinisi -> NaN."""
    n = len(close)
    X = np.full((n, N_FEAT), np.nan)
    with np.errstate(all="ignore"):
        if n > 1:
            X[1:, 0] = np.log(close[1:] / close[:-1])
            X[1:, 2] = np.diff(np.log1p(np.maximum(volume, 0)))
            X[1:, 3] = np.diff(np.log1p(np.maximum(n_trades, 0)))
        X[:, 1] = (high - low) / close
        X[:, 4] = np.where(np.isnan(volume), np.nan, np.where(volume > 0, taker_base / volume, 0.0))
        hr = (np.asarray(open_time_ms) // HOUR_MS) % 24
        X[:, 5], X[:, 6] = np.sin(2 * np.pi * hr / 24), np.cos(2 * np.pi * hr / 24)
    X[~np.isfinite(X)] = np.nan
    return X


def next_return(logret: np.ndarray) -> np.ndarray:
    """y[i] = logret[i+1] = ln(C(t+1)/C(t)) pada urutan baris."""
    return np.append(logret[1:], np.nan)
