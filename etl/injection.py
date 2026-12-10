"""Injeksi gangguan sintetis berlabel G1-G4 (proposal Bab 3.2.2). Deterministik menurut seed."""
from __future__ import annotations

import numpy as np
import pandas as pd

SC_ID = {"G1": 1, "G2": 2, "G3": 3, "G4": 4}
OHLC = ["open", "high", "low", "close"]


def inject(D0: pd.DataFrame, scenario: str, level: float, seed: int, sigma: np.ndarray,
           icfg: dict, asset_code: int = 0, eligible_before_ms: int | None = None,
           ranges: dict | None = None):
    """D0: baris bersih terurut (open_time_ms naik, indeks 0..n-1); sigma: std log-return 168 jam
    per baris. Keluaran: (D dengan kolom `corrupt`, array open_time_ms slot yang dihapus (G3))."""
    rng = np.random.default_rng(np.random.SeedSequence(
        [int(seed), SC_ID[scenario], int(round(level * 1000)), int(asset_code)]))
    r = {"g4a": icfg["g4a_depth"], "g4b": icfg["g4b_k"], "g4c": icfg["g4c_factor"], **(ranges or {})}
    D0 = D0.reset_index(drop=True)
    n = len(D0)
    elig = np.arange(n) if eligible_before_ms is None else np.flatnonzero(
        D0["open_time_ms"].to_numpy() < eligible_before_ms)
    k = int(round(level * len(elig)))
    sel = np.sort(rng.choice(elig, size=k, replace=False))
    D = D0.copy()
    D["corrupt"] = False
    deleted = np.array([], dtype="int64")

    if scenario == "G1":                                   # nilai kosong
        cols = rng.integers(0, 5, size=k)
        names = np.array(OHLC + ["volume"])
        for j in range(5):
            D.loc[sel[cols == j], names[j]] = np.nan
        D.loc[sel, "corrupt"] = True

    elif scenario == "G2":                                 # duplikasi (salinan setelah asli)
        dup = D0.iloc[sel].copy()
        dup["corrupt"] = True
        D["_o"], dup["_o"] = 0, 1
        D = pd.concat([D, dup]).sort_values(["open_time_ms", "_o"], kind="mergesort") \
              .drop(columns="_o").reset_index(drop=True)

    elif scenario == "G3":                                 # timestamp hilang
        deleted = D0["open_time_ms"].to_numpy()[sel]
        D = D.drop(index=sel).reset_index(drop=True)

    elif scenario == "G4":                                 # perubahan harga/volume
        a, b, c = np.array_split(rng.permutation(sel), 3)
        o, cl = D0["open"].to_numpy(float), D0["close"].to_numpy(float)
        D.loc[a, "high"] = np.maximum(o[a], cl[a]) * (1 - rng.uniform(*r["g4a"], len(a)))   # G4a
        s = np.nan_to_num(np.asarray(sigma, float)[b], nan=np.nanmedian(sigma))             # G4b
        f = np.maximum(1 + rng.choice([-1, 1], len(b)) * rng.uniform(*r["g4b"], len(b)) * s, 0.05)
        for col in OHLC:
            D.loc[b, col] = D0[col].to_numpy(float)[b] * f
        fv = rng.uniform(*r["g4c"], len(c))                                                  # G4c
        v = D0["volume"].to_numpy(float)[c]
        D.loc[c, "volume"] = np.where(rng.random(len(c)) < 0.5, v * fv, v / fv)
        D.loc[sel, "corrupt"] = True
    else:
        raise ValueError(scenario)
    return D, deleted
