"""Aturan validasi R1-R8 (proposal Bab 3.2.1). R1-R7 -> karantina, R8 -> hanya menandai."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .common import HOUR_MS

CODES = ["R1", "R2", "R3", "R4", "R5", "R6", "R7"]


def apply_rules(df: pd.DataFrame, tol: float = 1e-3, key=("open_time_ms",)) -> pd.DataFrame:
    """Kembalikan flag lulus (True = lulus) r1..r8, is_duplicate, is_valid (R1-R7)."""
    f = lambda c: df[c].to_numpy(float)
    o, h, l, c, v, q, n = (f(x) for x in
                           ["open", "high", "low", "close", "volume", "quote_volume", "n_trades"])
    ot = df["open_time_ms"].to_numpy("int64")
    with np.errstate(invalid="ignore", divide="ignore"):
        ok = ~(np.isnan(o) | np.isnan(h) | np.isnan(l) | np.isnan(c))
        r1 = ok & (o > 0) & (h > 0) & (l > 0) & (c > 0)
        r2 = ~ok | (h >= np.fmax(o, c))
        r3 = ~ok | (l <= np.fmin(o, c))
        r4 = ~ok | (h >= l)
        r5 = (v >= 0) & (q >= 0) & (n >= 0) & (n == np.floor(n))          # NaN -> gagal
        r6 = (ot % HOUR_MS == 0)
        if "close_time_ms" in df:
            r6 &= df["close_time_ms"].to_numpy("int64") == ot + HOUR_MS - 1
        dup = df.duplicated(list(key), keep="first").to_numpy()
        r7 = ~dup
        can = ~(np.isnan(h) | np.isnan(l) | np.isnan(q) | np.isnan(v))
        vw = q / v
        r8 = ~(can & (v > 0) & ~((vw >= l * (1 - tol)) & (vw <= h * (1 + tol))))
    out = pd.DataFrame({"r1": r1, "r2": r2, "r3": r3, "r4": r4, "r5": r5, "r6": r6,
                        "r7": r7, "r8": r8, "is_duplicate": dup}, index=df.index)
    out["is_valid"] = out[["r1", "r2", "r3", "r4", "r5", "r6", "r7"]].all(axis=1)
    return out


def reason_codes(flags: pd.DataFrame) -> pd.Series:
    r = pd.Series("", index=flags.index, dtype=object)
    for code in CODES:
        r = r.where(flags[code.lower()], r + code + ";")
    return r.str.rstrip(";")
