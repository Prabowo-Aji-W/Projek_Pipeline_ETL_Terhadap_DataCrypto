"""Lapisan GOLD (mart): tabel lebar siap pakai per (aset, varian) + data acuan.

Grain: satu baris per slot jam (V3) atau per baris data (V1, V2). Skema lebar dipilih karena konsumen
(model sekuens) membaca jendela fitur berurutan per aset tanpa join, dan hanya ada satu jenis fakta
sehingga star schema tidak menambah nilai (lihat docs/pemodelan_gold.md). V4 = V3 + penandaan anomali
dan winsorizing yang dipelajari PER LIPATAN dari data latih (mencegah kebocoran), jadi tidak
dimaterialisasi satu kali; tabel V3 adalah dasarnya.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .common import get_paths, grid_spec, write_table
from .experiments import Reference, real_rows
from .features import FEATURES
from .variants import build_variant


def build_gold(cfg, symbols=None) -> dict:
    s0, N = grid_spec(cfg)
    P, n = get_paths(cfg), 0
    for sym in symbols or cfg["exp"]["assets"]:
        D = real_rows(cfg, sym)
        for v in ("V1", "V2", "V3"):
            vf = build_variant(D, v, s0, N, cfg["validation"]["r8_tolerance"])
            t = pd.DataFrame(vf.feat, columns=FEATURES)
            t.insert(0, "open_time_ms", vf.df["open_time_ms"].to_numpy())
            t.insert(1, "slot", vf.slot)
            t["close_base"], t["y_next_logret"], t["imputed"] = vf.close_base, vf.y, vf.imputed
            t.insert(0, "symbol", sym)
            write_table(t, P.gold / "real" / f"{sym}__{v}.parquet")
            n += len(t)
        ref = Reference(cfg, sym)
        write_table(pd.DataFrame({"slot": np.arange(N), "close": ref.close, "valid": ref.valid}),
                    P.gold / "reference" / f"{sym}.parquet")
    return {"gold_rows": n}
