"""Varian dataset V1-V4 (perlakuan kumulatif, proposal tabel 3.2.2).

V1: standardisasi tipe + urut waktu saja (duplikat & timestamp hilang dipertahankan; jendela pada indeks baris)
V2: V1 + validasi R1-R7 (duplikat: baris pertama; pelanggar dikarantina -> menjadi slot hilang)
V3: V2 + kisi jam penuh, forward-fill kausal (candle datar, volume 0), penanda imputasi
V4: V3 + penandaan anomali (Isolation Forest / aturan statistik) dan winsorizing return (per lipatan)
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .common import HOUR_MS, RAW_COLS
from .features import compute_features, next_return
from .rules import apply_rules

BIG = 10 ** 12


@dataclass
class VariantFrame:
    name: str
    df: pd.DataFrame          # baris setelah perlakuan (untuk profil kualitas)
    slot: np.ndarray          # indeks slot kisi tiap baris
    slot_next: np.ndarray     # slot baris berikutnya (BIG bila tak ada)
    feat: np.ndarray          # (n, 7)
    y: np.ndarray             # log-return baris berikutnya
    close_base: np.ndarray    # harga penutupan untuk rekonstruksi (ffill)
    imputed: np.ndarray


def _finish(name, df, start_ms, imputed, grid_based, N):
    ot = df["open_time_ms"].to_numpy("int64")
    slot = (ot - start_ms) // HOUR_MS
    f = lambda c: df[c].to_numpy(float)
    feat = compute_features(ot, f("high"), f("low"), f("close"), f("volume"),
                            f("n_trades"), f("taker_buy_base"))
    nxt = np.append(slot[1:], BIG)
    if grid_based:
        nxt = np.where(slot + 1 < N, slot + 1, BIG)
    close_base = pd.Series(f("close")).ffill().to_numpy()
    return VariantFrame(name, df, slot, nxt, feat, next_return(feat[:, 0]), close_base, imputed)


def build_variant(D: pd.DataFrame, variant: str, start_ms: int, N: int, tol: float = 1e-3):
    D = D.sort_values("open_time_ms", kind="mergesort").reset_index(drop=True)
    if "corrupt" in D:
        D = D.drop(columns="corrupt")
    if variant == "V1":
        return _finish("V1", D, start_ms, np.zeros(len(D), bool), False, N)
    fl = apply_rules(D, tol)
    D2 = D[fl["is_valid"].to_numpy()].reset_index(drop=True)
    if variant == "V2":
        return _finish("V2", D2, start_ms, np.zeros(len(D2), bool), False, N)
    slot = ((D2["open_time_ms"].to_numpy("int64") - start_ms) // HOUR_MS)
    inb = (slot >= 0) & (slot < N)
    G = D2[inb].set_index(pd.Index(slot[inb], name="slot"))[RAW_COLS].reindex(np.arange(N))
    imputed = G["close"].isna().to_numpy()
    close = G["close"].ffill()
    for c in ["open", "high", "low"]:
        G[c] = G[c].fillna(close)                          # candle datar = close sebelumnya
    G["close"] = close
    G[["volume", "quote_volume", "n_trades", "taker_buy_base", "taker_buy_quote"]] = \
        G[["volume", "quote_volume", "n_trades", "taker_buy_base", "taker_buy_quote"]].fillna(0)
    G = G.reset_index(drop=True)
    G.insert(0, "open_time_ms", start_ms + np.arange(N, dtype="int64") * HOUR_MS)
    G.insert(1, "close_time_ms", G["open_time_ms"] + HOUR_MS - 1)
    return _finish(variant, G, start_ms, imputed, True, N)   # V4 = V3 + langkah per-lipatan (walkforward)
