"""Lapisan SILVER: tipe numerik, validasi R1-R8, penanda duplikat, karantina. Tanpa imputasi.

Aturan upsert: untuk kunci (symbol, open_time) yang muncul di banyak batch, batch terbaru menang;
duplikat di dalam satu batch yang sama ditandai (baris pertama dipertahankan).
"""
from __future__ import annotations

import pandas as pd

from .common import RAW_COLS, get_paths, grid_spec, read_table, table_hash, write_table
from .ingest import read_bronze
from .rules import CODES, apply_rules, reason_codes

KEY = ["symbol", "open_time_ms"]


def type_bronze(b: pd.DataFrame) -> pd.DataFrame:
    out = b[["symbol", "open_time_ms", "close_time_ms", "batch_id", "ingested_at_utc"]].copy()
    for c in RAW_COLS:
        out[c] = pd.to_numeric(b[c], errors="coerce")          # tak terbaca -> NaN -> ditolak R1/R5
    return out


def latest_batch(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values(KEY + ["ingested_at_utc", "batch_id"], kind="mergesort")
    last = df.groupby(KEY)["batch_id"].transform("last")
    return df[df["batch_id"] == last].reset_index(drop=True)


def timeliness(df: pd.DataFrame, tau_min: float) -> float:
    """Ketepatan waktu: porsi baris hasil ingestion langsung (jeda tutup-candle -> ingestion <= 24 jam)
    yang masuk dalam tau menit. NaN bila tidak ada (data historis/backfill: metrik tidak berlaku)."""
    ing = pd.to_datetime(df["ingested_at_utc"], utc=True, errors="coerce")
    ing_ms = ((ing - pd.Timestamp("1970-01-01", tz="UTC")) / pd.Timedelta(milliseconds=1)).to_numpy()
    lag = ing_ms - df["close_time_ms"].to_numpy()
    live = (lag >= 0) & (lag <= 24 * 3_600_000)
    return float((lag[live] <= tau_min * 60_000).mean()) if live.any() else float("nan")


def build_symbol(cfg, symbol):
    tol = cfg["validation"]["r8_tolerance"]
    raw = read_bronze(cfg, symbol)
    df = latest_batch(type_bronze(raw))
    fl = apply_rules(df, tol, key=KEY)
    df = pd.concat([df, fl], axis=1)
    df["open_time"] = pd.to_datetime(df["open_time_ms"], unit="ms", utc=True)
    df["quarantine_reason"] = reason_codes(fl)
    quarantine = df[~df["is_valid"]].copy()
    return df, quarantine, len(raw)


def build_silver(cfg, symbols=None) -> dict:
    P = get_paths(cfg)
    _, n_exp = grid_spec(cfg)
    summary = []
    for sym in symbols or cfg["data"]["symbols"]:
        df, q, n_in = build_symbol(cfg, sym)
        write_table(df, P.silver / "klines" / f"{sym}.parquet")
        write_table(q, P.silver / "quarantine" / f"{sym}.parquet")
        summary.append({
            "symbol": sym, "rows_bronze": n_in, "rows": len(df), "quarantined": len(q),
            "quarantine_pct": len(q) / max(len(df), 1),
            "slots_present": df.loc[df["is_valid"], "open_time_ms"].nunique(),
            "completeness": df["open_time_ms"].nunique() / n_exp,
            "uniqueness": 1 - df["is_duplicate"].mean(),
            "validity": df["is_valid"].mean(),
            "consistency": df.loc[df["volume"] > 0, "r8"].mean(),
            "timeliness": timeliness(df, cfg["validation"]["timeliness_tau_minutes"]),
            **{f"viol_{c}": int((~df[c.lower()]).sum()) for c in CODES + ["R8"]},
            "content_hash": table_hash(df[KEY + RAW_COLS + ["is_valid", "is_duplicate"]], KEY)})
    s = pd.DataFrame(summary)
    write_table(s, P.silver / "summary.parquet")
    s.to_csv(P.silver / "summary.csv", index=False)
    return {"symbols": len(s), "rows_in": int(s["rows_bronze"].sum()), "rows": int(s["rows"].sum()), "quarantined": int(s["quarantined"].sum())}


def silver_rows(cfg, symbol) -> pd.DataFrame:
    return read_table(get_paths(cfg).silver / "klines" / f"{symbol}.parquet")
