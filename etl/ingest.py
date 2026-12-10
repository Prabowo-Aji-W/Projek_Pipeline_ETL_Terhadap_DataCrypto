"""Lapisan BRONZE: ingestion inkremental Binance (watermark, retry+jitter, batch_id, hash payload).

Bronze append-only, dipartisi per simbol dan bulan:
    data/bronze/klines/symbol=BTCUSDT/month=2021-01/<batch_id>.parquet
Nilai kline disimpan sebagai string persis seperti payload API (data mentah tidak pernah diubah).
"""
from __future__ import annotations

import hashlib
import json
import random
import time
import uuid
from pathlib import Path

import pandas as pd

from .common import (HOUR_MS, RAW_COLS, SCHEMA_VERSION, get_paths, git_commit, grid_spec,
                     read_table, ts_ms, utc_now_iso, write_table)

API_FIELDS = ["open_time_ms", "open", "high", "low", "close", "volume", "close_time_ms",
              "quote_volume", "n_trades", "taker_buy_base", "taker_buy_quote", "ignore"]
STR_COLS = RAW_COLS


def fetch_klines(sess, cfg, symbol, start_ms, end_ms):
    """Satu request dengan retry eksponensial + jitter, hormati Retry-After dan bobot permintaan."""
    p = cfg["binance"]
    params = {"symbol": symbol, "interval": "1h", "startTime": start_ms,
              "endTime": end_ms, "limit": p["limit"]}
    import requests
    for attempt in range(p["max_retries"]):
        base = p["base_urls"][attempt % len(p["base_urls"])]
        try:
            r = sess.get(f"{base}/api/v3/klines", params=params, timeout=30)
            if r.status_code in (418, 429):
                time.sleep(float(r.headers.get("Retry-After", 2 ** (attempt + 2))))
                continue
            r.raise_for_status()
            if int(r.headers.get("x-mbx-used-weight-1m", 0) or 0) > p["weight_soft_limit"]:
                time.sleep(10)
            return r.json(), r.status_code, params
        except requests.RequestException:
            time.sleep(min(60, 2 ** attempt + random.random()))
    raise RuntimeError(f"Gagal mengambil {symbol} mulai {start_ms}")


def frame_to_bronze(df: pd.DataFrame, symbol: str, batch_id: str, ingested_at: str,
                    source: str, http_status=None, params="") -> pd.DataFrame:
    """df memuat kolom API_FIELDS (nilai boleh numerik); keluaran memakai skema bronze."""
    out = pd.DataFrame({"symbol": symbol,
                        "open_time_ms": df["open_time_ms"].astype("int64").to_numpy(),
                        "close_time_ms": df["close_time_ms"].astype("int64").to_numpy()})
    for c in STR_COLS:
        out[c] = df[c].astype(str).to_numpy()
    payload = json.dumps(out[STR_COLS + ["open_time_ms"]].values.tolist())
    out["batch_id"] = batch_id
    out["ingested_at_utc"] = ingested_at
    out["http_status"] = http_status
    out["request_params"] = params
    out["payload_hash"] = hashlib.sha256(payload.encode()).hexdigest()
    out["git_commit"] = git_commit()
    out["schema_version"] = SCHEMA_VERSION
    out["source"] = source
    return out


def write_bronze(cfg, frame: pd.DataFrame) -> list[Path]:
    """Append-only: file baru per (simbol, bulan, batch); tidak pernah menimpa."""
    root = get_paths(cfg).bronze / "klines"
    month = pd.to_datetime(frame["open_time_ms"], unit="ms", utc=True).dt.strftime("%Y-%m")
    paths = []
    for (sym, m), part in frame.groupby([frame["symbol"], month]):
        p = root / f"symbol={sym}" / f"month={m}" / f"{part['batch_id'].iloc[0]}.parquet"
        if p.exists():
            raise FileExistsError(p)
        write_table(part, p)
        paths.append(p)
    return paths


def bronze_files(cfg, symbol):
    return sorted((get_paths(cfg).bronze / "klines" / f"symbol={symbol}").rglob("*.parquet"))


def read_bronze(cfg, symbol) -> pd.DataFrame:
    fs = bronze_files(cfg, symbol)
    return pd.concat([read_table(f) for f in fs], ignore_index=True) if fs else pd.DataFrame()


def watermark(cfg, symbol):
    """open_time kline tertutup terakhir di bronze (None bila kosong)."""
    fs = bronze_files(cfg, symbol)
    if not fs:
        return None
    return max(int(read_table(f, columns=["open_time_ms"])["open_time_ms"].max()) for f in fs)


def ingest_symbol(cfg, symbol, sess=None, now_ms=None) -> dict:
    import requests
    sess = sess or requests.Session()
    s0, _ = grid_spec(cfg)
    end_ms = ts_ms(cfg["data"]["end"])
    now_ms = now_ms or int(time.time() * 1000)
    wm = watermark(cfg, symbol)
    cursor = s0 if wm is None else max(s0, wm - cfg["binance"]["overlap_slots"] * HOUR_MS)
    rows, statuses, params = [], [], None
    while cursor < min(end_ms, now_ms):
        batch, st, params = fetch_klines(sess, cfg, symbol, cursor, min(end_ms, now_ms) - 1)
        if not batch:
            break
        rows += [b for b in batch if b[6] < now_ms]          # hanya kline tertutup
        statuses += [st] * len(batch)
        cursor = batch[-1][0] + 1
        time.sleep(cfg["binance"]["sleep_between_requests"])
    if not rows:
        return {"symbol": symbol, "rows": 0}
    df = pd.DataFrame(rows, columns=API_FIELDS)
    bid = f"{utc_now_iso()}-{uuid.uuid4().hex[:8]}"
    frame = frame_to_bronze(df, symbol, bid, utc_now_iso(), "binance_api",
                            http_status=200, params=json.dumps(params))
    write_bronze(cfg, frame)
    return {"symbol": symbol, "rows": len(frame), "batch_id": bid}


def import_legacy(cfg, legacy_dir) -> list[dict]:
    """Konversi raw/binance/*.parquet hasil unduhan lama menjadi bronze (tanpa unduh ulang)."""
    out = []
    for f in sorted(Path(legacy_dir).glob("*USDT.parquet")):
        df = read_table(f)
        sym = df["symbol"].iloc[0]
        if bronze_files(cfg, sym):
            out.append({"symbol": sym, "rows": 0, "note": "sudah ada di bronze, dilewati"})
            continue
        df = df.copy()
        df["open_time_ms"] = df["open_time"].dt.as_unit("ms").astype("int64")
        df["close_time_ms"] = df["close_time"].dt.as_unit("ms").astype("int64")
        frame = frame_to_bronze(df, sym, f"legacy-{sym}", utc_now_iso(), "legacy_import")
        write_bronze(cfg, frame)
        out.append({"symbol": sym, "rows": len(frame)})
    return out
