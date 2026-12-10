"""Pengujian pipeline (proposal 3.3.5): idempotensi, replay inkremental, performa dan penyimpanan."""
from __future__ import annotations

import copy
import shutil
import statistics
import time

import pandas as pd

from .common import dir_size, get_paths, grid_spec, read_table, ts_ms
from .experiments import real_rows
from .ingest import read_bronze, write_bronze
from .silver import build_silver
from .variants import build_variant


def _hashes(cfg, symbols):
    s = read_table(get_paths(cfg).silver / "summary.parquet").set_index("symbol")
    return {sym: (int(s.loc[sym, "rows"]), s.loc[sym, "content_hash"]) for sym in symbols}


def check_idempotent(cfg, symbols=None) -> list[dict]:
    """P1: dua run berturut-turut pada bronze yang sama harus menghasilkan jumlah baris dan hash identik."""
    symbols = symbols or cfg["data"]["symbols"]
    build_silver(cfg, symbols)
    a = _hashes(cfg, symbols)
    build_silver(cfg, symbols)
    b = _hashes(cfg, symbols)
    return [{"test": "P1_idempotensi", "item": s, "value": "LULUS" if a[s] == b[s] else "GAGAL",
             "detail": f"baris={a[s][0]} hash={a[s][1][:12]}"} for s in symbols]


def replay_incremental(cfg, symbol, split="2025-07-01", workdir=None) -> dict:
    """P2: muat data sampai `split` sebagai satu batch, lalu sisanya per batch bulanan (tumpang tindih
    24 jam seperti watermark); hasil silver harus identik dengan muat penuh satu batch."""
    src = read_bronze(cfg, symbol)
    src = src.sort_values("open_time_ms").drop_duplicates("open_time_ms", keep="last").reset_index(drop=True)
    work = get_paths(cfg).results / "_replay_tmp" if workdir is None else workdir
    shutil.rmtree(work, ignore_errors=True)
    split_ms = ts_ms(split)
    hashes = {}
    for mode in ("full", "incremental"):
        c = copy.deepcopy(cfg)
        c["paths"]["data_dir"] = str(work / mode)
        if mode == "full":
            f = src.copy()
            f["batch_id"], f["ingested_at_utc"] = "full", "2026-01-01T00:00:00Z"
            write_bronze(c, f)
        else:
            a = src[src["open_time_ms"] < split_ms].copy()
            a["batch_id"], a["ingested_at_utc"] = "inc-000", "2026-01-01T00:00:00Z"
            write_bronze(c, a)
            rest = src[src["open_time_ms"] >= split_ms]
            month = pd.to_datetime(rest["open_time_ms"], unit="ms", utc=True).dt.strftime("%Y-%m")
            for i, (_, part) in enumerate(rest.groupby(month), start=1):
                lo = part["open_time_ms"].min() - 24 * 3_600_000
                b = src[(src["open_time_ms"] >= lo) & (src["open_time_ms"] <= part["open_time_ms"].max())].copy()
                b["batch_id"], b["ingested_at_utc"] = f"inc-{i:03d}", f"2026-01-{i + 1:02d}T00:00:00Z"
                write_bronze(c, b)
        build_silver(c, [symbol])
        hashes[mode] = _hashes(c, [symbol])[symbol]
    shutil.rmtree(work, ignore_errors=True)
    return {"test": "P2_replay_inkremental", "item": symbol,
            "value": "LULUS" if hashes["full"] == hashes["incremental"] else "GAGAL",
            "detail": f"full={hashes['full'][0]} baris/{hashes['full'][1][:12]}; "
                      f"inkremental={hashes['incremental'][0]} baris/{hashes['incremental'][1][:12]}"}


def performance(cfg, symbol, n_runs=5) -> list[dict]:
    """P3: median waktu silver dan pembentukan V1-V4, ukuran per lapisan, karantina per kode alasan."""
    s0, N = grid_spec(cfg)
    t_sil, t_var = [], []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        build_silver(cfg)
        t_sil.append(time.perf_counter() - t0)
    D = real_rows(cfg, symbol)
    for _ in range(n_runs):
        t0 = time.perf_counter()
        for v in ("V1", "V2", "V3", "V4"):
            build_variant(D, v, s0, N, cfg["validation"]["r8_tolerance"])
        t_var.append(time.perf_counter() - t0)
    P = get_paths(cfg)
    rows = [{"test": "P3_performa", "item": "waktu_silver_semua_aset_detik_median", "value": round(statistics.median(t_sil), 3), "detail": f"{n_runs} run"},
            {"test": "P3_performa", "item": f"waktu_varian_V1-V4_{symbol}_detik_median", "value": round(statistics.median(t_var), 3), "detail": f"{n_runs} run"}]
    for name, p in [("bronze", P.bronze), ("silver", P.silver), ("gold", P.gold)]:
        if p.exists():
            rows.append({"test": "P3_performa", "item": f"ukuran_{name}_MB", "value": round(dir_size(p) / 1e6, 2), "detail": ""})
    s = read_table(P.silver / "summary.parquet")
    for c in [c for c in s.columns if c.startswith("viol_")]:
        rows.append({"test": "P3_performa", "item": f"pelanggaran_{c[5:]}_total", "value": int(s[c].sum()), "detail": ""})
    return rows


def run_bench(cfg, symbol="BTCUSDT", n_runs=5, replay=True) -> dict:
    rows = check_idempotent(cfg)
    if replay:
        rows.append(replay_incremental(cfg, symbol))
    rows += performance(cfg, symbol, n_runs)
    R = get_paths(cfg).results
    R.mkdir(parents=True, exist_ok=True)
    out = pd.DataFrame(rows)
    out.to_csv(R / "pipeline_bench.csv", index=False)
    return {"tests": len(out), "gagal": int((out["value"].astype(str) == "GAGAL").sum())}
