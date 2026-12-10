"""Peringatan (proposal 3.2.1): kelengkapan/validitas < ambang, karantina > batas, atau run gagal."""
from __future__ import annotations

import json

import pandas as pd

from .common import get_paths


def last_runs(cfg) -> pd.DataFrame:
    f = get_paths(cfg).logs / "runs.jsonl"
    if not f.exists():
        return pd.DataFrame()
    recs = [json.loads(x) for x in f.read_text(encoding="utf-8").splitlines() if x.strip()]
    return pd.DataFrame(recs)


def compute_alerts(cfg) -> pd.DataFrame:
    """Kembalikan tabel peringatan (kosong = tidak ada). Ambang adalah asumsi awal di config.yaml."""
    a, P, rows = cfg["alerts"], get_paths(cfg), []
    f = P.silver / "summary.csv"
    if f.exists():
        for r in pd.read_csv(f).itertuples():
            if r.completeness < a["completeness_min"]:
                rows.append((r.symbol, "kelengkapan", f"{r.completeness:.4%} < {a['completeness_min']:.1%}"))
            if r.validity < a["validity_min"]:
                rows.append((r.symbol, "validitas", f"{r.validity:.4%} < {a['validity_min']:.1%}"))
            if r.quarantine_pct > a["quarantine_max"]:
                rows.append((r.symbol, "karantina", f"{r.quarantine_pct:.2%} > {a['quarantine_max']:.0%}"))
    runs = last_runs(cfg)
    if not runs.empty:
        last = runs.sort_values("started_utc").groupby("stage").tail(1)
        for r in last[last["status"] == "failed"].itertuples():
            rows.append(("pipeline", "run gagal", f"tahap {r.stage}: {getattr(r, 'error', '')}"))
    return pd.DataFrame(rows, columns=["objek", "jenis", "detail"])
