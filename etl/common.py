"""Konfigurasi, I/O tabel, hash, dan log run."""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
HOUR_MS = 3_600_000
RAW_COLS = ["open", "high", "low", "close", "volume", "quote_volume",
            "n_trades", "taker_buy_base", "taker_buy_quote"]
ROW_COLS = ["open_time_ms", "close_time_ms"] + RAW_COLS
SCHEMA_VERSION = "1.0"


def load_config(path=None, profile=None) -> dict:
    p = Path(path) if path else ROOT / "config.yaml"
    cfg = yaml.safe_load(p.read_text(encoding="utf-8"))
    if profile:
        cfg["profile"] = profile
    cfg["exp"] = dict(cfg["profiles"][cfg["profile"]])
    return cfg


def load_hparams(cfg) -> dict:
    hp = yaml.safe_load((ROOT / "hyperparams.yaml").read_text(encoding="utf-8"))
    hp["max_epochs"] = cfg["exp"].get("max_epochs", 50)
    return hp


def ts_ms(s: str) -> int:
    return int(pd.Timestamp(s, tz="UTC").timestamp() * 1000)


def grid_spec(cfg) -> tuple[int, int]:
    """(start_ms, jumlah slot jam)."""
    s, e = ts_ms(cfg["data"]["start"]), ts_ms(cfg["data"]["end"])
    return s, (e - s) // HOUR_MS


@dataclass
class Paths:
    data: Path
    bronze: Path
    silver: Path
    gold: Path
    results: Path
    logs: Path


def get_paths(cfg) -> Paths:
    def res(x):
        x = Path(x)
        return x if x.is_absolute() else ROOT / x
    d = res(cfg["paths"]["data_dir"])
    return Paths(d, d / "bronze", d / "silver", d / "gold",
                 res(cfg["paths"]["results_dir"]), res(cfg["paths"]["logs_dir"]))


def write_table(df: pd.DataFrame, path) -> None:
    """Tulis Parquet secara atomik. ETL_ALLOW_PICKLE=1 hanya untuk uji tanpa pyarrow."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    try:
        import pyarrow  # noqa: F401
        df.to_parquet(tmp, index=False)
    except ImportError:
        if os.environ.get("ETL_ALLOW_PICKLE") != "1":
            raise
        df.to_pickle(tmp)
    os.replace(tmp, path)


def read_table(path, columns=None) -> pd.DataFrame:
    try:
        import pyarrow  # noqa: F401
        return pd.read_parquet(path, columns=columns)
    except ImportError:
        if os.environ.get("ETL_ALLOW_PICKLE") != "1":
            raise
        df = pd.read_pickle(path)
        return df[columns] if columns else df


def table_hash(df: pd.DataFrame, sort_cols=None) -> str:
    d = df.sort_values(sort_cols, kind="mergesort") if sort_cols else df
    d = d.reset_index(drop=True)
    h = pd.util.hash_pandas_object(d, index=False).to_numpy().tobytes()
    return hashlib.sha256(h + ",".join(map(str, d.columns)).encode()).hexdigest()


def dir_size(path) -> int:
    return sum(f.stat().st_size for f in Path(path).rglob("*") if f.is_file())


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
                                       stderr=subprocess.DEVNULL, text=True).strip()
    except Exception:
        return "unknown"


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def lib_versions() -> dict:
    from importlib import metadata
    out = {}
    for p in ["pandas", "numpy", "scikit-learn", "scipy", "pyarrow", "duckdb", "xgboost", "torch", "statsmodels"]:
        try:
            out[p] = metadata.version(p)
        except Exception:
            out[p] = None
    return out


def data_hash(cfg):
    """Hash gabungan isi silver (dari summary.csv); None bila silver belum ada."""
    f = get_paths(cfg).silver / "summary.csv"
    if not f.exists():
        return None
    h = pd.read_csv(f)["content_hash"].astype(str).tolist()
    return hashlib.sha256("".join(h).encode()).hexdigest()


def append_run_log(cfg, rec: dict) -> None:
    p = get_paths(cfg).logs
    p.mkdir(parents=True, exist_ok=True)
    with open(p / "runs.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, default=str) + "\n")
