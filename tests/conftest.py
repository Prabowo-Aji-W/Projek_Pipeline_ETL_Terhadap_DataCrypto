import copy
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from etl.common import HOUR_MS, load_config, ts_ms          # noqa: E402
from etl.ingest import API_FIELDS, frame_to_bronze, write_bronze  # noqa: E402


@pytest.fixture(autouse=True)
def _pickle_mode(monkeypatch):
    """Uji berjalan tanpa pyarrow: tabel disimpan sebagai pickle pada path .parquet."""
    monkeypatch.setenv("ETL_ALLOW_PICKLE", "1")


def synth_klines(start_ms, n, seed=0, drop=12):
    rng = np.random.default_rng(seed)
    vol_s = np.exp(np.cumsum(rng.normal(0, 0.02, n)) * 0.3)
    r = rng.normal(0, 0.004, n) * vol_s
    close = 100 * np.exp(np.cumsum(r))
    open_ = np.concatenate([[100.0], close[:-1]])
    hi = np.maximum(open_, close) * (1 + np.abs(rng.normal(0, 0.002, n)))
    lo = np.minimum(open_, close) * (1 - np.abs(rng.normal(0, 0.002, n)))
    vol = rng.lognormal(5, 0.5, n)
    q = vol * (lo + (hi - lo) * rng.uniform(0.2, 0.8, n))
    ot = start_ms + np.arange(n, dtype="int64") * HOUR_MS
    df = pd.DataFrame({"open_time_ms": ot, "open": open_, "high": hi, "low": lo, "close": close,
                       "volume": vol, "close_time_ms": ot + HOUR_MS - 1, "quote_volume": q,
                       "n_trades": rng.integers(100, 5000, n), "taker_buy_base": vol * rng.uniform(0.3, 0.7, n),
                       "taker_buy_quote": q * 0.5, "ignore": 0})
    return df.drop(index=rng.choice(np.arange(50, n - 50), drop, replace=False)).reset_index(drop=True)[API_FIELDS]


@pytest.fixture
def cfg(tmp_path):
    c = load_config()
    c = copy.deepcopy(c)
    c["paths"] = {"data_dir": str(tmp_path / "data"), "results_dir": str(tmp_path / "res"),
                  "logs_dir": str(tmp_path / "logs")}
    c["data"].update(symbols=["BTCUSDT"], start="2021-01-01", end="2021-07-01")
    c["walkforward"].update(first_test_start="2021-05-01", n_folds=2, fold_months=1, val_months=1)
    c["stats"]["bootstrap_resamples"] = 100
    c["exp"].update(assets=["BTCUSDT"], models=["naive", "ridge"], model_seeds=1, folds=None,
                    scenarios=["G1", "G2", "G3", "G4"], levels=[0.05], inj_seeds=1, ablation=True)
    return c


@pytest.fixture
def bronze(cfg):
    s0 = ts_ms(cfg["data"]["start"])
    n = (ts_ms(cfg["data"]["end"]) - s0) // HOUR_MS
    df = synth_klines(s0, n)
    write_bronze(cfg, frame_to_bronze(df, "BTCUSDT", "b1", "2026-01-01T00:00:00Z", "test"))
    return df
