"""Penyetelan hyperparameter lalu pembekuan (proposal 3.2.3).

Hanya memakai blok latih + validasi lipatan pertama pada data nyata BTCUSDT varian V2 (data tervalidasi),
sehingga data uji (2023-2025) tidak pernah dilihat. Hasil dibekukan ke hyperparams.yaml dan dipakai
sama untuk semua varian/kondisi (tidak disetel ulang per varian, agar perbedaan antarvarian
tidak bercampur dengan efek penyetelan).
"""
from __future__ import annotations

import copy
import dataclasses
import itertools
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from .common import ROOT, get_paths, grid_spec
from .experiments import real_rows
from .models import fit_predict
from .variants import build_variant
from .walkforward import make_folds, prepare

LSTM_GRID = {"layers": [1, 2], "units": [32, 64]}
XGB_GRID = {"max_depth": [3, 5], "n_estimators": [300]}


def _val_mae(model, fd, hp, seed):
    """MAE (ruang return) pada blok validasi."""
    p = fit_predict(model, dataclasses.replace(fd, Xte=fd.Xva), hp, seed)
    return float(np.mean(np.abs(p - fd.yva))) if len(p) and np.isfinite(p).all() else np.nan


def run_tune(cfg, hp, asset="BTCUSDT", models=("xgboost", "lstm"), L_grid=(24, 48),
             out_path=None) -> dict:
    s0, N = grid_spec(cfg)
    V = build_variant(real_rows(cfg, asset), "V2", s0, N, cfg["validation"]["r8_tolerance"])
    fold = make_folds(cfg)[0]
    rows, best_hp, primary = [], copy.deepcopy(hp), models[-1]
    best_by_L = {}
    for L in L_grid:
        fd = prepare(V, fold, L, cfg, "V2")
        h = copy.deepcopy(hp)
        h["L"] = L
        naive = float(np.mean(np.abs(fd.yva))) if len(fd.yva) else np.nan
        rows.append({"L": L, "model": "naive", "params": "-", "val_mae_ret": naive})
        for m in models:
            grid = {"lstm": LSTM_GRID, "xgboost": XGB_GRID}.get(m, {})
            keys = list(grid)
            for vals in itertools.product(*[grid[k] for k in keys]) if keys else [()]:
                hh = copy.deepcopy(h)
                if m in hh:
                    hh[m].update(dict(zip(keys, vals)))
                score = _val_mae(m, fd, hh, cfg["seed"])
                rows.append({"L": L, "model": m, "params": dict(zip(keys, vals)), "val_mae_ret": score})
        sub = pd.DataFrame([r for r in rows if r["L"] == L and r["model"] == primary])
        if sub["val_mae_ret"].notna().any():
            best_by_L[L] = sub.loc[sub["val_mae_ret"].idxmin()]
    table = pd.DataFrame(rows)
    if not best_by_L:
        raise RuntimeError("tuning tidak menghasilkan skor valid (data latih terlalu sedikit?)")
    L_best = min(best_by_L, key=lambda k: best_by_L[k]["val_mae_ret"])         # L dipilih dari model utama
    best_hp["L"] = int(L_best)
    for m in models:
        sub = table[(table["L"] == L_best) & (table["model"] == m)].dropna(subset=["val_mae_ret"])
        if len(sub) and isinstance(sub.iloc[0]["params"], dict) and m in best_hp:
            best_hp[m].update(sub.loc[sub["val_mae_ret"].idxmin(), "params"])
    best_hp.pop("max_epochs", None)
    best_hp.update(frozen=True, tuned_on={"asset": asset, "variant": "V2", "fold": 0,
                                          "primary_model": primary, "criterion": "val_mae_ret"})
    out = Path(out_path) if out_path else ROOT / "hyperparams.yaml"
    out.write_text(yaml.safe_dump(best_hp, sort_keys=False, allow_unicode=True), encoding="utf-8")
    R = get_paths(cfg).results
    R.mkdir(parents=True, exist_ok=True)
    table.astype({"params": str}).to_csv(R / "tuning.csv", index=False)
    return {"L": best_hp["L"], "frozen_to": str(out), "n_trials": len(table)}
