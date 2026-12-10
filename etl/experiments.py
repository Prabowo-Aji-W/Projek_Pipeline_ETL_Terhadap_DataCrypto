"""Eksperimen A (audit data nyata) dan B (injeksi terkendali), deteksi anomali, pengumpulan hasil."""
from __future__ import annotations

from collections import defaultdict

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score

from . import stats as S
from .common import HOUR_MS, ROW_COLS, get_paths, grid_spec, ts_ms
from .features import compute_features
from .injection import inject
from .models import fit_predict, metrics
from .rules import apply_rules
from .silver import silver_rows
from .variants import build_variant
from .walkforward import make_folds, prepare

VARS = ["V1", "V2", "V3", "V4"]


class Reference:
    """Data acuan R: kisi jam penuh; slot valid = ada dan lolos R1-R7 (baris pertama bila duplikat)."""

    def __init__(self, cfg, symbol):
        s0, N = grid_spec(cfg)
        v = silver_rows(cfg, symbol)
        v = v[v["is_valid"]].sort_values("open_time_ms", kind="mergesort")
        slot = ((v["open_time_ms"].to_numpy() - s0) // HOUR_MS).astype(int)
        self.symbol, self.N, self.s0 = symbol, N, s0
        self.rows0 = v[ROW_COLS].reset_index(drop=True)
        self.close = np.full(N, np.nan)
        self.close[slot] = v["close"].to_numpy()
        self.valid = np.zeros(N, bool)
        self.valid[slot] = True
        lr = np.full(N, np.nan)
        with np.errstate(all="ignore"):
            ok = self.valid[1:] & self.valid[:-1]
            lr[1:][ok] = np.log(self.close[1:][ok] / self.close[:-1][ok])
        sig = pd.Series(lr).rolling(cfg["injection"]["sigma_window"], min_periods=24).std().shift(1)
        self.sigma_rows = sig.to_numpy()[slot]

    def eval_mask(self, L: int) -> np.ndarray:
        """Slot t layak dievaluasi: t dan t+1 valid, dan seluruh jendela [t-L+1, t] bersih."""
        v, N = self.valid, self.N
        cs = np.concatenate([[0], np.cumsum(v)])
        t = np.arange(N)
        clean = (cs[t + 1] - cs[np.maximum(t - L + 1, 0)] == L) & (t >= L - 1)
        ok = np.zeros(N, bool)
        ok[:-1] = v[:-1] & v[1:]
        return ok & clean


def real_rows(cfg, symbol) -> pd.DataFrame:
    return silver_rows(cfg, symbol)[ROW_COLS].reset_index(drop=True)


def quality_profile(cfg, V, meta, N):
    tol, rows = cfg["validation"]["r8_tolerance"], []
    for v, vf in V.items():
        df = vf.df
        fl = apply_rules(df, tol)
        vol = (df["volume"] > 0).to_numpy()
        rows.append({**meta, "variant": v, "n_rows": len(df),
                     "completeness_real": df.loc[~vf.imputed, "open_time_ms"].nunique() / N,
                     "completeness_after_fill": df["open_time_ms"].nunique() / N,
                     "uniqueness": 1 - fl["is_duplicate"].mean(), "validity": fl["is_valid"].mean(),
                     "consistency": fl.loc[vol, "r8"].mean() if vol.any() else np.nan})
    return pd.DataFrame(rows)


def run_condition(cfg, hp, ref, D, models, n_seeds, meta, fold_ids=None):
    """Latih/evaluasi semua model pada V1-V4 untuk satu kondisi data. Mengembalikan (metrik, uji, V)."""
    s0, N = grid_spec(cfg)
    L, tol = hp["L"], cfg["validation"]["r8_tolerance"]
    V = {v: build_variant(D, v, s0, N, tol) for v in VARS}
    folds = [f for f in make_folds(cfg) if fold_ids is None or f.k in fold_ids]
    em_full = ref.eval_mask(L)
    rows, E = [], defaultdict(lambda: {"er": [], "ep": []})
    for fold in folds:
        ts = np.arange(fold.start, min(fold.end, N - 1))
        if len(ts) == 0:
            continue
        c_t, c_t1 = ref.close[ts], ref.close[ts + 1]
        with np.errstate(all="ignore"):
            r_true = np.log(c_t1 / c_t)
        FD = {v: prepare(V[v], fold, L, cfg, v, seed=cfg["seed"]) for v in VARS}
        base = {}
        for v in VARS:
            b = np.full(len(ts), np.nan)
            b[FD[v].te_slot - fold.start] = FD[v].te_base
            base[v] = b
        preds = {}
        for m in models:
            seeds = [cfg["seed"] + i for i in range(1 if m == "naive" else n_seeds)]
            for v in VARS:
                pl = []
                for sd in seeds:
                    a = np.full(len(ts), np.nan)
                    a[FD[v].te_slot - fold.start] = fit_predict(m, FD[v], hp, sd)
                    pl.append(a)
                preds[(m, v)] = pl
        common = em_full[ts].copy()
        for v in VARS:
            common &= np.isfinite(base[v])
        for pl in preds.values():
            for a in pl:
                common &= np.isfinite(a)
        if not common.any():
            continue
        cov = common.sum() / max(em_full[ts].sum(), 1)
        for (m, v), pl in preds.items():
            row0 = {**meta, "fold": fold.k, "variant": v, "model": m, "n": int(common.sum()), "coverage": cov}
            for i, a in enumerate(pl):
                rows.append({**row0, "seed": str(i), **metrics(
                    c_t1[common], base[v][common] * np.exp(a[common]), r_true[common], a[common])})
            r_ens = np.mean(pl, axis=0)[common]
            p_ens = base[v][common] * np.exp(r_ens)
            rows.append({**row0, "seed": "mean", **metrics(c_t1[common], p_ens, r_true[common], r_ens)})
            E[(m, v)]["er"].append(r_ens - r_true[common])
            E[(m, v)]["ep"].append(p_ens - c_t1[common])
    df = pd.DataFrame(rows)
    if df.empty:
        return df, pd.DataFrame(), V
    ens = df[df["seed"] == "mean"]
    nv = ens[ens["model"] == "naive"].set_index(["fold", "variant"])["mae_price"]
    df["ratio_mae_price_vs_naive"] = np.where(
        df["seed"] == "mean",
        df["mae_price"].to_numpy() / nv.reindex(pd.MultiIndex.from_frame(df[["fold", "variant"]])).to_numpy(),
        np.nan)
    return df, compare_variants(cfg, E, df, meta, models), V


def compare_variants(cfg, E, df, meta, models) -> pd.DataFrame:
    sc, rows = cfg["stats"], []
    for m in models:
        if (m, "V1") not in E:
            continue
        start = len(rows)
        for v in VARS[1:]:
            for loss, key in [("return", "er"), ("price", "ep")]:
                ea, eb = np.concatenate(E[(m, v)][key]), np.concatenate(E[(m, "V1")][key])
                rows.append({**meta, "test": "dm", "model": m, "variant": v, "vs": "V1", "loss": loss,
                             **S.dm_test(ea ** 2, eb ** 2, sc["nw_lags"]),
                             **S.block_bootstrap_delta(ea, eb, sc["block_hours"],
                                                       sc["bootstrap_resamples"], cfg["seed"], sc["alpha"]),
                             "adf_p": S.adf_pvalue(ea ** 2 - eb ** 2) if sc.get("adf") else np.nan})
        adj = S.holm([r["dm_p"] for r in rows[start:]])
        for r, a in zip(rows[start:], adj):
            r["dm_p_holm"] = a
        e = df[(df["seed"] == "mean") & (df["model"] == m)]
        for metric in ["mae_ret", "mae_price"]:
            piv = e.pivot_table(index="fold", columns="variant", values=metric)
            for v in VARS[1:]:
                if v in piv and "V1" in piv:
                    rows.append({**meta, "test": "wilcoxon", "model": m, "variant": v, "vs": "V1",
                                 "loss": metric, **S.wilcoxon_folds((piv[v] - piv["V1"]).to_numpy())})
    return pd.DataFrame(rows)


def _prf(label, pred):
    tp, fp, fn = int((label & pred).sum()), int((~label & pred).sum()), int((label & ~pred).sum())
    p = tp / (tp + fp) if tp + fp else np.nan
    r = tp / (tp + fn) if tp + fn else np.nan
    f1 = 2 * p * r / (p + r) if np.isfinite(p) and np.isfinite(r) and p + r > 0 else np.nan
    return {"tp": tp, "fp": fp, "fn": fn, "precision": p, "recall": r, "f1": f1}


def detect_eval(cfg, ref, D, deleted_ms, meta) -> pd.DataFrame:
    """Deteksi: aturan, Isolation Forest, gabungan. Baris (G1,G2,G4) atau slot (G3). IF dilatih pada
    periode sebelum detect_train_end dengan contamination tetap (tidak disamakan dengan tingkat injeksi)."""
    a = cfg["anomaly"]
    s0, N = grid_spec(cfg)
    train_end = ts_ms(a["detect_train_end"])
    out = []
    if meta["scenario"] == "G3":
        slots = np.flatnonzero(ref.valid)
        ms = s0 + slots * HOUR_MS
        label = np.isin(ms, deleted_ms)
        present = np.zeros(N, bool)
        present[((D["open_time_ms"].to_numpy() - s0) // HOUR_MS).astype(int)] = True
        rule = ~present[slots]
        cfgs = {"rules": (rule, None), "iforest": (np.zeros(len(slots), bool), None), "combined": (rule, None)}
        is_tr = ms < train_end
    else:
        D = D.sort_values("open_time_ms", kind="mergesort").reset_index(drop=True)
        fl = apply_rules(D, cfg["validation"]["r8_tolerance"])
        rule = ~fl["is_valid"].to_numpy()
        if a["rules_include_r8"]:
            rule = rule | ~fl["r8"].to_numpy()
        g = lambda c: D[c].to_numpy(float)
        X = compute_features(D["open_time_ms"].to_numpy(), g("high"), g("low"), g("close"),
                             g("volume"), g("n_trades"), g("taker_buy_base"))[:, :5]
        is_tr = D["open_time_ms"].to_numpy() < train_end
        with np.errstate(all="ignore"):
            med = np.nanmedian(np.where(is_tr[:, None], X, np.nan), axis=0)
        X = np.where(np.isfinite(X), X, np.where(np.isfinite(med), med, 0.0))
        if is_tr.sum() >= 50:
            iso = IsolationForest(n_estimators=a["if_n_estimators"], contamination=a["if_contamination"],
                                  random_state=cfg["seed"], n_jobs=1).fit(X[is_tr])
            p_if, score = iso.predict(X) == -1, -iso.score_samples(X)
        else:
            p_if, score = np.zeros(len(X), bool), np.zeros(len(X))
        label = D["corrupt"].to_numpy(bool)
        cfgs = {"rules": (rule, None), "iforest": (p_if, score), "combined": (rule | p_if, None)}
    for name, (pred, score) in cfgs.items():
        for period, pm in [("train", is_tr), ("test", ~is_tr)]:
            lb, pr = label[pm], pred[pm]
            ap = np.nan
            if score is not None and lb.any() and not lb.all():
                ap = float(average_precision_score(lb, score[pm]))
            out.append({**meta, "config": name, "period": period, "n_pos": int(lb.sum()),
                        **_prf(lb, pr), "pr_auc": ap})
    return pd.DataFrame(out)


def _key(meta, extra=""):
    r = meta.get("range", "base")
    base = "{exp}__{asset}__{scenario}__{level}__s{seed_inj}__{location}".format(**meta)
    return base + ("" if r == "base" else f"__{r}") + extra


def if_candidates(cfg, D, symbol, topn=50) -> pd.DataFrame:
    """Eksperimen A (tanpa label): Isolation Forest hanya menghasilkan KANDIDAT tinjauan manual."""
    a = cfg["anomaly"]
    D = D.sort_values("open_time_ms", kind="mergesort").reset_index(drop=True)
    g = lambda c: D[c].to_numpy(float)
    F = compute_features(D["open_time_ms"].to_numpy(), g("high"), g("low"), g("close"),
                         g("volume"), g("n_trades"), g("taker_buy_base"))
    X = F[:, :5]
    tr = D["open_time_ms"].to_numpy() < ts_ms(a["detect_train_end"])
    with np.errstate(all="ignore"):
        med = np.nanmedian(np.where(tr[:, None], X, np.nan), axis=0)
    X = np.where(np.isfinite(X), X, np.where(np.isfinite(med), med, 0.0))
    if tr.sum() < 50:
        return pd.DataFrame()
    iso = IsolationForest(n_estimators=a["if_n_estimators"], contamination=a["if_contamination"],
                          random_state=cfg["seed"], n_jobs=1).fit(X[tr])
    D = D.assign(if_score=-iso.score_samples(X), logret=F[:, 0])
    D.insert(0, "asset", symbol)
    D["open_time"] = pd.to_datetime(D["open_time_ms"], unit="ms", utc=True)
    return D.sort_values("if_score", ascending=False).head(topn)[
        ["asset", "open_time", "if_score", "logret", "open", "high", "low", "close", "volume", "n_trades"]]


def parts_dir(cfg):
    """Folder hasil sebagian per sidik jari (profil + isi profil + hyperparameter), agar hasil lama
    dari profil/model lain tidak dianggap selesai dan tidak tercampur saat collect."""
    import hashlib
    import json
    from .common import ROOT
    hp = (ROOT / "hyperparams.yaml").read_text(encoding="utf-8")
    fp = hashlib.sha256((json.dumps(cfg["exp"], sort_keys=True, default=str) + hp).encode()).hexdigest()[:8]
    return get_paths(cfg).results / "parts" / f"{cfg['profile']}_{fp}"


def _save(cfg, key, **tables):
    d = parts_dir(cfg)
    d.mkdir(parents=True, exist_ok=True)
    for name, t in tables.items():
        t.to_csv(d / f"{key}__{name}.csv", index=False)
    (d / f"{key}.done").write_text("ok")


def _done(cfg, key):
    return (parts_dir(cfg) / f"{key}.done").exists()


def run_exp_a(cfg, hp) -> dict:
    e, n = cfg["exp"], 0
    for sym in e["assets"]:
        meta = {"exp": "A", "asset": sym, "scenario": "real", "level": 0.0, "seed_inj": 0, "location": "all",
                "range": "base"}
        key = _key(meta)
        if _done(cfg, key):
            continue
        ref = Reference(cfg, sym)
        met, st, V = run_condition(cfg, hp, ref, real_rows(cfg, sym), e["models"], e["model_seeds"],
                                   meta, e.get("folds"))
        _save(cfg, key, metrics=met, stats=st, quality=quality_profile(cfg, V, meta, ref.N),
              candidates=if_candidates(cfg, real_rows(cfg, sym), sym))
        n += 1
        print(f"[A] {sym} selesai")
    return {"conditions": n}


def run_exp_b(cfg, hp) -> dict:
    e, icfg = cfg["exp"], cfg["injection"]
    conds = [(a, sc, lv, sd, "all", "base") for a in e["assets"] for sc in e["scenarios"]
             for lv in e["levels"] for sd in range(e["inj_seeds"])]
    if e.get("ablation") and "BTCUSDT" in e["assets"]:
        conds += [("BTCUSDT", sc, 0.05, sd, "train", "base") for sc in e["scenarios"] for sd in range(e["inj_seeds"])]
    if e.get("sensitivity"):                      # dua rentang alternatif besaran G4, tingkat 5%
        conds += [(a, "G4", 0.05, sd, "all", rid) for a in e["assets"]
                  for rid in icfg.get("sensitivity", {}) for sd in range(e["inj_seeds"])]
    n_folds = len(e["folds"]) if e.get("folds") else cfg["walkforward"]["n_folds"]
    seeds = sum(e["model_seeds"] if m != "naive" else 1 for m in e["models"])
    print(f"[B] {len(conds)} kondisi x 4 varian x {n_folds} lipatan x {seeds} fit model = "
          f"{len(conds) * 4 * n_folds * seeds} fit")
    refs, done = {}, 0
    for asset, sc, lv, sd, loc, rid in conds:
        meta = {"exp": "B", "asset": asset, "scenario": sc, "level": lv, "seed_inj": sd, "location": loc,
                "range": rid}
        key = _key(meta)
        if _done(cfg, key):
            continue
        ref = refs.setdefault(asset, Reference(cfg, asset))
        D, deleted = inject(ref.rows0, sc, lv, sd, ref.sigma_rows, icfg,
                            asset_code=cfg["data"]["symbols"].index(asset),
                            eligible_before_ms=ts_ms(cfg["walkforward"]["first_test_start"]) if loc == "train" else None,
                            ranges=None if rid == "base" else icfg["sensitivity"][rid])
        met, st, _ = run_condition(cfg, hp, ref, D, e["models"], e["model_seeds"], meta, e.get("folds"))
        _save(cfg, key, metrics=met, stats=st, detection=detect_eval(cfg, ref, D, deleted, meta))
        done += 1
        print(f"[B] {asset} {sc} {lv:.0%} seed={sd} {loc} {rid} selesai")
    return {"conditions": done}


def collect(cfg) -> dict:
    P = get_paths(cfg)
    d = parts_dir(cfg)
    P.results.mkdir(parents=True, exist_ok=True)
    out = {}
    for name in ["metrics", "stats", "detection", "quality", "candidates"]:
        fs = sorted(d.glob(f"*__{name}.csv")) if d.exists() else []
        parts = []
        for f in fs:
            try:
                parts.append(pd.read_csv(f))
            except pd.errors.EmptyDataError:            # tabel kosong (mis. data latih terlalu sedikit)
                continue
        if parts:
            t = pd.concat(parts, ignore_index=True)
            t.to_csv(P.results / (("kandidat_anomali" if name == "candidates" else name) + ".csv"), index=False)
            out[name] = len(t)
    f = P.results / "metrics.csv"
    if f.exists():
        m = pd.read_csv(f)
        if "range" not in m:
            m["range"] = "base"
        K = ["exp", "scenario", "level", "location", "range", "model", "variant"]
        ps = m[m["seed"].astype(str) != "mean"]
        m = m[(m["seed"].astype(str) == "mean")]
        g = m.groupby(K)[["mae_ret", "rmse_ret", "mae_price", "rmse_price"]].mean().reset_index()
        sd = (ps.groupby(["asset", "seed_inj", "fold"] + K)[["mae_ret", "mae_price"]].std()
                .groupby(K).mean().rename(columns=lambda c: f"sd_antarseed_{c}").reset_index())
        g = g.merge(sd, on=K, how="left")
        g.to_csv(P.results / "ringkasan_metrik.csv", index=False)
    return out