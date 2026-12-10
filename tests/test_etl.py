import numpy as np
import pandas as pd

from etl import stats as S
from etl.common import HOUR_MS, grid_spec, read_table
from etl.experiments import Reference, run_condition, real_rows
from etl.injection import inject
from etl.rules import apply_rules
from etl.silver import build_silver, silver_rows
from etl.variants import build_variant
from etl.walkforward import make_folds, prepare

import run_pipeline


def _row(**kw):
    base = dict(open_time_ms=3600000 * 10, close_time_ms=3600000 * 11 - 1, open=10.0, high=11.0, low=9.0,
                close=10.5, volume=5.0, quote_volume=50.0, n_trades=3.0, taker_buy_base=2.0, taker_buy_quote=20.0)
    base.update(kw)
    return base


def test_rules_each_violation():
    cases = {"r1": _row(open=0.0), "r2": _row(high=10.2), "r3": _row(low=10.4), "r4": _row(high=9.0, low=9.5, open=9.2, close=9.1),
             "r5": _row(volume=-1.0), "r6": _row(close_time_ms=3600000 * 11 - 5), "r8": _row(quote_volume=500.0)}
    for rule, row in cases.items():
        fl = apply_rules(pd.DataFrame([row]))
        assert not fl[rule].iloc[0], rule
    assert apply_rules(pd.DataFrame([_row()]))[["r1", "r2", "r3", "r4", "r5", "r6", "r7", "r8"]].all().all()
    dup = apply_rules(pd.DataFrame([_row(), _row()]))
    assert dup["r7"].tolist() == [True, False]
    nan = apply_rules(pd.DataFrame([_row(close=np.nan)]))
    assert not nan["r1"].iloc[0] and nan["r2"].iloc[0]          # NaN hanya menggugurkan R1


def test_injection_properties(cfg, bronze):
    build_silver(cfg)
    ref = Reference(cfg, "BTCUSDT")
    n, ic = len(ref.rows0), cfg["injection"]
    for sc in ["G1", "G2", "G3", "G4"]:
        D, deleted = inject(ref.rows0, sc, 0.05, 1, ref.sigma_rows, ic)
        k = round(0.05 * n)
        if sc == "G3":
            assert len(deleted) == k and len(D) == n - k
        elif sc == "G2":
            assert len(D) == n + k and D["corrupt"].sum() == k
            assert apply_rules(D)["is_duplicate"].sum() == k
        else:
            assert D["corrupt"].sum() == k and len(D) == n
        D2, _ = inject(ref.rows0, sc, 0.05, 1, ref.sigma_rows, ic)
        pd.testing.assert_frame_equal(D, D2)                     # deterministik menurut seed
    D, _ = inject(ref.rows0, "G1", 0.05, 1, ref.sigma_rows, ic)
    assert D[["open", "high", "low", "close", "volume"]].isna().any(axis=1).sum() == round(0.05 * n)


def test_silver_idempotent_and_no_imputation(cfg, bronze):
    r1 = build_silver(cfg)
    h1 = read_table(f"{cfg['paths']['data_dir']}/silver/summary.parquet")["content_hash"].tolist()
    build_silver(cfg)
    h2 = read_table(f"{cfg['paths']['data_dir']}/silver/summary.parquet")["content_hash"].tolist()
    assert h1 == h2 and r1["rows"] == len(bronze)                # idempoten; tidak ada baris ditambah/diisi


def test_variants_and_leakage(cfg, bronze):
    build_silver(cfg)
    ref = Reference(cfg, "BTCUSDT")
    s0, N = grid_spec(cfg)
    D = real_rows(cfg, "BTCUSDT")
    fold = make_folds(cfg)[0]
    V = {v: build_variant(D, v, s0, N) for v in ["V1", "V2", "V3", "V4"]}
    assert len(V["V3"].df) == N and V["V3"].imputed.sum() == N - len(ref.rows0)
    # ubah seluruh data pada/ setelah awal blok uji: statistik yang dipelajari harus sama persis
    D2 = D.copy()
    after = D2["open_time_ms"] >= s0 + fold.start * HOUR_MS
    for c in ["open", "high", "low", "close"]:
        D2.loc[after, c] *= 1.7
    D2.loc[after, "volume"] *= 5
    for v in ["V1", "V2", "V3", "V4"]:
        a = prepare(V[v], fold, 24, cfg, v)
        b = prepare(build_variant(D2, v, s0, N), fold, 24, cfg, v)
        for k in ["median", "mean", "std"]:
            np.testing.assert_allclose(a.state[k], b.state[k])
        np.testing.assert_allclose(a.Xtr, b.Xtr)
        np.testing.assert_allclose(a.ytr, b.ytr)
        if v == "V4":
            np.testing.assert_allclose(a.state["winsor_q"], b.state["winsor_q"])
        assert a.te_slot.min() >= fold.start


def test_run_condition_end_to_end(cfg, bronze):
    build_silver(cfg)
    ref = Reference(cfg, "BTCUSDT")
    meta = {"exp": "A", "asset": "BTCUSDT", "scenario": "real", "level": 0.0, "seed_inj": 0, "location": "all"}
    hp = {"L": 24, "max_epochs": 1}
    met, st, V = run_condition(cfg, hp, ref, real_rows(cfg, "BTCUSDT"), ["naive", "ridge"], 1, meta)
    assert set(met["variant"]) == {"V1", "V2", "V3", "V4"} and met["mae_price"].notna().all()
    assert (met["coverage"] > 0.5).all()
    assert {"dm", "wilcoxon"} <= set(st["test"])
    # data bersih: V1 dan V2 identik (tidak ada baris yang dikarantina)
    ens = met[(met["seed"] == "mean") & (met["model"] == "naive")].pivot_table(index="fold", columns="variant", values="mae_price")
    np.testing.assert_allclose(ens["V1"], ens["V2"])


def test_stats():
    rng = np.random.default_rng(0)
    e = rng.normal(0, 1, 5000)
    assert S.dm_test(e ** 2, e ** 2)["dm_p"] != S.dm_test(e ** 2, e ** 2)["dm_p"]      # NaN bila identik
    r = S.dm_test((1.2 * e) ** 2, e ** 2)
    assert r["dm_stat"] > 0 and r["dm_p"] < 0.05
    np.testing.assert_allclose(S.holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])
    b = S.block_bootstrap_delta(1.2 * e, e, B=200)
    assert b["d_mae_lo"] < b["d_mae"] < b["d_mae_hi"]
    assert np.isnan(S.wilcoxon_folds([0.1, 0.2]).get("wilcoxon_p"))


def test_orchestrator_stops_on_failure(cfg, bronze, tmp_path, monkeypatch):
    import yaml
    p = tmp_path / "cfg.yaml"
    c = {k: v for k, v in cfg.items() if k != "exp"}
    p.write_text(yaml.safe_dump(c))
    rc = run_pipeline.main(["--config", str(p), "--stages", "silver,collect", "--fail-at", "silver"])
    assert rc == 1
    assert not (tmp_path / "data" / "silver" / "summary.parquet").exists()          # tahap berikutnya tak jalan
    log = (tmp_path / "logs" / "runs.jsonl").read_text()
    assert '"status": "failed"' in log and "collect" not in log


def test_exp_b_and_detection(cfg, bronze):
    from etl.experiments import collect, run_exp_b
    cfg["exp"].update(scenarios=["G1", "G2", "G3", "G4"], levels=[0.05], ablation=True)
    cfg["anomaly"]["detect_train_end"] = "2021-04-01"
    build_silver(cfg)
    run_exp_b(cfg, {"L": 24, "max_epochs": 1})
    out = collect(cfg)
    import pandas as pd
    from etl.common import get_paths
    R = get_paths(cfg).results
    det = pd.read_csv(R / "detection.csv")
    assert set(det["scenario"]) == {"G1", "G2", "G3", "G4"} and {"rules", "iforest", "combined"} == set(det["config"])
    g = det[(det["period"] == "test") & (det["config"] == "rules") & (det["location"] == "all")].set_index("scenario")
    assert g.loc["G2", "recall"] == 1.0 and g.loc["G3", "recall"] == 1.0 and g.loc["G1", "recall"] == 1.0
    assert (det[(det["config"] == "iforest") & (det["scenario"] == "G3")]["tp"] == 0).all()   # IF tak bisa lihat baris hilang
    assert "train" in set(pd.read_csv(R / "metrics.csv")["location"]) and out["metrics"] > 0
    assert (R / "ringkasan_metrik.csv").exists()


def test_alerts(cfg, bronze):
    from etl.alerts import compute_alerts
    build_silver(cfg)
    assert {"kelengkapan"} == set(compute_alerts(cfg)["jenis"])   # 12 jam hilang -> kelengkapan 99,7% < 99,9%
    cfg["alerts"]["completeness_min"] = 0.99
    assert compute_alerts(cfg).empty                              # ambang dilonggarkan -> tidak ada peringatan
    cfg["alerts"]["completeness_min"] = 0.9999999
    cfg["alerts"]["quarantine_max"] = -1
    al = compute_alerts(cfg)
    assert {"kelengkapan", "karantina"} <= set(al["jenis"])


def test_tune_bench_report(cfg, bronze, tmp_path):
    import yaml
    from etl.bench import check_idempotent, performance, replay_incremental
    from etl.common import get_paths, load_hparams
    from etl.experiments import collect, run_exp_a, run_exp_b
    from etl.report import build_report
    from etl.tune import run_tune
    build_silver(cfg)
    out = tmp_path / "hp.yaml"
    res = run_tune(cfg, load_hparams(cfg), models=("ridge",), L_grid=(24, 48), out_path=out)
    hp = yaml.safe_load(out.read_text())
    assert hp["frozen"] is True and hp["L"] in (24, 48) and res["n_trials"] >= 4
    assert all(r["value"] == "LULUS" for r in check_idempotent(cfg))
    r = replay_incremental(cfg, "BTCUSDT", split="2021-05-15")
    assert r["value"] == "LULUS", r
    assert any("ukuran_silver" in x["item"] for x in performance(cfg, "BTCUSDT", n_runs=1))
    cfg["anomaly"]["detect_train_end"] = "2021-04-01"
    run_exp_a(cfg, {"L": 24, "max_epochs": 1})
    run_exp_b(cfg, {"L": 24, "max_epochs": 1})
    collect(cfg)
    rep = build_report(cfg)
    R = get_paths(cfg).results
    assert (R / "laporan_ringkas.md").exists() and (R / "figures" / "gambar_deteksi_f1.png").exists()
    assert "Eksperimen B" in (R / "laporan_ringkas.md").read_text(encoding="utf-8")


def test_gold_timeliness_rows_in(cfg, bronze):
    from etl.common import get_paths
    from etl.gold import build_gold
    out = build_silver(cfg)
    assert out["rows_in"] == out["rows"] == len(bronze)             # baris masuk = baris keluar (tak ada yang dibuang)
    s = read_table(get_paths(cfg).silver / "summary.parquet")
    assert "timeliness" in s.columns and s["timeliness"].isna().all()   # data historis: tidak berlaku
    build_gold(cfg)
    t = read_table(get_paths(cfg).gold / "real" / "BTCUSDT__V3.parquet")
    assert len(t) == 4344 and {"y_next_logret", "imputed"} <= set(t.columns)


def test_sensitivity_candidates_runmeta(cfg, bronze):
    from etl.common import data_hash, get_paths, lib_versions
    from etl.experiments import collect, run_exp_a, run_exp_b
    import pandas as pd
    cfg["exp"].update(scenarios=["G4"], levels=[0.05], ablation=False, sensitivity=True)
    cfg["anomaly"]["detect_train_end"] = "2021-04-01"
    build_silver(cfg)
    run_exp_a(cfg, {"L": 24, "max_epochs": 1})
    run_exp_b(cfg, {"L": 24, "max_epochs": 1})
    collect(cfg)
    R = get_paths(cfg).results
    m = pd.read_csv(R / "metrics.csv")
    assert set(m[m["exp"] == "B"]["range"]) == {"base", "r1", "r2"}
    assert len(pd.read_csv(R / "kandidat_anomali.csv")) > 0
    assert "sd_antarseed_mae_ret" in pd.read_csv(R / "ringkasan_metrik.csv").columns
    assert data_hash(cfg) and "pandas" in lib_versions()
