"""Orkestrasi pipeline: menjalankan tahap berurutan, berhenti bila satu tahap gagal, mencatat log run.

Contoh:
    python run_pipeline.py --stages import_legacy,silver --legacy-dir raw/binance
    python run_pipeline.py --stages exp_a,collect --profile smoke
    python run_pipeline.py --stages bench                              # idempotensi, replay, performa
    python run_pipeline.py --profile ringan                            # silver,tune,exp_a,exp_b,collect,report
    python run_pipeline.py --stages silver,exp_a --fail-at silver     # uji orkestrasi (kegagalan sengaja)
"""
from __future__ import annotations

import argparse
import sys
import time
import uuid

from etl import experiments as X
from etl.common import (append_run_log, data_hash, get_paths, git_commit, lib_versions, load_config,
                        load_hparams, utc_now_iso)
from etl.ingest import import_legacy, ingest_symbol
from etl.silver import build_silver

ALL = ["silver", "gold", "tune", "exp_a", "exp_b", "collect", "report"]      # urutan penelitian (tanpa ingest/bench)


def stage_fn(name, cfg, args):
    if name == "import_legacy":
        return lambda: {"imported": import_legacy(cfg, args.legacy_dir)}
    if name == "ingest":
        return lambda: {"ingested": [ingest_symbol(cfg, s) for s in cfg["data"]["symbols"]]}
    if name == "silver":
        return lambda: build_silver(cfg)
    if name == "exp_a":
        return lambda: X.run_exp_a(cfg, load_hparams(cfg))
    if name == "exp_b":
        return lambda: X.run_exp_b(cfg, load_hparams(cfg))
    if name == "gold":
        from etl.gold import build_gold
        return lambda: build_gold(cfg)
    if name == "tune":
        from etl.tune import run_tune
        a = "BTCUSDT" if "BTCUSDT" in cfg["exp"]["assets"] else cfg["exp"]["assets"][0]
        return lambda: run_tune(cfg, load_hparams(cfg), asset=a, models=tuple(
            m for m in cfg["exp"]["models"] if m != "naive"))
    if name == "bench":
        from etl.bench import run_bench
        return lambda: run_bench(cfg, n_runs=args.bench_runs)
    if name == "report":
        from etl.report import build_report
        return lambda: build_report(cfg)
    if name == "collect":
        return lambda: X.collect(cfg)
    raise SystemExit(f"tahap tidak dikenal: {name}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stages", default=",".join(ALL))
    ap.add_argument("--profile", default=None)
    ap.add_argument("--config", default=None)
    ap.add_argument("--legacy-dir", default="raw/binance")
    ap.add_argument("--bench-runs", type=int, default=5)
    ap.add_argument("--fail-at", default=None, help="sisipkan kegagalan sengaja pada tahap ini")
    args = ap.parse_args(argv)
    cfg = load_config(args.config, args.profile)
    batch = f"{utc_now_iso()}-{uuid.uuid4().hex[:6]}"
    for name in args.stages.split(","):
        t0, rec = time.time(), {"batch_id": batch, "stage": name, "git": git_commit(),
                                "profile": cfg["profile"], "started_utc": utc_now_iso(), "seed": cfg["seed"],
                                "config_exp": cfg["exp"], "versions": lib_versions()}
        try:
            if args.fail_at == name:
                raise RuntimeError(f"kegagalan sengaja pada tahap {name}")
            rec.update(stage_fn(name, cfg, args)())
            rec["data_hash"] = data_hash(cfg)
            rec.update(status="ok", seconds=round(time.time() - t0, 2))
            append_run_log(cfg, rec)
            print(f"[{name}] ok ({rec['seconds']} dtk)")
        except Exception as ex:                       # berhenti: tahap berikutnya tidak dijalankan
            rec.update(status="failed", error=str(ex), seconds=round(time.time() - t0, 2))
            append_run_log(cfg, rec)
            print(f"[{name}] GAGAL: {ex}", file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
