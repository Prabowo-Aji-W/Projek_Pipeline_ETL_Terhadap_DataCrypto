"""Ringkasan hasil: tabel Markdown (siap salin ke Word) dan grafik PNG dari results/*.csv."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .common import get_paths


def md_table(df: pd.DataFrame, floatfmt="{:.6g}") -> str:
    if df.empty:
        return "_(tidak ada data)_\n"
    d = df.copy()
    for c in d.columns:
        if pd.api.types.is_float_dtype(d[c]):
            d[c] = d[c].map(lambda v: "" if pd.isna(v) else floatfmt.format(v))
    head = "| " + " | ".join(map(str, d.columns)) + " |\n|" + "---|" * len(d.columns) + "\n"
    return head + "\n".join("| " + " | ".join(map(str, r)) + " |" for r in d.itertuples(index=False)) + "\n"


def _csv(R, name):
    f = R / name
    return pd.read_csv(f) if f.exists() else pd.DataFrame()


def cross_asset_corr(cfg) -> pd.DataFrame:
    from .silver import silver_rows
    cols = {}
    for sym in cfg["data"]["symbols"]:
        try:
            d = silver_rows(cfg, sym)
        except Exception:
            continue
        d = d[d["is_valid"]].set_index("open_time_ms")["close"]
        cols[sym] = np.log(d).diff().where(d.index.to_series().diff() == 3_600_000)
    return pd.DataFrame(cols).corr() if len(cols) >= 2 else pd.DataFrame()


def build_report(cfg) -> dict:
    R = get_paths(cfg).results
    fig_dir = R / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    met, st, det, qual = (_csv(R, f"{n}.csv") for n in ["metrics", "stats", "detection", "quality"])
    bench = _csv(R, "pipeline_bench.csv")
    for t in (met, det):
        if not t.empty and "range" not in t:
            t["range"] = "base"
    md = ["# Ringkasan hasil (dibuat otomatis)\n",
          "> Periksa profil yang dipakai (smoke/ringan hanya uji awal). Angka di sini bukan interpretasi.\n"]
    made = []

    if not qual.empty:
        md += ["## Profil kualitas data nyata per varian (eksperimen A)\n",
               md_table(qual.groupby("variant")[["completeness_real", "completeness_after_fill", "uniqueness",
                                                   "validity", "consistency"]].mean().reset_index(), "{:.5f}")]

    if not met.empty:
        m = met[met["seed"].astype(str) == "mean"]
        base = (m[m["variant"] == "V1"].groupby(["exp", "asset", "scenario", "level", "location", "range", "seed_inj", "model"])
                [["mae_ret", "mae_price"]].mean().rename(columns=lambda c: c + "_V1"))
        g = (m.groupby(["exp", "asset", "scenario", "level", "location", "range", "seed_inj", "model", "variant"])
             [["mae_ret", "mae_price"]].mean().reset_index())
        g = g.merge(base.reset_index(), on=["exp", "asset", "scenario", "level", "location", "range", "seed_inj", "model"])
        g["d_mae_ret_pct"] = 100 * (g["mae_ret"] / g["mae_ret_V1"] - 1)
        g["d_mae_price_pct"] = 100 * (g["mae_price"] / g["mae_price_V1"] - 1)
        g.to_csv(R / "tabel_selisih_vs_V1.csv", index=False)
        a = g[g["exp"] == "A"].groupby(["model", "variant"])[["mae_ret", "mae_price", "d_mae_ret_pct", "d_mae_price_pct"]].mean().reset_index()
        md += ["## Eksperimen A: MAE rata-rata per model dan varian (selisih % terhadap V1)\n", md_table(a, "{:.5g}")]
        b = g[(g["exp"] == "B") & (g["location"] == "all") & (g["range"] == "base")]
        sens = g[(g["exp"] == "B") & (g["range"] != "base")]
        if not sens.empty:
            md += ["## Sensitivitas besaran G4 (selisih MAE harga % vs V1)\n",
                   md_table(sens.groupby(["range", "model", "variant"])["d_mae_price_pct"].mean().reset_index(), "{:.3g}")]
        if not b.empty:
            t = b.groupby(["scenario", "level", "model", "variant"])["d_mae_price_pct"].mean().reset_index()
            md += ["## Eksperimen B: selisih MAE harga (%) terhadap V1, rata-rata antarseed injeksi dan aset\n",
                   md_table(t, "{:.3g}")]
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            models = [x for x in ["lstm", "xgboost", "naive", "ridge"] if x in set(t["model"])]
            fig, axes = plt.subplots(1, len(models), figsize=(5.2 * len(models), 3.8), squeeze=False)
            for ax, mdl in zip(axes[0], models):
                p = t[(t["model"] == mdl) & (t["variant"] != "V1")]
                p = p.assign(k=p["scenario"] + " " + (p["level"] * 100).round().astype(int).astype(str) + "%")
                pv = p.pivot_table(index="k", columns="variant", values="d_mae_price_pct")
                im = ax.imshow(pv.values, cmap="RdBu_r", vmin=-max(5, np.nanmax(np.abs(pv.values))),
                               vmax=max(5, np.nanmax(np.abs(pv.values))), aspect="auto")
                ax.set_xticks(range(pv.shape[1]), pv.columns)
                ax.set_yticks(range(pv.shape[0]), pv.index)
                ax.set_title(f"{mdl}: Δ MAE harga (%) vs V1")
                for i in range(pv.shape[0]):
                    for j in range(pv.shape[1]):
                        ax.text(j, i, f"{pv.values[i, j]:.1f}", ha="center", va="center", fontsize=8)
                fig.colorbar(im, ax=ax, shrink=0.8)
            fig.tight_layout()
            fig.savefig(fig_dir / "gambar_selisih_mae_vs_V1.png", dpi=200)
            plt.close(fig)
            made.append("gambar_selisih_mae_vs_V1.png")

    if not st.empty:
        d = st[(st["test"] == "dm")]
        t = d.groupby(["model", "variant", "loss"]).agg(
            dm_p_holm_median=("dm_p_holm", "median"),
            share_signif=("dm_p_holm", lambda x: float((x < cfg["stats"]["alpha"]).mean()))).reset_index()
        md += ["## Uji Diebold-Mariano (p Holm median dan proporsi kondisi signifikan)\n", md_table(t, "{:.4g}")]

    if not det.empty:
        te = det[(det["period"] == "test") & (det["location"] == "all") & (det["range"] == "base")]
        t = te.groupby(["scenario", "level", "config"])[["precision", "recall", "f1", "pr_auc"]].mean().reset_index()
        md += ["## Deteksi anomali (periode uji): rata-rata antarseed dan aset\n", md_table(t, "{:.3f}")]
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        pv = te.groupby(["scenario", "config"])["f1"].mean().unstack()
        fig, ax = plt.subplots(figsize=(6, 3.6))
        pv.plot.bar(ax=ax, rot=0)
        ax.set_ylabel("F1 (periode uji)")
        ax.set_title("Deteksi anomali per jenis gangguan")
        fig.tight_layout()
        fig.savefig(fig_dir / "gambar_deteksi_f1.png", dpi=200)
        plt.close(fig)
        made.append("gambar_deteksi_f1.png")

    corr = cross_asset_corr(cfg)
    if not corr.empty:
        corr.to_csv(R / "korelasi_antaraset.csv")
        md += ["## Korelasi log-return antaraset (data nyata; replikasi antaraset bukan sampel independen)\n",
               md_table(corr.reset_index(), "{:.3f}")]
    if not bench.empty:
        md += ["## Pengujian pipeline\n", md_table(bench)]
    (R / "laporan_ringkas.md").write_text("\n".join(md), encoding="utf-8")
    return {"laporan": str(R / "laporan_ringkas.md"), "gambar": made}
