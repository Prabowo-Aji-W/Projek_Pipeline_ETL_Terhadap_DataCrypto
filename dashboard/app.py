"""Dashboard lokal (Streamlit), hanya-baca. Jalankan dari folder proyek:  streamlit run dashboard/app.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
import plotly.express as px
import streamlit as st

from etl.alerts import compute_alerts, last_runs
from etl.common import dir_size, get_paths, load_config

cfg = load_config()
P = get_paths(cfg)
st.set_page_config(page_title="Dashboard ETL Kline Binance", layout="wide")
st.title("Dashboard Pipeline ETL dan Prediksi LSTM - Kline Binance")


def csv(path):
    return pd.read_csv(path) if Path(path).exists() else pd.DataFrame()


@st.cache_data(ttl=30)
def quarantine():
    fs = sorted((P.silver / "quarantine").glob("*.parquet"))
    if not fs:
        return pd.DataFrame()
    try:                                       # DuckDB membaca Parquet tanpa server (akses hanya baca)
        import duckdb
        con = duckdb.connect(":memory:")
        return con.sql("SELECT * FROM read_parquet(?)", params=[[str(f) for f in fs]]).df()
    except Exception:
        return pd.concat([pd.read_parquet(f) for f in fs], ignore_index=True)


t1, t2, t3, t4 = st.tabs(["Kualitas data", "Karantina dan peringatan", "Status pipeline", "Hasil eksperimen"])

with t1:
    s = csv(P.silver / "summary.csv")
    if s.empty:
        st.info("Belum ada data silver. Jalankan: python run_pipeline.py --stages import_legacy,silver")
    else:
        c = st.columns(4)
        c[0].metric("Total baris silver", f"{int(s['rows'].sum()):,}")
        c[1].metric("Kelengkapan terendah", f"{s['completeness'].min():.3%}")
        c[2].metric("Validitas terendah", f"{s['validity'].min():.3%}")
        c[3].metric("Dikarantina", int(s["quarantined"].sum()))
        m = s.melt(id_vars="symbol", value_vars=["completeness", "uniqueness", "validity", "consistency"])
        fig = px.bar(m, x="symbol", y="value", color="variable", barmode="group", title="Dimensi kualitas per aset")
        fig.update_yaxes(range=[min(0.99, m["value"].min() - 0.001), 1.0001])
        st.plotly_chart(fig, width="stretch")
        st.dataframe(s.drop(columns=["content_hash"], errors="ignore"), width="stretch")
    q = csv(P.results / "quality.csv")
    if not q.empty:
        st.subheader("Profil kualitas per varian (eksperimen A)")
        st.dataframe(q, width="stretch")

with t2:
    al = compute_alerts(cfg)
    st.subheader("Peringatan")
    if al.empty:
        st.success("Tidak ada peringatan aktif.")
    else:
        st.error(f"{len(al)} peringatan aktif")
        st.dataframe(al, width="stretch")
    qa = quarantine()
    st.subheader("Karantina")
    if qa.empty:
        st.info("Tidak ada baris dikarantina.")
    else:
        by = qa.groupby(["symbol", "quarantine_reason"]).size().reset_index(name="jumlah")
        st.plotly_chart(px.bar(by, x="symbol", y="jumlah", color="quarantine_reason",
                               title="Baris dikarantina per aset dan kode alasan"), width="stretch")
        st.dataframe(qa[["symbol", "open_time", "open", "high", "low", "close", "volume",
                         "close_time_ms", "open_time_ms", "quarantine_reason"]], width="stretch")

with t3:
    runs = last_runs(cfg)
    st.subheader("Log run terakhir")
    if runs.empty:
        st.info("Belum ada log. Jalankan run_pipeline.py.")
    else:
        st.dataframe(runs.sort_values("started_utc", ascending=False).head(50), width="stretch")
    sizes = {n: dir_size(p) / 1e6 for n, p in [("bronze", P.bronze), ("silver", P.silver), ("gold", P.gold)] if p.exists()}
    if sizes:
        st.subheader("Ukuran penyimpanan per lapisan (MB)")
        st.dataframe(pd.DataFrame({"lapisan": list(sizes), "MB": [round(v, 1) for v in sizes.values()]}))

with t4:
    r = csv(P.results / "ringkasan_metrik.csv")
    if r.empty:
        st.info("Belum ada hasil. Jalankan: python run_pipeline.py --stages exp_a,exp_b,collect --profile ringan")
    else:
        st.warning("Hasil dari profil smoke/ringan hanya untuk uji awal, bukan hasil akhir penelitian.")
        c = st.columns(3)
        exp = c[0].selectbox("Eksperimen", sorted(r["exp"].unique()))
        sub = r[r["exp"] == exp]
        sc = c[1].selectbox("Skenario", sorted(sub["scenario"].unique()))
        sub = sub[sub["scenario"] == sc]
        met = c[2].selectbox("Metrik", ["mae_ret", "rmse_ret", "mae_price", "rmse_price"])
        st.plotly_chart(px.bar(sub, x="variant", y=met, color="model", barmode="group",
                               facet_col="level" if sub["level"].nunique() > 1 else None,
                               title=f"{met} per varian ({exp}, {sc})"), width="stretch")
        with st.expander("Tabel ringkasan"):
            st.dataframe(sub, width="stretch")
    for name, title in [("detection.csv", "Deteksi anomali"), ("stats.csv", "Uji statistik")]:
        t = csv(P.results / name)
        if not t.empty:
            with st.expander(title):
                st.dataframe(t, width="stretch")