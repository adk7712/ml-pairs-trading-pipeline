"""Pair selection page: how the universe is narrowed down to traded pairs."""
import sys
from itertools import combinations
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from app import charts  # noqa: E402
from app.data_access import load_results_or_stop  # noqa: E402
from app.ui import banner, fmt_money  # noqa: E402


def _money(v: float) -> str:
    return "n/a" if pd.isna(v) else fmt_money(float(v))


def traded_pairs_table(res) -> pd.DataFrame:
    f = res.funnel
    rows = f[f["step"] == "passed_all_filters"]
    out = pd.DataFrame({
        "Pair": rows["pair"].values,
        "Half-life (days)": rows["half_life"].round(1).values,
        "Hurst": [("unavailable" if pd.isna(h) else f"{h:.3f}")
                  for h in (rows["hurst"] if "hurst" in rows else [float("nan")] * len(rows))],
        "Total P&L": [_money(res.pair_summary["total_pnl"].get(p, float("nan"))) for p in rows["pair"]],
    })
    return out.drop_duplicates("Pair").reset_index(drop=True)


def hurst_nan_counts(res):
    f = res.funnel
    rows = f[f["step"] == "passed_all_filters"].drop_duplicates("pair")
    total = len(rows)
    if "hurst" not in rows:
        return total, total
    return int(rows["hurst"].isna().sum()), total


def cluster_table(res) -> pd.DataFrame:
    rows = [{"Cluster": int(c), "Tickers": ", ".join(ts), "Size": len(ts),
             "Candidate pairs": len(list(combinations(ts, 2)))}
            for c, ts in res.clusters.items()]
    return pd.DataFrame(rows, columns=["Cluster", "Tickers", "Size", "Candidate pairs"]).sort_values("Cluster").reset_index(drop=True)


st.title("Pair selection")
res = load_results_or_stop()
cfg = res.config

st.markdown(
    f"The universe is narrowed in stages. **PCA** compresses each stock's in-sample returns, keeping "
    f"{cfg.pca_variance_threshold:.0%} of the variance. **K-Means** then groups stocks into "
    f"{cfg.n_clusters} clusters. Within each cluster, a pair must be **cointegrated** (p < {cfg.pval_threshold:g}), "
    f"have a **half-life** between {cfg.min_half_life:g} and {cfg.max_half_life:g} days, and a "
    f"**Hurst exponent** below {cfg.max_hurst_exponent:g}."
)

n_nan, n_tot = hurst_nan_counts(res)
if n_nan:
    banner(
        f"Hurst is unavailable for {n_nan} of {n_tot} traded pairs. Pairs with an unavailable Hurst "
        "exponent are normally rejected, so please check the data.",
        "warn",
    )
else:
    st.caption("A Hurst exponent H below the cutoff indicates mean reversion; H = 0.5 is a random walk.")

left, right = st.columns(2)
with left:
    st.subheader("Clusters (PCA view)")
    st.plotly_chart(charts.cluster_scatter_fig(res), width="stretch", theme=None)
with right:
    st.subheader("Selection funnel")
    st.plotly_chart(charts.funnel_fig(res), width="stretch", theme=None)
    counts = charts.funnel_counts(res)
    st.caption(" | ".join(f"{label}: {n}" for label, n in counts))

st.subheader("Cluster membership")
st.dataframe(cluster_table(res), hide_index=True, width="stretch")

st.subheader("Rejected after the cointegration step")
st.caption("Pairs that passed the cointegration test but failed the half-life or Hurst filters. Pairs that failed cointegration are not listed.")
rej = charts.rejected_pairs_table(res)
if rej.empty:
    st.info(
        "No pairs were rejected at these settings. Every cointegrated pair already satisfied the "
        "half-life range and the Hurst limit, so those filters removed nothing. "
        "Tightening them in the Strategy lab will start rejecting pairs."
    )
else:
    rej_show = rej.copy()
    rej_show["value"] = [("unavailable" if pd.isna(v) else f"{float(v):.3f}") for v in rej_show["value"]]
    st.dataframe(rej_show, hide_index=True, width="stretch")

st.subheader("Traded pairs")
tp = traded_pairs_table(res)
st.dataframe(tp, hide_index=True, width="stretch")
