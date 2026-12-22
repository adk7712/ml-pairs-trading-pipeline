"""Overview page: portfolio-level results with honest framing."""
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from app import charts, data_access  # noqa: E402
from app.ui import banner, fmt_money, fmt_pct, metric_card  # noqa: E402


def sharpe_ci(sharpe: float, years: float):
    """Approximate 95% CI: SR +/- 1.96*sqrt((1+0.5*SR^2)/years)."""
    if not years or years <= 0 or not math.isfinite(sharpe):
        return float("nan"), float("nan")
    half = 1.96 * math.sqrt((1 + 0.5 * sharpe ** 2) / years)
    return sharpe - half, sharpe + half


@st.cache_data(show_spinner=False)
def _pair_table(_res, key) -> pd.DataFrame:
    rows = []
    for pair in charts.pair_list(_res):
        n = len(charts.pair_trades_table(_res, pair))
        total = float(_res.pair_summary.loc[pair, "total_pnl"])
        rows.append({"pair": pair, "total_pnl": total, "round_trips": n,
                     "avg_pnl_per_trip": total / n if n else float("nan")})
    return pd.DataFrame(rows, columns=["pair", "total_pnl", "round_trips", "avg_pnl_per_trip"])


res = data_access.load_results_or_stop()
m = charts.summary_metrics(res)
label = data_access.source_label()
oos_start, oos_end = pd.Timestamp(m["oos_start"]), pd.Timestamp(m["oos_end"])
years = max((oos_end - oos_start).days / 365.25, 1e-9)

st.title("Portfolio overview")
st.caption(f"Data source: {label}. Out-of-sample window: {oos_start:%Y-%m-%d} to {oos_end:%Y-%m-%d}.")
if data_access.get_use_demo() or label.startswith("DEMO"):
    banner("Demo mode: these are synthetic prices, not real market results.", "warn")

ret = m["total_return_pct"]
cols = list(st.columns(3)) + list(st.columns(3))  # two rows of three: stays readable on narrow screens
with cols[0]:
    metric_card("Total return", fmt_pct(ret, 2, already_pct=True), "Total PnL as % of starting capital",
                "good" if ret >= 0 else "bad")
with cols[1]:
    metric_card("Total PnL", fmt_money(m["total_pnl"]), None, "good" if m["total_pnl"] >= 0 else "bad")
with cols[2]:
    metric_card("Sharpe ratio", f"{m['sharpe']:.2f}", "Annualised; see 'About these numbers'")
with cols[3]:
    metric_card("Max drawdown", fmt_pct(m["max_drawdown_pct"], 2, already_pct=True), None, "warn")
with cols[4]:
    metric_card("Capital", fmt_money(m["capital"]))
with cols[5]:
    metric_card("Pairs traded", str(m["n_pairs"]))

lo, hi = sharpe_ci(m["sharpe"], years)
ann = ret / years
with st.expander("About these numbers", expanded=False):
    st.markdown(
        f"- **Return and PnL** are measured as a percentage of starting capital ({fmt_money(m['capital'])}) over the "
        f"out-of-sample window ({years:.2f} years), which is about {fmt_pct(ann, 2, already_pct=True)} per year, annualised.\n"
        f"- **Sharpe 95% confidence interval** (approximate): SR ± 1.96·√((1 + 0.5·SR²) / years), "
        f"with years = {years:.2f} calendar years of the out-of-sample window. "
        f"Here that gives **{lo:.2f} to {hi:.2f}**.\n"
        "- **Costs**: only commission is modelled; slippage, borrow fees and market impact are not."
    )
    if math.isfinite(lo) and lo <= 0 <= hi:
        st.warning("The Sharpe interval spans zero: the result is not statistically distinguishable from zero.")
    elif math.isfinite(lo):
        st.info("The Sharpe interval excludes zero, though it ignores selection bias and untested costs.")

st.plotly_chart(charts.equity_drawdown_fig(res), use_container_width=True, theme=None)

left, right = st.columns(2)
with left:
    st.subheader("Daily PnL distribution")
    st.plotly_chart(charts.pnl_hist_fig(res), use_container_width=True, theme=None)
with right:
    st.subheader("PnL by pair")
    st.plotly_chart(charts.pnl_by_pair_fig(res), use_container_width=True, theme=None)

st.subheader("Per-pair summary")
table = _pair_table(res, (data_access.get_use_demo(), res.config))
st.dataframe(
    table, hide_index=True, use_container_width=True,
    column_config={
        "pair": "Pair",
        "total_pnl": st.column_config.NumberColumn("Total PnL ($)", format="%.2f"),
        "round_trips": st.column_config.NumberColumn("Round trips"),
        "avg_pnl_per_trip": st.column_config.NumberColumn("Avg PnL / trip ($)", format="%.2f"),
    },
)
d1, d2, _ = st.columns([1, 1, 4])
d1.download_button("Download trade log (CSV)", res.trade_log.to_csv(index=False).encode(),
                   "trade_log.csv", "text/csv")
d2.download_button("Download pair summary (CSV)", table.to_csv(index=False).encode(),
                   "pair_summary.csv", "text/csv")
