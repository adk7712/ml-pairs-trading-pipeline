"""Pair explorer page: one pair at a time."""
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402

from app import charts, data_access  # noqa: E402
from app.ui import banner, fmt_money, metric_card  # noqa: E402

res = data_access.load_results_or_stop()
cfg = res.config

st.title("Pair explorer")
pairs = charts.pair_list(res)
if not pairs:
    st.info("No traded pairs for the current configuration.")
    st.stop()

# Persist the choice under a non-widget key so it survives navigation.
if st.session_state.get("explorer_pair") not in pairs:
    st.session_state["explorer_pair"] = pairs[0]
st.session_state["_explorer_widget"] = st.session_state["explorer_pair"]


def _remember():
    st.session_state["explorer_pair"] = st.session_state["_explorer_widget"]


pair = st.selectbox("Pair (sorted by total PnL)", pairs, key="_explorer_widget", on_change=_remember)
st.session_state["explorer_pair"] = pair

stats = charts.pair_stats(res, pair)
hl, hurst = stats["half_life"], stats["hurst"]

# Status vs current filters
problems, notes = [], []
if math.isnan(hl):
    notes.append("half-life unavailable")
elif not (cfg.min_half_life <= hl <= cfg.max_half_life):
    problems.append(f"half-life {hl:.1f} outside {cfg.min_half_life:g} to {cfg.max_half_life:g} days")
if math.isnan(hurst):
    notes.append("Hurst unavailable — pair would be rejected")
elif hurst >= cfg.max_hurst_exponent:
    problems.append(f"Hurst {hurst:.2f} not below {cfg.max_hurst_exponent:g}")
if problems:
    banner("Fails the current filters: " + "; ".join(problems) + ".", "error")
elif notes:
    banner("Passes the current filters. Note: " + "; ".join(notes) + ".", "warn")
else:
    banner(f"Passes the current filters (half-life {cfg.min_half_life:g} to {cfg.max_half_life:g} days, "
           f"Hurst below {cfg.max_hurst_exponent:g}).", "info")

c = st.columns(4)
with c[0]:
    metric_card("Half-life", "n/a" if math.isnan(hl) else f"{hl:.1f} days")
with c[1]:
    metric_card("Hurst exponent", "unavailable" if math.isnan(hurst) else f"{hurst:.2f}")
with c[2]:
    metric_card("Round trips", str(stats["num_trades"]))
with c[3]:
    metric_card("Total PnL", fmt_money(stats["total_pnl"]), None, "good" if stats["total_pnl"] >= 0 else "bad")

st.subheader("Prices (normalised)")
st.plotly_chart(charts.pair_prices_fig(res, pair), use_container_width=True, theme=None)
st.subheader("Spread z-score and trades")
st.plotly_chart(charts.pair_zscore_fig(res, pair), use_container_width=True, theme=None)

st.subheader("Trades")
trades = charts.pair_trades_table(res, pair)
if trades.empty:
    st.info("This pair has no completed trades in the out-of-sample window.")
else:
    st.dataframe(
        trades, hide_index=True, use_container_width=True,
        column_config={
            "entry_date": st.column_config.DateColumn("Entry"),
            "exit_date": st.column_config.DateColumn("Exit"),
            "side": "Side",
            "days_held": st.column_config.NumberColumn("Days held"),
            "pnl": st.column_config.NumberColumn("PnL ($)", format="%.2f"),
            "exit_reason": st.column_config.TextColumn(
                "Exit", help="'End of data' means the trade was still open on the last day of data and is counted "
                             "as closed there. 'Signal' is a normal exit."),
        },
    )
    if (trades["exit_reason"] == "End of data").any():
        st.caption("A trade marked 'End of data' was still open on the last day of the data; it is counted as "
                   "closed that day, not by an exit signal.")
    st.download_button("Download trades (CSV)", trades.to_csv(index=False).encode(),
                       f"trades_{pair}.csv", "text/csv")
