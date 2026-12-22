"""Pure chart / table builders. Input: PipelineResults (+ pair string like 'HD-ORCL')."""
from __future__ import annotations

from itertools import combinations
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from pipeline import PipelineResults

TEAL = "#0B6E6E"
ORANGE = "#B45309"
INK = "#1F2933"
MUTED = "#6B7280"
GRID = "#E5E7EB"
DARK = False  # set per run by app.ui.apply_theme()


def set_dark(on: bool) -> None:
    global DARK
    DARK = bool(on)


def _ink() -> str:
    return "#E5E7EB" if DARK else INK


CLUSTER_COLORS = [TEAL, ORANGE, "#2563EB", "#7C3AED", "#15803D", "#BE185D", "#6B7280", "#CA8A04"]


def _style(fig: go.Figure, height: int = 380, **margin) -> go.Figure:
    m = dict(l=50, r=20, t=30, b=40)
    m.update(margin)
    bg = "#161B22" if DARK else "white"
    grid = "#2D333B" if DARK else GRID
    fig.update_layout(
        template="plotly_dark" if DARK else "plotly_white", paper_bgcolor=bg, plot_bgcolor=bg,
        font=dict(color=_ink(), size=12), margin=m, height=height,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
    )
    fig.update_xaxes(showgrid=False, linecolor=grid, tickfont=dict(color=_ink()), title_font=dict(color=_ink()))
    fig.update_yaxes(gridcolor=grid, zeroline=False, tickfont=dict(color=_ink()), title_font=dict(color=_ink()))
    fig.update_layout(legend_font_color=_ink())
    return fig


def _split(pair: str) -> Tuple[str, str]:
    y, x = pair.split("-")
    return y, x


# ---------------------------------------------------------------- portfolio
def equity_drawdown_fig(res: PipelineResults) -> go.Figure:
    eq = res.equity
    dd_pct = (eq / eq.cummax() - 1) * 100
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.72, 0.28], vertical_spacing=0.06)
    fig.add_trace(go.Scatter(x=eq.index, y=eq.values, name="Equity", line=dict(color=TEAL, width=2)), row=1, col=1)
    fig.add_hline(y=res.config.capital, line=dict(color=MUTED, dash="dot", width=1),
                  annotation_text="Start capital", annotation_position="bottom right", row=1, col=1)
    fig.add_trace(go.Scatter(x=dd_pct.index, y=dd_pct.values, name="Drawdown", fill="tozeroy",
                             line=dict(color=ORANGE, width=1), fillcolor="rgba(180,83,9,0.25)"), row=2, col=1)
    fig.update_yaxes(title_text="Equity ($)", tickprefix="$", row=1, col=1)
    fig.update_yaxes(title_text="Drawdown (%)", ticksuffix="%", row=2, col=1)
    fig.update_layout(showlegend=False)
    return _style(fig, height=460)


def pnl_hist_fig(res: PipelineResults) -> go.Figure:
    pnl = res.portfolio_pnl
    nb = 50
    edges = np.linspace(pnl.min(), pnl.max(), nb + 1) if pnl.max() > pnl.min() else np.array([pnl.min() - 1, pnl.max() + 1])
    size = edges[1] - edges[0]
    fig = go.Figure()
    for sel, name, color in ((pnl[pnl < 0], "Loss days", ORANGE), (pnl[pnl >= 0], "Gain days", TEAL)):
        fig.add_trace(go.Histogram(x=sel, name=name, marker_color=color,
                                   xbins=dict(start=edges[0], end=edges[-1], size=size)))
    fig.update_layout(barmode="overlay", bargap=0.05)
    fig.update_xaxes(title_text="Daily PnL ($)", tickprefix="$")
    fig.update_yaxes(title_text="Days")
    return _style(fig, height=320)


def pnl_by_pair_fig(res: PipelineResults) -> go.Figure:
    s = res.pair_summary["total_pnl"].sort_values()
    fig = go.Figure(go.Bar(x=s.values, y=s.index, orientation="h",
                           marker_color=[TEAL if v >= 0 else ORANGE for v in s.values],
                           hovertemplate="%{y}: $%{x:,.0f}<extra></extra>"))
    fig.update_xaxes(title_text="Total PnL ($)", tickprefix="$")
    fig.update_yaxes(title_text=None, type="category", showgrid=False)
    return _style(fig, height=max(320, 18 * len(s) + 80), l=90)


# ---------------------------------------------------------------- selection
def cluster_scatter_fig(res: PipelineResults) -> go.Figure:
    t2c = {t: c for c, ts in res.clusters.items() for t in ts}
    df = res.pca_df.copy()
    df["cluster"] = df.index.map(t2c)
    fig = go.Figure()
    uniq = sorted(df["cluster"].dropna().unique())
    for i, c in enumerate(uniq):
        sub = df[df["cluster"] == c]
        fig.add_trace(go.Scatter(
            x=sub["PC1"], y=sub["PC2"], mode="markers+text", text=sub.index, textposition="top right",
            textfont=dict(size=10), name=f"Cluster {int(c)}",
            marker=dict(size=10, color=CLUSTER_COLORS[i % len(CLUSTER_COLORS)], opacity=0.85)))
    un = df[df["cluster"].isna()]
    if len(un):
        fig.add_trace(go.Scatter(x=un["PC1"], y=un["PC2"], mode="markers+text", text=un.index,
                                 textposition="top right", name="Unclustered",
                                 marker=dict(size=9, color="#9CA3AF")))
    fig.update_xaxes(title_text="Principal component 1")
    fig.update_yaxes(title_text="Principal component 2")
    return _style(fig, height=480)


def funnel_counts(res: PipelineResults) -> List[Tuple[str, int]]:
    f = res.funnel
    candidates = sum(len(list(combinations(ts, 2))) for ts in res.clusters.values())
    coint = int(f.loc[f["step"] == "cointegration", "num_pairs"].sum())
    hl_ok = int(f.loc[f["step"].isin(["hurst_rejected", "passed_all_filters"]), "pair"].nunique())
    hurst_ok = int(f.loc[f["step"] == "passed_all_filters", "pair"].nunique())
    return [("Candidate pairs in clusters", candidates), ("Cointegrated", coint),
            ("Half-life passed", hl_ok), ("Hurst passed", hurst_ok)]


def funnel_fig(res: PipelineResults) -> go.Figure:
    data = funnel_counts(res)
    fig = go.Figure(go.Bar(
        x=[n for _, n in data], y=[l for l, _ in data], orientation="h", text=[n for _, n in data],
        textposition="outside", cliponaxis=False, marker_color=[TEAL, TEAL, TEAL, ORANGE]))
    fig.update_yaxes(autorange="reversed", showgrid=False)
    fig.update_xaxes(title_text="Number of pairs",
                     range=[0, max(1, max(n for _, n in data)) * 1.15])
    return _style(fig, height=260, l=170, r=60)


def rejected_pairs_table(res: PipelineResults) -> pd.DataFrame:
    cfg, f = res.config, res.funnel
    rows = []
    for _, r in f[f["step"] == "half_life_rejected"].iterrows():
        v = r.get("half_life")
        rows.append({"pair": r["pair"], "filter": "Half-life", "value": v,
                     "rule": f"{cfg.min_half_life:g} to {cfg.max_half_life:g} days"})
    for _, r in f[f["step"] == "hurst_rejected"].iterrows():
        rows.append({"pair": r["pair"], "filter": "Hurst exponent", "value": r.get("hurst"),
                     "rule": f"< {cfg.max_hurst_exponent:g}"})
    return pd.DataFrame(rows, columns=["pair", "filter", "value", "rule"])


# ---------------------------------------------------------------- pair detail
def pair_list(res: PipelineResults) -> List[str]:
    return list(res.pair_summary["total_pnl"].sort_values(ascending=False).index)


def pair_prices_fig(res: PipelineResults, pair: str) -> go.Figure:
    y, x = _split(pair)
    p = res.prices_out[[y, x]].dropna()
    norm = p / p.iloc[0] * 100
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=norm.index, y=norm[y], name=y, line=dict(color=TEAL, width=1.8)))
    fig.add_trace(go.Scatter(x=norm.index, y=norm[x], name=x, line=dict(color=ORANGE, width=1.8)))
    fig.update_yaxes(title_text="Price (start = 100)")
    return _style(fig, height=300)


def _zscore(res: PipelineResults, pair: str) -> pd.Series:
    cfg = res.config
    y, x = _split(pair)
    yp, xp = res.prices_out[y], res.prices_out[x]
    beta = (yp.rolling(cfg.rolling_beta).cov(xp) / xp.rolling(cfg.rolling_beta).var()).shift(1)
    spread = yp - beta * xp
    return (spread - spread.rolling(cfg.zscore_window).mean()) / spread.rolling(cfg.zscore_window).std()


def _pair_log(res: PipelineResults, pair: str) -> pd.DataFrame:
    return res.trade_log[res.trade_log["pair"] == pair].sort_values("date").reset_index(drop=True)


def _signal_dates(index: pd.Index, exec_dates) -> list:
    """Map trade-log dates to the bar whose z-score triggered the trade.

    trade_log dates are execution days: the signal is read from the previous close
    and filled at the open of the logged day. Plotting a marker on the logged day
    would draw it one bar late, so use the preceding bar of the z-score index.
    """
    out = []
    for t in exec_dates:
        if t in index:
            i = index.get_loc(t)
            if i > 0:
                out.append(index[i - 1])
    return out


def pair_zscore_fig(res: PipelineResults, pair: str) -> go.Figure:
    cfg = res.config
    z = _zscore(res, pair)
    fig = go.Figure(go.Scatter(x=z.index, y=z.values, name="Z-score", line=dict(color=_ink(), width=1.2)))
    for lvl, color, nm in ((cfg.entry_z, ORANGE, "Entry"), (cfg.exit_z, TEAL, "Exit"),
                           (cfg.stop_loss_z_threshold, "#B91C1C", "Stop")):
        for sgn in (1, -1):
            # Every line gets a real label: annotation_text=None still creates an
            # annotation entry with text=None, which renders as the 'new text' placeholder.
            fig.add_hline(y=sgn * lvl, line=dict(color=color, dash="dash", width=1),
                          annotation_text=f"{nm} {sgn * lvl:+.1f}",
                          annotation_position="top right" if sgn == 1 else "bottom right",
                          annotation_font=dict(size=11, color=MUTED))
    log = _pair_log(res, pair)
    if len(log):
        prev = log["position"].shift(1).fillna(0)
        ent = log[(log["position"] != 0) & (log["position"] != prev)]
        ext = log[(log["position"] == 0) & (prev != 0)]
        for d, name, sym, col in ((ent[ent["position"] > 0], "Long entry", "triangle-up", TEAL),
                                  (ent[ent["position"] < 0], "Short entry", "triangle-down", ORANGE),
                                  (ext, "Exit", "circle", MUTED)):
            dates = _signal_dates(z.index, d["date"])
            fig.add_trace(go.Scatter(x=dates, y=z.loc[dates].values, mode="markers", name=name,
                                     marker=dict(symbol=sym, size=10, color=col,
                                                 line=dict(color="white", width=1))))
    fig.update_yaxes(title_text="Spread z-score")
    return _style(fig, height=340)


def pair_trades_table(res: PipelineResults, pair: str) -> pd.DataFrame:
    """Round trips reconstructed from trade_log.

    Assumptions: trade_log holds one row per day the pair was held plus the exit
    day (position 0). A trade opens on a row whose position is non-zero and
    differs from the previous row's position (a missing previous row counts as
    flat; a direct flip closes one trade and opens another). It closes on the
    next row whose position differs. PnL is the sum of the daily pnl of the rows
    from the entry row up to and including the exit row. A trade still open at
    the end of the data is closed at the last row. Columns: entry_date,
    exit_date, side ('Long'/'Short' spread), days_held (calendar), pnl, exit_reason
    ('Signal' for a normal exit, 'End of data' for a trade closed only because the
    data ended; labelling only, it changes no trade or result).
    """
    log = _pair_log(res, pair)
    cols = ["entry_date", "exit_date", "side", "days_held", "pnl", "exit_reason"]
    trips, cur = [], None
    for _, r in log.iterrows():
        pos = int(r["position"])
        if cur is not None and pos != cur["pos"]:
            cur["pnl"] += r["pnl"]
            trips.append((cur["entry"], r["date"], cur["pos"], cur["pnl"], "Signal"))
            cur = None
            if pos != 0:
                cur = {"entry": r["date"], "pos": pos, "pnl": 0.0}
            continue
        if cur is None:
            if pos != 0:
                cur = {"entry": r["date"], "pos": pos, "pnl": r["pnl"]}
            continue
        cur["pnl"] += r["pnl"]
    if cur is not None:
        trips.append((cur["entry"], log["date"].iloc[-1], cur["pos"], cur["pnl"], "End of data"))
    df = pd.DataFrame(
        [{"entry_date": e, "exit_date": x, "side": "Long" if p > 0 else "Short",
          "days_held": (x - e).days, "pnl": v, "exit_reason": why} for e, x, p, v, why in trips], columns=cols)
    return df


def pair_stats(res: PipelineResults, pair: str) -> Dict[str, float]:
    f = res.funnel
    row = f[(f["pair"] == pair) & (f["step"] == "passed_all_filters")]
    hl = float(row["half_life"].iloc[0]) if len(row) else float("nan")
    hurst = float(row["hurst"].iloc[0]) if len(row) and "hurst" in row else float("nan")
    log = _pair_log(res, pair)
    summ = res.pair_summary.loc[pair] if pair in res.pair_summary.index else None
    return {
        "half_life": hl,
        "hurst": hurst,
        "num_trades": int(len(pair_trades_table(res, pair))),
        "active_days": int((log["position"] != 0).sum()),
        "total_pnl": float(summ["total_pnl"]) if summ is not None else float(log["pnl"].sum()),
    }


# ---------------------------------------------------------------- summary
def summary_metrics(res: PipelineResults) -> Dict[str, object]:
    m = res.metrics
    total = float(m["total_pnl"])
    cap = float(res.config.capital)
    return {
        "sharpe": float(m["sharpe"]),
        "max_drawdown_pct": float(m["max_drawdown_pct"]) * 100,
        "total_pnl": total,
        "total_return_pct": total / cap * 100,
        "capital": cap,
        "active_days": int(m["active_days"]),
        "n_pairs": len(res.passed_pairs),
        "oos_start": res.equity.index[0],
        "oos_end": res.equity.index[-1],
    }
