"""Strategy lab: tweak parameters, re-run the pipeline, compare against defaults."""
import dataclasses
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import streamlit as st  # noqa: E402

from app import charts  # noqa: E402
from app.data_access import (  # noqa: E402
    DataUnavailable, PipelineEmpty, get_config, get_results, get_use_demo, set_config, show_demo_toggle,
    show_unexpected_error,
)
from app.ui import ORANGE, TEAL, banner, fmt_money, fmt_pct  # noqa: E402
from config import StrategyConfig  # noqa: E402

DEFAULT = StrategyConfig.default()

# widget key -> (config field, default shown in widget)
_DEFAULTS = {
    "lab_entry_z": DEFAULT.entry_z,
    "lab_exit_z": DEFAULT.exit_z,
    "lab_stop_loss_z": DEFAULT.stop_loss_z_threshold,
    "lab_max_hurst": DEFAULT.max_hurst_exponent,
    "lab_min_hl": int(DEFAULT.min_half_life),
    "lab_max_hl": int(DEFAULT.max_half_life),
    "lab_pval": DEFAULT.pval_threshold,
    "lab_n_clusters": DEFAULT.n_clusters,
    "lab_pca": DEFAULT.pca_variance_threshold,
    "lab_commission": DEFAULT.commission_bps,
    "lab_risk_pct": round(DEFAULT.risk_per_trade * 100, 2),
}


def _init_widgets(cfg: StrategyConfig) -> None:
    vals = {
        "lab_entry_z": cfg.entry_z, "lab_exit_z": cfg.exit_z, "lab_stop_loss_z": cfg.stop_loss_z_threshold,
        "lab_max_hurst": cfg.max_hurst_exponent, "lab_min_hl": int(cfg.min_half_life),
        "lab_max_hl": int(cfg.max_half_life), "lab_pval": cfg.pval_threshold,
        "lab_n_clusters": cfg.n_clusters, "lab_pca": cfg.pca_variance_threshold,
        "lab_commission": cfg.commission_bps, "lab_risk_pct": round(cfg.risk_per_trade * 100, 2),
    }
    for k, v in vals.items():
        st.session_state.setdefault(k, v)


def _reset() -> None:
    for k, v in _DEFAULTS.items():
        st.session_state[k] = v
    set_config(StrategyConfig.default())
    st.session_state["lab_reset"] = True


def _config_from_state() -> StrategyConfig:
    s = st.session_state
    return dataclasses.replace(
        get_config(),
        entry_z=float(s["lab_entry_z"]), exit_z=float(s["lab_exit_z"]),
        stop_loss_z_threshold=float(s["lab_stop_loss_z"]),
        max_hurst_exponent=float(s["lab_max_hurst"]),
        min_half_life=float(s["lab_min_hl"]), max_half_life=float(s["lab_max_hl"]),
        pval_threshold=float(s["lab_pval"]),
        n_clusters=int(s["lab_n_clusters"]), pca_variance_threshold=float(s["lab_pca"]),
        commission_bps=float(s["lab_commission"]),
        risk_per_trade=round(float(s["lab_risk_pct"]) / 100.0, 6),
    )


def _validate(s) -> list:
    errors = []
    if s["lab_exit_z"] >= s["lab_entry_z"]:
        errors.append("Exit z-score must be below the entry z-score; otherwise trades would close the moment they open.")
    if s["lab_min_hl"] >= s["lab_max_hl"]:
        errors.append("Minimum half-life must be below the maximum half-life.")
    if s["lab_stop_loss_z"] <= s["lab_entry_z"]:
        errors.append("Stop-loss z-score must be above the entry z-score.")
    return errors


def _run(cfg: StrategyConfig):
    use_demo = get_use_demo()
    bar = st.progress(0.0, text="Starting")
    with st.status("Running the pipeline. The first run can take around 30 seconds.", expanded=True) as status:
        try:
            st.write("Baseline (default settings)")
            bar.progress(0.1, text="Baseline")
            base = get_results(DEFAULT, use_demo)
            st.write("Your settings")
            bar.progress(0.55, text="Your settings")
            res = get_results(cfg, use_demo)
        except DataUnavailable as exc:
            status.update(label="Price data unavailable", state="error")
            bar.empty()
            st.error(str(exc))
            if show_demo_toggle():
                st.info("Switch on 'Use synthetic demo data' in the sidebar to explore the app offline.")
            return None
        except PipelineEmpty as exc:
            status.update(label="No tradable pairs at these settings", state="error")
            bar.empty()
            st.warning(str(exc))
            return None
        except Exception as exc:  # noqa: BLE001
            status.update(label="Unexpected error", state="error")
            bar.empty()
            show_unexpected_error(exc)
            return None
        bar.progress(1.0, text="Done")
        status.update(label="Run complete", state="complete", expanded=False)
    bar.empty()
    return base, res


def comparison_table(a, b) -> pd.DataFrame:
    ma, mb = charts.summary_metrics(a), charts.summary_metrics(b)
    spec = [
        ("Sharpe ratio", "sharpe", lambda v: f"{v:.2f}", lambda d: f"{d:+.2f}"),
        ("Max drawdown", "max_drawdown_pct", lambda v: fmt_pct(v, 2, True), lambda d: f"{d:+.2f} pp"),
        ("Total P&L", "total_pnl", lambda v: fmt_money(v), lambda d: ("+" if d >= 0 else "") + fmt_money(d)),
        ("Total return", "total_return_pct", lambda v: fmt_pct(v, 2, True), lambda d: f"{d:+.2f} pp"),
        ("Pairs traded", "n_pairs", lambda v: f"{int(v)}", lambda d: f"{int(d):+d}"),
        ("Active days", "active_days", lambda v: f"{int(v)}", lambda d: f"{int(d):+d}"),
    ]
    rows = [{"Metric": n, "A: defaults": f(ma[k]), "B: your settings": f(mb[k]), "Delta (B - A)": d(mb[k] - ma[k])}
            for n, k, f, d in spec]
    return pd.DataFrame(rows)


def equity_overlay_fig(a, b) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=a.equity.index, y=a.equity.values, name="A: defaults", line=dict(color=TEAL, width=2)))
    fig.add_trace(go.Scatter(x=b.equity.index, y=b.equity.values, name="B: your settings",
                             line=dict(color=ORANGE, width=2)))
    fig.update_layout(height=320, margin=dict(l=60, r=10, t=60, b=40), paper_bgcolor="white", plot_bgcolor="white",
                      yaxis_title="Portfolio value ($)", legend=dict(orientation="h", y=1.0, x=1.0, xanchor="right", yanchor="bottom"),
                      title=dict(text="Equity curve: A vs B", font=dict(size=14)))
    fig.update_yaxes(gridcolor="#E5E7EB")
    return fig


# ------------------------------------------------------------------ page
st.title("Strategy lab")
st.caption(
    "Change the settings, then press Run. The first run takes a while (the whole pipeline is re-computed, "
    "about 30 seconds); running the same settings again is instant because results are cached."
)
_init_widgets(get_config())

with st.form("lab_form"):
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Signal**")
        st.slider("Entry threshold (z-score)", 1.0, 3.0, step=0.1, key="lab_entry_z",
                  help="entry_z: open a trade when the spread is this many standard deviations from its mean.")
        st.slider("Exit threshold (z-score)", 0.0, 1.5, step=0.1, key="lab_exit_z",
                  help="exit_z: close the trade once the spread returns within this distance. Must be below entry.")
        st.slider("Stop-loss (z-score)", 3.0, 6.0, step=0.5, key="lab_stop_loss_z",
                  help="stop_loss_z_threshold: cut the trade if the spread widens this far instead.")
        st.markdown("**Universe and clustering**")
        st.slider("Number of clusters", 3, 10, key="lab_n_clusters",
                  help="n_clusters: how many K-Means groups the stocks are split into.")
        st.slider("PCA variance kept", 0.80, 0.99, step=0.01, key="lab_pca",
                  help="pca_variance_threshold: share of return variance retained before clustering.")
    with c2:
        st.markdown("**Pair filters**")
        st.slider("Maximum Hurst exponent", 0.30, 0.60, step=0.01, key="lab_max_hurst",
                  help="max_hurst_exponent: lower values demand more mean-reverting pairs.")
        st.slider("Minimum half-life (days)", 5, 60, key="lab_min_hl",
                  help="min_half_life: ignore spreads that revert faster than this.")
        st.slider("Maximum half-life (days)", 100, 400, step=10, key="lab_max_hl",
                  help="max_half_life: ignore spreads that revert slower than this.")
        st.slider("Cointegration p-value limit", 0.01, 0.10, step=0.01, key="lab_pval",
                  help="pval_threshold: smaller is stricter.")
        st.markdown("**Costs and risk**")
        st.slider("Commission (basis points)", 0.0, 5.0, step=0.5, key="lab_commission",
                  help="commission_bps: cost per trade side; 1 bp = 0.01%.")
        st.slider("Risk per trade (% of capital)", 0.5, 3.0, step=0.25, key="lab_risk_pct",
                  help="risk_per_trade: stored as a fraction, e.g. 1.0% is 0.01.")
    b1, b2, _ = st.columns([1, 1, 3])
    run = b1.form_submit_button("Run with these settings", type="primary")
    b2.form_submit_button("Reset to defaults", on_click=_reset)

if st.session_state.pop("lab_reset", False):
    st.info("Settings reset to defaults. Press Run to apply them.")

if run:
    errs = _validate(st.session_state)
    if errs:
        for e in errs:
            st.error(e)
    else:
        cfg = _config_from_state()
        out = _run(cfg)
        if out is not None:
            set_config(cfg)
            st.session_state["lab_baseline"], st.session_state["lab_latest"] = out
            st.session_state["lab_source"] = get_use_demo()

# Discard results computed on a different data source (real vs demo).
if st.session_state.get("lab_source") != get_use_demo():
    for _k in ("lab_baseline", "lab_latest", "lab_source"):
        st.session_state.pop(_k, None)

base = st.session_state.get("lab_baseline")
latest = st.session_state.get("lab_latest")
if base is None or latest is None:
    st.info("No run yet. Press 'Run with these settings' to compute the baseline (defaults) and your variant side by side.")
else:
    st.subheader("A: defaults vs B: your settings")
    if latest.config == base.config:
        banner("Your settings equal the defaults, so A and B are identical.", "info")
    st.dataframe(comparison_table(base, latest), hide_index=True, width="stretch")
    st.plotly_chart(equity_overlay_fig(base, latest), width="stretch", theme=None)
