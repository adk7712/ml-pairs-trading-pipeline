"""Compare the current pair-selection strategy against opt-in variants.

Usage (from the repo root):
    python scripts/compare_strategies.py --source sim  [--seeds 40 --bt-seeds 20 --workers 4]
    python scripts/compare_strategies.py --source demo
    python scripts/compare_strategies.py --source real      # needs data/prices_cache.parquet

Variants (all `dataclasses.replace` on StrategyConfig.default()):
    V0 baseline (current)    V1 static spread        V2 BH multiple testing   V3 Hurst<0.40
    V4 warm start            V5 static+BH            V6 static+Hurst0.40      V7 all combined

`sim`: ground-truth simulator (scripts/simulate_ground_truth.py). Selection-only metrics are
computed for many seeds (clusters and cointegration p-values are computed once per seed and
shared by all variants; the per-pair filters are the pipeline's own `_get_cluster_pairs`),
full backtests for fewer seeds through `run_pipeline`. Per-(variant, seed, regime) results are
cached as JSON so an interrupted run resumes.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")  # one BLAS thread per worker process

import argparse
import json
import sys
import time
import warnings
from dataclasses import replace
from multiprocessing import Pool
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
for _p in (ROOT, ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from clustering import cluster_assets  # noqa: E402
from config import StrategyConfig  # noqa: E402
from half_life import compute_half_life  # noqa: E402
from hurst import compute_hurst  # noqa: E402
from pair_selection import benjamini_hochberg, find_pairs_with_pvalues  # noqa: E402
from pipeline import _get_cluster_pairs, run_pipeline, static_residual_spread  # noqa: E402
from signals import compute_spread  # noqa: E402

BASE = StrategyConfig.default()
VARIANTS: Dict[str, Tuple[str, StrategyConfig]] = {
    "V0": ("baseline (current)", BASE),
    "V1": ("static spread", replace(BASE, selection_spread="static")),
    "V2": ("BH multiple testing", replace(BASE, multiple_testing="bh")),
    "V3": ("Hurst < 0.40", replace(BASE, max_hurst_exponent=0.40)),
    "V4": ("warm start", replace(BASE, warm_start=True)),
    "V5": ("static + BH", replace(BASE, selection_spread="static", multiple_testing="bh")),
    "V6": ("static + Hurst 0.40", replace(BASE, selection_spread="static", max_hurst_exponent=0.40)),
    "V7": ("all combined", replace(BASE, selection_spread="static", multiple_testing="bh",
                                   max_hurst_exponent=0.40, warm_start=True)),
}
REGIMES = ("stable", "breaking")
DEFAULT_CACHE = Path(__file__).resolve().parents[1] / ".cache" / "strategy_experiment"


def pair_name(p: Sequence[str]) -> str:
    return "-".join(sorted(p))


# ----------------------------------------------------------------------------- selection stage
def select_pairs_all_variants(closes: pd.DataFrame, variants: Sequence[str]) -> Tuple[Dict[str, List[Tuple[Tuple[str, str], Any]]], Dict[Any, List[str]], List[Tuple[Any, str, str, float]]]:
    """Selection stage of run_pipeline for several variants, sharing clustering and
    cointegration p-values (which do not depend on the switches being compared).
    Returns ({variant: passed_pairs}, clusters, [(cluster_id, a, b, pvalue)])."""
    cfg0 = VARIANTS[variants[0]][1]
    for v in variants:
        c = VARIANTS[v][1]
        assert (c.n_clusters, c.pca_variance_threshold, c.min_coint_obs, c.pval_threshold, c.in_sample_end) == \
               (cfg0.n_clusters, cfg0.pca_variance_threshold, cfg0.min_coint_obs, cfg0.pval_threshold, cfg0.in_sample_end)
    prices_in = closes.loc[:cfg0.in_sample_end]
    clusters = cluster_assets(prices_in, n_clusters=cfg0.n_clusters, pca_variance_threshold=cfg0.pca_variance_threshold)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        tested = {cid: find_pairs_with_pvalues(prices_in, cl, min_obs=cfg0.min_coint_obs) for cid, cl in clusters.items()}
    flat = [(cid, a, b, p) for cid, rows in tested.items() for a, b, p in rows]
    reject = benjamini_hochberg([r[3] for r in flat], cfg0.fdr_alpha)
    out: Dict[str, List] = {}
    for v in variants:
        cfg = VARIANTS[v][1]
        if cfg.multiple_testing == "bh":
            cands = {cid: [] for cid in clusters}
            for (cid, a, b, _), keep in zip(flat, benjamini_hochberg([r[3] for r in flat], cfg.fdr_alpha)):
                if keep:
                    cands[cid].append((a, b))
        else:
            cands = {cid: [(a, b) for a, b, p in rows if p < cfg.pval_threshold] for cid, rows in tested.items()}
        passed: List = []
        for cid, cl in clusters.items():
            passed.extend(_get_cluster_pairs(cid, cl, prices_in, [], cfg, candidate_pairs=cands[cid]))
        out[v] = passed
    return out, clusters, flat


def pair_diagnostics(closes: pd.DataFrame, flat: List[Tuple[Any, str, str, float]], truth: set) -> List[Dict[str, Any]]:
    """Half-life / Hurst of every within-cluster pair under the rolling and the static spread."""
    cfg = BASE
    prices_in = closes.loc[:cfg.in_sample_end]
    rows = []
    for cid, a, b, p in flat:
        y, x = prices_in[a], prices_in[b]
        beta = (y.rolling(cfg.rolling_beta).cov(x) / x.rolling(cfg.rolling_beta).var()).shift(1)
        sr = compute_spread(y, x, beta)
        ss = static_residual_spread(y, x)
        rows.append({
            "a": a, "b": b, "p": float(p), "truth": frozenset((a, b)) in truth,
            "hl_r": compute_half_life(sr), "hu_r": compute_hurst(sr),
            "hl_s": compute_half_life(ss), "hu_s": compute_hurst(ss),
        })
    return rows


def selection_metrics(selected: List[Tuple[Tuple[str, str], Any]], truth, in_sample_truth: set) -> Dict[str, Any]:
    names = [pair_name(p) for (p, _hl) in selected]
    sel = {frozenset(p) for (p, _hl) in selected}
    tp = len(sel & in_sample_truth)
    tp_broken = len(sel & set(getattr(truth, "broken", set())))
    n = len(sel)
    return {
        "n_selected": n, "tp": tp, "tp_broken": tp_broken, "n_truth": len(in_sample_truth),
        "precision": (tp / n) if n else None, "recall": tp / len(in_sample_truth) if in_sample_truth else None,
        "selected": sorted(names),
    }


def _cache_file(cache: Path, kind: str, variant: str, seed: int, regime: str) -> Path:
    return cache / f"{kind}_{variant}_s{seed}_{regime}.json"


def _jsonable(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    raise TypeError(type(o))


def _dump(path: Path, obj: Any) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, default=_jsonable))
    tmp.replace(path)


def task_selection(args) -> Tuple[str, int]:
    """One seed: simulate, run the shared selection for all variants, score both regimes."""
    seed, variants, n_assets, cache = args
    from simulate_ground_truth import simulate_market
    cache = Path(cache)
    needed = [(v, r) for v in variants for r in REGIMES if not _cache_file(cache, "sel", v, seed, r).exists()]
    diag_path = cache / f"diag_s{seed}.json"
    if not needed and diag_path.exists():
        return "sel", seed
    closes, _opens, truth = simulate_market(seed, "stable", n_assets)  # in-sample identical in both regimes
    selected, clusters, flat = select_pairs_all_variants(closes, list(variants))
    in_truth = set(truth)
    for r in REGIMES:
        _c, _o, truth_r = simulate_market(seed, r, n_assets) if r != "stable" else (None, None, truth)
        for v in variants:
            m = selection_metrics(selected[v], truth_r, in_truth)
            m["variant"], m["seed"], m["regime"] = v, seed, r
            _dump(_cache_file(cache, "sel", v, seed, r), m)
    co = sum(1 for p in in_truth if any(set(p) <= set(cl) for cl in clusters.values()))
    diag = {"seed": seed, "n_truth": len(in_truth), "n_truth_cocluster": co,
            "rows": [dict(r, truth=bool(r["truth"])) for r in pair_diagnostics(closes, flat, in_truth)]}
    _dump(diag_path, diag)
    return "sel", seed


def backtest_metrics(res) -> Dict[str, Any]:
    m = res.metrics
    return {
        "sharpe": float(m["sharpe"]), "return_pct": float(m["total_pnl"]) / res.config.capital * 100.0,
        "max_dd_pct": float(m["max_drawdown_pct"]) * 100.0, "active_days": int(m["active_days"]),
        "pairs_selected": len(res.passed_pairs), "pairs_traded": int(res.trade_log["pair"].nunique()),
        "no_trade": False,
    }


def run_variant(cfg: StrategyConfig, prices) -> Tuple[Dict[str, Any], Optional[Any]]:
    """Full pipeline run; RuntimeError (nothing selected / traded) is recorded as a flat result."""
    try:
        res = run_pipeline(cfg, prices=prices)
        return backtest_metrics(res), res
    except RuntimeError as exc:
        return {"sharpe": 0.0, "return_pct": 0.0, "max_dd_pct": 0.0, "active_days": 0, "pairs_selected": 0,
                "pairs_traded": 0, "no_trade": True, "note": str(exc)}, None


def task_backtest(args) -> Tuple[str, int]:
    variant, seed, regime, n_assets, cache = args
    from simulate_ground_truth import simulate_market
    cache = Path(cache)
    path = _cache_file(cache, "bt", variant, seed, regime)
    if path.exists():
        return "bt", seed
    closes, opens, truth = simulate_market(seed, regime, n_assets)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m, res = run_variant(VARIANTS[variant][1], (closes, opens))
    m.update(variant=variant, seed=seed, regime=regime, pnl_truth=0.0, pnl_other=0.0, pnl_broken=0.0)
    if res is not None:
        for pair, pnl in res.pair_summary["total_pnl"].items():
            key = frozenset(pair.split("-"))
            m["pnl_truth" if key in truth else "pnl_other"] += float(pnl)
            if key in truth.broken:
                m["pnl_broken"] += float(pnl)
    _dump(path, m)
    return "bt", seed


def _dispatch(task):
    kind = task[0]
    return task_selection(task[1]) if kind == "sel" else task_backtest(task[1])


def run_sim_experiment(seeds: int, bt_seeds: int, variants: Sequence[str], n_assets: int, cache: Path,
                       workers: int, progress_file: Optional[Path] = None) -> None:
    cache.mkdir(parents=True, exist_ok=True)
    tasks: List[Tuple[str, tuple]] = []
    for s in range(seeds):
        tasks.append(("sel", (s, tuple(variants), n_assets, str(cache))))
    for s in range(bt_seeds):
        for r in REGIMES:
            for v in variants:
                tasks.append(("bt", (v, s, r, n_assets, str(cache))))
    t0, total = time.time(), len(tasks)

    def log(done: int) -> None:
        msg = f"{done}/{total} tasks done, {time.time() - t0:.0f}s elapsed"
        if progress_file:
            progress_file.write_text(msg + "\n")
        print(msg, flush=True)

    if workers <= 1:
        for i, t in enumerate(tasks, 1):
            _dispatch(t)
            if i % 5 == 0 or i == total:
                log(i)
    else:
        with Pool(workers) as pool:
            for i, _ in enumerate(pool.imap_unordered(_dispatch, tasks, chunksize=1), 1):
                if i % 5 == 0 or i == total:
                    log(i)


# ----------------------------------------------------------------------------- aggregation
def _ms(x: Sequence[float], digits: int = 2) -> str:
    x = [v for v in x if v is not None and np.isfinite(v)]
    if not x:
        return "n/a"
    return f"{np.mean(x):.{digits}f} ± {np.std(x, ddof=1) if len(x) > 1 else 0.0:.{digits}f}"


def _load(cache: Path, kind: str, variant: str, seeds: Sequence[int], regime: str) -> List[Dict[str, Any]]:
    out = []
    for s in seeds:
        p = _cache_file(cache, kind, variant, s, regime)
        if p.exists():
            out.append(json.loads(p.read_text()))
    return out


def md_table(header: List[str], rows: List[List[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(lines)


def aggregate_selection(cache: Path, seeds: Sequence[int], variants: Sequence[str], regime: str) -> str:
    rows = []
    for v in variants:
        d = _load(cache, "sel", v, seeds, regime)
        if not d:
            continue
        n = [x["n_selected"] for x in d]
        tp = [x["tp"] for x in d]
        prec = [x["precision"] for x in d if x["precision"] is not None]
        rec = [x["recall"] for x in d if x["recall"] is not None]
        pooled = f"{sum(tp) / sum(n):.2f}" if sum(n) else "n/a"
        row = [f"{v} {VARIANTS[v][0]}", str(len(d)), _ms(n, 1), _ms(tp, 1), _ms(prec), pooled, _ms(rec),
               str(sum(1 for k in n if k == 0))]
        if regime == "breaking":
            row.append(_ms([x["tp_broken"] for x in d], 2))
        rows.append(row)
    header = ["variant", "seeds", "selected", "true pos.", "precision (mean over seeds with >=1 selected)",
              "precision (pooled)", "recall", "seeds with 0 selected"]
    if regime == "breaking":
        header.append("selected pairs that later break")
    return md_table(header, rows)


def aggregate_backtest(cache: Path, seeds: Sequence[int], variants: Sequence[str], regime: str) -> str:
    base = {x["seed"]: x for x in _load(cache, "bt", "V0", seeds, regime)}
    rows = []
    for v in variants:
        d = _load(cache, "bt", v, seeds, regime)
        if not d:
            continue
        diff = [x["sharpe"] - base[x["seed"]]["sharpe"] for x in d if x["seed"] in base]
        w = sum(1 for k in diff if k > 1e-9)
        l = sum(1 for k in diff if k < -1e-9)
        dret = [x["return_pct"] - base[x["seed"]]["return_pct"] for x in d if x["seed"] in base]

        def pm(a):
            return f"{np.mean(a):+.3f} ± {np.std(a, ddof=1) / np.sqrt(len(a)):.3f}" if len(a) > 1 else "n/a"
        rows.append([
            f"{v} {VARIANTS[v][0]}", str(len(d)), _ms([x["sharpe"] for x in d]),
            _ms([x["return_pct"] for x in d]), _ms([x["max_dd_pct"] for x in d]),
            _ms([x["pairs_selected"] for x in d], 1), _ms([x["pairs_traded"] for x in d], 1),
            _ms([x["active_days"] for x in d], 0), str(sum(1 for x in d if x["no_trade"])),
            "-" if v == "V0" else f"{w}/{len(diff) - w - l}/{l}",
            "-" if v == "V0" else pm(diff), "-" if v == "V0" else pm(dret),
        ])
    header = ["variant", "seeds", "Sharpe", "return % of capital", "max DD %", "pairs selected", "pairs traded",
              "active days", "runs with no trades", "Sharpe better/tied/worse than V0 (same seed)",
              "paired ΔSharpe vs V0 (mean ± s.e.)", "paired Δreturn % vs V0 (mean ± s.e.)"]
    return md_table(header, rows)


def aggregate_pnl_split(cache: Path, seeds: Sequence[int], variants: Sequence[str], regime: str) -> str:
    rows = []
    for v in variants:
        d = _load(cache, "bt", v, seeds, regime)
        if not d:
            continue
        rows.append([f"{v} {VARIANTS[v][0]}", _ms([x["pnl_truth"] for x in d], 0), _ms([x["pnl_other"] for x in d], 0)]
                    + ([_ms([x["pnl_broken"] for x in d], 0)] if regime == "breaking" else []))
    header = ["variant", "$ PnL from truly cointegrated pairs", "$ PnL from all other pairs"]
    if regime == "breaking":
        header.append("$ PnL from pairs that broke in 2021 (subset of first column)")
    return md_table(header, rows)


def _auc(pos_scores: List[float], neg_scores: List[float]) -> Optional[float]:
    """P(score_pos < score_neg) + 0.5 ties: probability a truth pair has a LOWER value than a non-truth pair."""
    if not pos_scores or not neg_scores:
        return None
    p, n = np.asarray(pos_scores), np.asarray(neg_scores)
    return float(((p[:, None] < n[None, :]).mean() + 0.5 * (p[:, None] == n[None, :]).mean()))


def aggregate_diagnostics(cache: Path, seeds: Sequence[int]) -> str:
    diags = [json.loads((cache / f"diag_s{s}.json").read_text())
             for s in seeds if (cache / f"diag_s{s}.json").exists()]
    if not diags:
        return "(no diagnostics)"
    rows = [r for d in diags for r in d["rows"]]
    n_truth_all = sum(d["n_truth"] for d in diags)
    n_truth_co = sum(d["n_truth_cocluster"] for d in diags)
    truth_rows = [r for r in rows if r["truth"]]
    other_rows = [r for r in rows if not r["truth"]]
    cfg = BASE
    out = [f"Seeds: {len(diags)}. Truly cointegrated pairs in total: {n_truth_all}; of these, {n_truth_co} "
           f"({n_truth_co / n_truth_all:.0%}) land in the same cluster (the pipeline only tests within-cluster pairs). "
           f"Within-cluster pairs tested: {len(truth_rows)} truth + {len(other_rows)} non-truth.", ""]

    def rate(rs, f):
        return f"{np.mean([f(r) for r in rs]):.0%}" if rs else "n/a"

    def hl_ok(r, k):
        h = r[f"hl_{k}"]
        return h is not None and cfg.min_half_life <= h <= cfg.max_half_life

    def hu_ok(r, k, thr):
        h = r[f"hu_{k}"]
        return h is not None and np.isfinite(h) and h < thr

    table = []
    for label, sub in (("all within-cluster pairs", None), ("only pairs with coint p < 0.05", lambda r: r["p"] < cfg.pval_threshold)):
        tr = [r for r in truth_rows if sub is None or sub(r)]
        ot = [r for r in other_rows if sub is None or sub(r)]
        for k, kname in (("r", "rolling spread (current)"), ("s", "static residual")):
            for fname, f in (
                ("coint p < 0.05", lambda r, k=k: r["p"] < cfg.pval_threshold),
                ("half-life in [20, 250]", lambda r, k=k: hl_ok(r, k)),
                ("Hurst < 0.45", lambda r, k=k: hu_ok(r, k, 0.45)),
                ("Hurst < 0.40", lambda r, k=k: hu_ok(r, k, 0.40)),
                ("HL and Hurst<0.45", lambda r, k=k: hl_ok(r, k) and hu_ok(r, k, 0.45)),
                ("HL and Hurst<0.40", lambda r, k=k: hl_ok(r, k) and hu_ok(r, k, 0.40)),
            ):
                if fname.startswith("coint") and k == "s":
                    continue
                table.append([label, kname if not fname.startswith("coint") else "(same for both)", fname,
                              f"{rate(tr, f)} (n={len(tr)})", f"{rate(ot, f)} (n={len(ot)})"])
    out.append(md_table(["population", "spread used for the filter", "filter", "passes: truly cointegrated", "passes: not cointegrated"], table))
    out.append("")
    auc_rows = []
    for k, kname in (("r", "rolling spread (current)"), ("s", "static residual")):
        for what in ("hu", "hl"):
            pos = [r[f"{what}_{k}"] for r in truth_rows if r[f"{what}_{k}"] is not None and np.isfinite(r[f"{what}_{k}"])]
            neg = [r[f"{what}_{k}"] for r in other_rows if r[f"{what}_{k}"] is not None and np.isfinite(r[f"{what}_{k}"])]
            a = _auc(pos, neg)
            med = (f"{np.median(pos):.2f} / {np.median(neg):.2f}" if pos and neg else "n/a")
            auc_rows.append([kname, "Hurst" if what == "hu" else "half-life", f"{a:.2f}" if a is not None else "n/a", med,
                             f"{len(pos)} / {len(neg)}"])
    out.append("Discrimination (probability that a random truly-cointegrated pair has a LOWER value than a random "
               "non-cointegrated pair; 0.5 = no information, 1.0 = perfect for Hurst; for half-life a perfect "
               "separator is not necessarily 'lower', so read it as a rank statistic only):\n")
    out.append(md_table(["spread", "statistic", "P(truth < non-truth)", "median truth / non-truth", "n truth / n non-truth"], auc_rows))
    return "\n".join(out)


def sim_report(cache: Path, seeds: int, bt_seeds: int, variants: Sequence[str]) -> str:
    sel_seeds, bt_list = list(range(seeds)), list(range(bt_seeds))
    parts = [f"# Simulation comparison (selection seeds: {seeds}, backtest seeds: {bt_seeds})\n"]
    for r in REGIMES:
        parts += [f"## Selection quality vs ground truth, regime '{r}'\n", aggregate_selection(cache, sel_seeds, variants, r), ""]
    for r in REGIMES:
        parts += [f"## Full backtest (out-of-sample 2021-2023), regime '{r}'\n", aggregate_backtest(cache, bt_list, variants, r), "",
                  f"PnL attribution, regime '{r}' (mean ± std over seeds)\n", aggregate_pnl_split(cache, bt_list, variants, r), ""]
    parts += ["## Do the current filters discriminate? (per-pair diagnostics, in-sample)\n", aggregate_diagnostics(cache, sel_seeds)]
    return "\n".join(parts)


# ----------------------------------------------------------------------------- demo / real
def single_data_report(prices, title: str, variants: Sequence[str]) -> Tuple[str, pd.DataFrame]:
    base_pairs: set = set()
    recs = []
    for v in variants:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m, res = run_variant(VARIANTS[v][1], prices)
        pairs = {pair_name(p) for p, _ in res.passed_pairs} if res is not None else set()
        if v == "V0":
            base_pairs = pairs
        recs.append({"variant": v, "description": VARIANTS[v][0], "pairs_selected": m["pairs_selected"],
                     "overlap_with_V0": len(pairs & base_pairs), "sharpe": m["sharpe"], "return_pct": m["return_pct"],
                     "max_dd_pct": m["max_dd_pct"], "active_days": m["active_days"], "pairs_traded": m["pairs_traded"],
                     "no_trade": m["no_trade"]})
    df = pd.DataFrame(recs)
    rows = [[f"{r.variant} {r.description}", str(r.pairs_selected), str(r.overlap_with_V0), f"{r.sharpe:.2f}",
             f"{r.return_pct:.2f}", f"{r.max_dd_pct:.2f}", str(r.active_days)] + (["(no trades)"] if r.no_trade else [""])
            for r in df.itertuples()]
    md = f"# {title}\n\n" + md_table(["variant", "pairs selected", "overlap with V0 pairs", "Sharpe", "return %", "max DD %", "active days", "note"], rows)
    return md, df


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", choices=["sim", "demo", "real"], required=True)
    ap.add_argument("--seeds", type=int, default=40, help="sim: seeds for selection-only metrics")
    ap.add_argument("--bt-seeds", type=int, default=20, help="sim: seeds for full backtests (per regime)")
    ap.add_argument("--n-assets", type=int, default=34)
    ap.add_argument("--variants", nargs="*", default=list(VARIANTS))
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 1)))
    ap.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE)
    ap.add_argument("--progress-file", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=None, help="markdown output path")
    a = ap.parse_args(argv)
    out_dir = ROOT / "reports"
    out_dir.mkdir(exist_ok=True)

    if a.source == "sim":
        a.cache_dir.mkdir(parents=True, exist_ok=True)
        prog = a.progress_file or (a.cache_dir / "progress.txt")
        run_sim_experiment(a.seeds, a.bt_seeds, a.variants, a.n_assets, a.cache_dir, a.workers, prog)
        md = sim_report(a.cache_dir, a.seeds, a.bt_seeds, a.variants)
        path = a.out or out_dir / "strategy_comparison_sim.md"
    elif a.source == "demo":
        from tests.synthetic_data import make_prices
        md, _ = single_data_report(make_prices(), "Strategy comparison on the synthetic demo data (tests.synthetic_data.make_prices)", a.variants)
        path = a.out or out_dir / "strategy_comparison_demo.md"
    else:
        from app import data_access
        if not data_access.cache_exists():
            print("No cached real prices found (data/prices_cache.parquet).\n"
                  "Build it with:  python scripts/build_price_cache.py")
            return 1
        closes, opens, label = data_access.get_prices(False)
        md, df = single_data_report((closes, opens), f"Strategy comparison on real prices ({label})", a.variants)
        path = a.out or out_dir / "strategy_comparison_real.md"
        df.to_csv(path.with_suffix(".csv"), index=False)
    path.write_text(md + "\n")
    print(md)
    print(f"\n(written to {path})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
