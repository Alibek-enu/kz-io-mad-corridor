"""Additional analyses requested in the first review round (Forecasting, R1).

Reuses every model, protocol constant and corridor rule of
mdpi_7sector_reviewer_ready_analysis-00.py (9-8-7 protocol) and writes CSV tables:

  fx_rates.csv                    World Bank PA.NUS.FCRF, KZT per USD, period average
  currency_rank_summary.csv       mean ranks (RMSE/MASE/RMSSE) in USD and in nominal KZT
  currency_friedman.csv           Friedman tests in USD and in nominal KZT
  currency_corridor_lambda.csv    corridor coverage, width and Below/Near/Above, USD vs KZT
  currency_direction_tests.csv    exact sign tests (pooled, year blocks, series), USD vs KZT
  currency_year_counts.csv        Below/Near/Above per diagnostic year, USD vs KZT
  decomposition_2015.csv          dln(USD) = dln(KZT) - dln(KZT per USD), 2015 vs 2014
  selector_stability.csv          switching frequency of the adaptive selector per series
  selector_switch_errors.csv      scaled errors in switch and non-switch years
  combination_metrics.csv         per-series accuracy of selection vs forecast combinations
  combination_ranks.csv           mean ranks and wins of the comparison set
  combination_wilcoxon.csv        Wilcoxon signed-rank tests (Holm) and rank-biserial r
  corridor_window_comparison.csv  expanding (primary) vs fixed-length trailing windows
                                  (one-sided Hampel-type rule), fixed diagnostic years
  corridor_equal_width.csv        sequential vs static corridor at equal mean width
  kmeans_k2_centres.csv           k = 2 cluster centres and counts (diagnostic period)
  bandwidth_floor.csv             numerical behaviour of LWLR below the 0.5 bandwidth floor
  mad_fallback_count.csv          how often the MAD = 0 fallback was triggered

Usage: python revision_r1_analyses-00.py [--output-dir outputs-00_revision-R1]
"""
from __future__ import annotations

import argparse
import importlib.util
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("analysis", HERE / "mdpi_7sector_reviewer_ready_analysis-00.py")
A = importlib.util.module_from_spec(spec)
sys.modules["analysis"] = A
spec.loader.exec_module(A)

# World Bank, World Development Indicators, PA.NUS.FCRF "Official exchange rate
# (LCU per US$, period average)", Kazakhstan, last updated 2026-11-11.
KZT_PER_USD = {
    1995: 60.95, 1996: 67.3033333333333, 1997: 75.4375, 1998: 78.3033333333333,
    1999: 119.523333333333, 2000: 142.133333333333, 2001: 146.735833333333,
    2002: 153.279166666666, 2003: 149.575833333333, 2004: 136.035, 2005: 132.88,
    2006: 126.089430555555, 2007: 122.554166666666, 2008: 120.299166666666,
    2009: 147.496666666666, 2010: 147.355, 2011: 146.620833333333, 2012: 149.1125,
    2013: 152.129166666666, 2014: 179.191666666666, 2015: 221.728333333333,
    2016: 342.16, 2017: 326.001022727272, 2018: 344.705833333333,
}
COMBINATIONS = ("Combination: top-3", "Combination: top-5", "Combination: all 10")
COMPARISON_SET = ["Naive", "Drift", "ETS", A.ADAPTIVE_METHOD, *COMBINATIONS]
METRICS = ("RMSE", "MASE", "RMSSE")


def kzt_panel(panel: pd.DataFrame) -> pd.DataFrame:
    """Nominal KZT (trillion) = USD bn x annual average KZT/USD / 1000.

    Column names are kept so that the analysis code can be reused unchanged;
    only the unit differs (trillion tenge instead of billion US dollars).
    """
    out = panel.copy()
    rate = out["Year"].map(KZT_PER_USD).astype(float)
    for column in A.VALUE_COLUMNS:
        out[column] = out[column] * rate / 1000.0
    return out


def mean_ranks(metrics_df: pd.DataFrame, methods: list[str]) -> pd.DataFrame:
    rows = []
    frame = metrics_df[metrics_df["Model"].isin(methods)]
    for metric in METRICS:
        pivot = frame.pivot(index="Series", columns="Model", values=metric)[methods]
        ranks = pivot.rank(axis=1, method="average")
        wins = (pivot.eq(pivot.min(axis=1), axis=0)).sum()
        for method in methods:
            rows.append({"Metric": metric, "Method": method,
                         "Mean_rank": float(ranks[method].mean()),
                         "Median_value": float(pivot[method].median()),
                         "Series_wins": int(wins[method])})
    return pd.DataFrame(rows)


def friedman(metrics_df: pd.DataFrame, methods: list[str]) -> pd.DataFrame:
    rows = []
    frame = metrics_df[metrics_df["Model"].isin(methods)]
    for metric in METRICS:
        pivot = frame.pivot(index="Series", columns="Model", values=metric)[methods]
        stat, p = friedmanchisquare(*[pivot[m].to_numpy() for m in methods])
        n, k = pivot.shape
        rows.append({"Metric": metric, "N_series": n, "k_methods": k, "Chi2_F": float(stat),
                     "p_value": float(p), "Kendall_W": float(stat / (n * (k - 1)))})
    return pd.DataFrame(rows)


def run(panel: pd.DataFrame):
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    return A.analyze_panel(panel)


def combination_predictions(rolling) -> dict[str, np.ndarray]:
    """Equal-weight combinations of candidates ranked by the honest inner RMSE."""
    size = rolling.actual.size
    scores = np.column_stack([rolling.inner_scores[m] for m in A.MODEL_ORDER])
    preds = np.column_stack([rolling.predictions[m] for m in A.MODEL_ORDER])
    out = {}
    for label, k in (("Combination: top-3", 3), ("Combination: top-5", 5), ("Combination: all 10", len(A.MODEL_ORDER))):
        values = np.empty(size)
        for i in range(size):
            order = np.argsort(scores[i], kind="stable")[:k]
            values[i] = float(np.mean(preds[i, order]))
        out[label] = values
    return out


def selection_and_combination(series_results: dict):
    stab_rows, switch_rows, metric_rows = [], [], []
    for series, result in series_results.items():
        rolling = result["rolling"]
        chosen = np.asarray(rolling.selected_models, dtype=object)
        switches = np.r_[False, chosen[1:] != chosen[:-1]]
        scaled = np.abs(rolling.actual - rolling.adaptive_predictions) / rolling.mase_scales
        values, counts = np.unique(chosen, return_counts=True)
        stab_rows.append({"Series": series, "Origins": chosen.size,
                          "Switches": int(switches.sum()),
                          "Switch_rate": float(switches[1:].mean()),
                          "Distinct_models": int(values.size),
                          "Modal_model": str(values[np.argmax(counts)]),
                          "Modal_share": float(counts.max() / chosen.size)})
        for i in range(1, chosen.size):
            switch_rows.append({"Series": series, "Year": int(rolling.years[i]),
                                "Switch": bool(switches[i]), "Scaled_abs_error": float(scaled[i])})
        preds = {m: rolling.predictions[m] for m in ("Naive", "Drift", "ETS")}
        preds[A.ADAPTIVE_METHOD] = rolling.adaptive_predictions
        preds.update(combination_predictions(rolling))
        for method, pred in preds.items():
            metric_rows.append({"Series": series, "Model": method,
                                **A.regression_metrics(rolling.actual, pred, rolling.mase_scales, rolling.rmsse_scales)})
    stability = pd.DataFrame(stab_rows)
    switch = pd.DataFrame(switch_rows)
    switch_summary = (switch.groupby("Switch")["Scaled_abs_error"]
                      .agg(N="count", Mean="mean", Median="median").reset_index())
    metrics = pd.DataFrame(metric_rows)
    ranks = mean_ranks(metrics, COMPARISON_SET)
    tests = []
    for reference in ("Drift", A.ADAPTIVE_METHOD):
        for metric in METRICS:
            pivot = metrics.pivot(index="Series", columns="Model", values=metric)
            others = [m for m in COMPARISON_SET if m != reference]
            ps, rows = [], []
            for other in others:
                diff = (pivot[other] - pivot[reference]).to_numpy()
                stat, p = A._wilcoxon(diff)
                ps.append(p)
                rows.append({"Reference": reference, "Metric": metric, "Comparator": other,
                             "Median_difference": float(np.median(diff)),
                             "Comparator_better_in": int((diff < 0).sum()), "W": stat, "p_raw": p,
                             "r_rank_biserial": A._rank_biserial(diff)})
            for row, p_holm in zip(rows, A.holm_adjust(ps)):
                row["p_Holm"] = p_holm
                tests.append(row)
    return stability, switch_summary, metrics, ranks, pd.DataFrame(tests)


def corridor_table(residuals: np.ndarray, years: np.ndarray, multiplier: float, window: int | None,
                   start: int, static: bool = False, static_multiplier: float | None = None) -> list[dict]:
    """Classify diagnostic residuals (index >= start) with a one-sided corridor.

    window=None: expanding history (primary rule, Eq. 15); window=m: the last m
    residuals only (one-sided Hampel-type rule). static=True: centre and scale
    fixed at the calibration residuals (indices < start).
    """
    rows = []
    for i in range(start, residuals.size):
        if static:
            history = residuals[:start]
        elif window is None:
            history = residuals[:i]
        else:
            history = residuals[max(0, i - window):i]
        centre = float(np.median(history))
        sigma = A.MAD_SCALE * float(np.median(np.abs(history - centre)))
        if sigma <= np.finfo(float).eps:
            sigma = float(np.std(history, ddof=1)) if history.size > 1 else 0.0
        lam = static_multiplier if static_multiplier is not None else multiplier
        lo, hi = centre - lam * sigma, centre + lam * sigma
        e = residuals[i]
        rows.append({"Year": int(years[i]), "Lower": lo, "Upper": hi, "Width": hi - lo,
                     "Class": "Below trend" if e < lo else ("Above trend" if e > hi else "Near trend")})
    return rows


def summarise(rows: list[dict], label: dict) -> dict:
    frame = pd.DataFrame(rows)
    return {**label, "N": len(frame),
            "Coverage_percent": float((frame["Class"] == "Near trend").mean() * 100),
            "Mean_width": float(frame["Width"].mean()),
            "Below": int((frame["Class"] == "Below trend").sum()),
            "Near": int((frame["Class"] == "Near trend").sum()),
            "Above": int((frame["Class"] == "Above trend").sum())}


def corridor_comparisons(series_results: dict):
    start = A.MAD_CALIBRATION_FORECASTS
    window_rows, equal_rows = [], []
    for lam in (1.5, 3.0):
        for window in (None, 8, 6, 5, 4):
            rows = []
            for result in series_results.values():
                rows += corridor_table(result["adaptive_residuals"], result["rolling"].years, lam, window, start)
            name = "Expanding history (primary)" if window is None else f"Trailing window m = {window}"
            window_rows.append(summarise(rows, {"Rule": name, "Lambda": lam}))
    seq_all, stat_all, eq_all = [], [], []
    for result in series_results.values():
        resid, years = result["adaptive_residuals"], result["rolling"].years
        seq = corridor_table(resid, years, A.MAD_MULTIPLIER, None, start)
        stat = corridor_table(resid, years, A.MAD_MULTIPLIER, None, start, static=True)
        seq_width = float(np.mean([r["Width"] for r in seq]))
        stat_width = float(np.mean([r["Width"] for r in stat]))
        lam_equal = A.MAD_MULTIPLIER * seq_width / stat_width if stat_width > 0 else np.nan
        eq = corridor_table(resid, years, A.MAD_MULTIPLIER, None, start, static=True, static_multiplier=lam_equal)
        seq_all += seq; stat_all += stat; eq_all += eq
    equal_rows.append(summarise(seq_all, {"Corridor": "Sequential, lambda = 1.5 (primary)"}))
    equal_rows.append(summarise(stat_all, {"Corridor": "Static calibration, lambda = 1.5"}))
    equal_rows.append(summarise(eq_all, {"Corridor": "Static calibration, lambda matched to the sequential mean width of each series"}))
    return pd.DataFrame(window_rows), pd.DataFrame(equal_rows)


def corridor_lambda(series_results: dict, currency: str) -> pd.DataFrame:
    _, summary = A.mad_lambda_sensitivity(series_results)
    summary.insert(0, "Currency", currency)
    return summary


def year_counts(series_results: dict, currency: str) -> pd.DataFrame:
    rows = []
    for series, result in series_results.items():
        table = result["mad_table"]
        for year, cls in zip(result["rolling"].years, table["Direction_Class"]):
            if cls != "Calibration":
                rows.append({"Year": int(year), "Class": cls, "Series": series})
    frame = pd.DataFrame(rows)
    out = frame.groupby(["Year", "Class"]).size().unstack(fill_value=0).reindex(
        columns=["Below trend", "Near trend", "Above trend"], fill_value=0).reset_index()
    out.insert(0, "Currency", currency)
    return out


def decomposition_2015(panel: pd.DataFrame, usd_res: dict, kzt_res: dict) -> pd.DataFrame:
    fx = np.log(KZT_PER_USD[2015] / KZT_PER_USD[2014])
    rows = []
    for series in usd_res:
        sector, indicator = series.split("_")
        column = f"{indicator}_USD_bn"
        frame = panel[panel["Sector_Code"] == sector].set_index("Year")[column]
        d_usd = float(np.log(frame[2015] / frame[2014]))
        d_kzt = d_usd + fx
        classes = {}
        for label, res in (("USD", usd_res), ("KZT", kzt_res)):
            years = res[series]["rolling"].years
            idx = int(np.where(years == 2015)[0][0])
            classes[label] = str(res[series]["mad_table"]["Direction_Class"].iloc[idx])
        rows.append({"Series": series, "dln_USD": d_usd, "dln_KZT": d_kzt, "dln_KZT_per_USD": fx,
                     "Class_2015_USD": classes["USD"], "Class_2015_KZT": classes["KZT"]})
    return pd.DataFrame(rows)


def kmeans_k2(pooled: pd.DataFrame) -> pd.DataFrame:
    diag = pooled[pooled["Period"].eq("Diagnostic")]
    out = (diag.groupby("Data_Driven_k2_Regime")["Normalized_Absolute_Error"]
           .agg(N="count", Centre="mean", Min="min", Max="max").reset_index())
    return out.sort_values("Centre")


def bandwidth_floor() -> pd.DataFrame:
    """Relative weight of the second-nearest year and conditioning of X'WX (9-year window)."""
    rows = []
    x_train = np.arange(9, dtype=float)
    x0 = 9.0
    for h in (0.20, 0.25, 0.30, 0.40, 0.50, 0.75, 1.00):
        for kernel in ("Gaussian LWLR", "Exponential LWLR"):
            d = x_train - x0
            w = A.gaussian_kernel(d, h) if kernel == "Gaussian LWLR" else A.exponential_kernel(d, h)
            w = w / w.max()
            design = np.column_stack([np.ones(d.size), d])
            xtwx = design.T @ (design * w[:, None])
            rows.append({"Bandwidth": h, "Kernel": kernel,
                         "Relative_weight_second_nearest": float(np.sort(w)[-2]),
                         "Condition_number_XtWX": float(np.linalg.cond(xtwx)),
                         "Condition_number_with_ridge": float(np.linalg.cond(xtwx + 1e-10 * np.eye(2)))})
    return pd.DataFrame(rows)


def fallback_count(series_results: dict) -> pd.DataFrame:
    rows = []
    for series, result in series_results.items():
        table = result["mad_table"]
        evaluated = table["Direction_Class"] != "Calibration"
        rows.append({"Series": series,
                     "Evaluated": int(evaluated.sum()),
                     "MAD_zero_fallbacks": int((table.loc[evaluated, "MAD"] <= np.finfo(float).eps).sum())})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output-dir", type=Path, default=HERE / "outputs-00_revision-R1")
    args = ap.parse_args()
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)

    panel_usd = A.load_and_validate_panel(HERE / "prepared_7sector_buy_sell_panel.xlsx", A.SHEET_NAME)
    panel_kzt = kzt_panel(panel_usd)
    usd = run(panel_usd)
    kzt = run(panel_kzt)
    usd_metrics, usd_res, usd_pooled = usd[0], usd[7], usd[5]
    kzt_metrics, kzt_res = kzt[0], kzt[7]

    tables = {
        "fx_rates": pd.DataFrame({"Year": list(KZT_PER_USD), "KZT_per_USD": list(KZT_PER_USD.values())}),
        "currency_rank_summary": pd.concat([
            mean_ranks(usd_metrics, A.METHOD_ORDER).assign(Currency="USD"),
            mean_ranks(kzt_metrics, A.METHOD_ORDER).assign(Currency="KZT")]),
        "currency_friedman": pd.concat([
            friedman(usd_metrics, A.METHOD_ORDER).assign(Currency="USD"),
            friedman(kzt_metrics, A.METHOD_ORDER).assign(Currency="KZT")]),
        "currency_corridor_lambda": pd.concat([corridor_lambda(usd_res, "USD"), corridor_lambda(kzt_res, "KZT")]),
        "currency_direction_tests": pd.concat([
            A.direction_asymmetry_test(usd_res).assign(Currency="USD"),
            A.direction_asymmetry_test(kzt_res).assign(Currency="KZT")]),
        "currency_year_counts": pd.concat([year_counts(usd_res, "USD"), year_counts(kzt_res, "KZT")]),
        "decomposition_2015": decomposition_2015(panel_usd, usd_res, kzt_res),
        "kmeans_k2_centres": kmeans_k2(usd_pooled),
        "bandwidth_floor": bandwidth_floor(),
        "mad_fallback_count": fallback_count(usd_res),
    }
    stability, switch_summary, comb_metrics, comb_ranks, comb_tests = selection_and_combination(usd_res)
    tables.update({"selector_stability": stability, "selector_switch_errors": switch_summary,
                   "combination_metrics": comb_metrics, "combination_ranks": comb_ranks,
                   "combination_wilcoxon": comb_tests})
    window, equal = corridor_comparisons(usd_res)
    tables.update({"corridor_window_comparison": window, "corridor_equal_width": equal})
    kzt[2].to_csv(out / "kzt_year_level_results.csv", index=False, encoding="utf-8-sig")
    for name, table in tables.items():
        table.to_csv(out / f"{name}.csv", index=False, encoding="utf-8-sig")
    with pd.option_context("display.width", 220, "display.max_columns", 30, "display.max_rows", 400):
        for name, table in tables.items():
            if name in ("combination_metrics", "fx_rates"):
                continue
            print(f"\n== {name}"); print(table.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
