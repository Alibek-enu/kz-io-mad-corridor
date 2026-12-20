"""Extended Monte Carlo study requested in the first review round (Forecasting, R1).

Out-of-sample accuracy of every candidate, of the adaptive rolling selector and of
equal-weight forecast combinations on simulated annual series of several lengths
and data-generating processes (DGPs). It reuses the forecasting functions of
mdpi_7sector_reviewer_ready_analysis-00.py: the same models, the same nested
tuning, the same honest inner score and the same bandwidth grid. Every series is
forecast one step ahead from origin 10 onward (first 9 observations = initial
training, as in the 9-8-7 protocol), so a series of length T gives T - 9 forecasts.

DGPs (log level z_t, observed y_t = exp(z_t); mu, sigma and phi are calibrated
to the 14 observed USD series, see mc_dgp_design.csv):
  rw        random walk with drift          z_t = z_{t-1} + mu + sigma e_t
  rw_shocks as rw plus negative valuation shocks at the positions of 1999, 2009,
            2015 and 2016 and a partial rebound in 2017 (as in mc_selector_bias-00.py)
  ts_ar1    trend-stationary, mean-reverting deviations around a linear trend
            z_t = a + mu t + u_t,  u_t = phi u_{t-1} + sigma e_t
  ar1_level mean-reverting level without trend
            z_t = a + u_t,          u_t = phi u_{t-1} + sigma e_t
  rw_break  random walk whose drift falls from mu to -mu/2 and whose level drops
            by 0.30 at t = round(0.6 T)
Lengths T = 24, 40, 60. Seeds: 7000 + 100000*dgp_index + 1000*length_index + rep.

Outputs: mc_dgp_accuracy.csv (summary), mc_dgp_selection.csv, mc_dgp_design.csv and
mc_dgp_replications.csv (per-replication RMSE and MASE of every method).
Usage: python mc_dgp_extension-00.py [--reps 500] [--workers 2] [--output-dir ...]
"""
from __future__ import annotations

import argparse
import importlib.util
import sys
import warnings
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("analysis", HERE / "mdpi_7sector_reviewer_ready_analysis-00.py")
A = importlib.util.module_from_spec(spec)
sys.modules["analysis"] = A
spec.loader.exec_module(A)

DGPS = ("rw", "rw_shocks", "ts_ar1", "ar1_level", "rw_break")
LENGTHS = (24, 40, 60)
SHOCKS = {4: -0.25, 14: -0.35, 20: -0.25, 21: -0.30, 22: 0.20}
PARAMS: dict = {}


def calibrate(panel: pd.DataFrame) -> dict:
    """Median drift and volatility of log growth; median AR(1) of log deviations from a linear trend."""
    mus, sigmas, phis = [], [], []
    for sector in A.SECTOR_ORDER:
        frame = panel[panel["Sector_Code"] == sector].sort_values("Year")
        for column in A.VALUE_COLUMNS:
            z = np.log(frame[column].to_numpy(float))
            d = np.diff(z)
            mus.append(d.mean()); sigmas.append(d.std(ddof=1))
            t = np.arange(z.size)
            resid = z - np.polyval(np.polyfit(t, z, 1), t)
            phis.append(np.corrcoef(resid[:-1], resid[1:])[0, 1])
    return {"mu": float(np.median(mus)), "sigma": float(np.median(sigmas)), "phi": float(np.median(phis))}


def simulate(rng, dgp: str, T: int, p: dict) -> np.ndarray:
    mu, sigma, phi = p["mu"], p["sigma"], p["phi"]
    e = rng.standard_normal(T)
    a = np.log(rng.uniform(1.0, 6.0))
    z = np.empty(T)
    if dgp in ("rw", "rw_shocks", "rw_break"):
        tb = int(round(0.6 * T))
        z[0] = a
        for t in range(1, T):
            drift = mu if (dgp != "rw_break" or t < tb) else -mu / 2
            z[t] = z[t - 1] + drift + sigma * e[t]
            if dgp == "rw_shocks" and t in SHOCKS:
                z[t] += SHOCKS[t]
            if dgp == "rw_break" and t == tb:
                z[t] -= 0.30
    else:
        u = np.empty(T)
        u[0] = sigma / np.sqrt(1 - phi ** 2) * e[0]
        for t in range(1, T):
            u[t] = phi * u[t - 1] + sigma * e[t]
        trend = mu * np.arange(T) if dgp == "ts_ar1" else 0.0
        z = a + trend + u
    return np.exp(z)


def combinations(roll) -> dict:
    scores = np.column_stack([roll.inner_scores[m] for m in A.MODEL_ORDER])
    preds = np.column_stack([roll.predictions[m] for m in A.MODEL_ORDER])
    out = {}
    for label, k in (("Combination: top-3", 3), ("Combination: all 10", len(A.MODEL_ORDER))):
        order = np.argsort(scores, axis=1, kind="stable")[:, :k]
        out[label] = np.take_along_axis(preds, order, axis=1).mean(axis=1)
    return out


def one(args):
    dgp, T, rep = args
    warnings.filterwarnings("ignore")
    seed = 7000 + 100000 * DGPS.index(dgp) + 1000 * LENGTHS.index(T) + rep
    y = simulate(np.random.default_rng(seed), dgp, T, PARAMS)
    years = np.arange(1995, 1995 + T)
    roll = A.rolling_origin_predictions(years, y)
    preds = dict(roll.predictions)
    preds[A.ADAPTIVE_METHOD] = roll.adaptive_predictions
    preds.update(combinations(roll))
    rows = []
    for method, pred in preds.items():
        m = A.regression_metrics(roll.actual, pred, roll.mase_scales, roll.rmsse_scales)
        rows.append({"DGP": dgp, "T": T, "Rep": rep, "Method": method, "RMSE": m["RMSE"], "MASE": m["MASE"]})
    chosen = np.asarray(roll.selected_models, dtype=object)
    sel = {"DGP": dgp, "T": T, "Rep": rep,
           "Switch_rate": float(np.mean(chosen[1:] != chosen[:-1])),
           "Baseline_share": float(np.isin(chosen, ["Naive", "Drift"]).mean()),
           "LWLR_share": float(np.isin(chosen, ["Gaussian LWLR", "Exponential LWLR"]).mean())}
    return rows, sel


def init(params):
    PARAMS.update(params)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=500)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--output-dir", type=Path, default=HERE / "outputs-00_revision-R1" / "simulation")
    args = ap.parse_args()
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    panel = A.load_and_validate_panel(HERE / "prepared_7sector_buy_sell_panel.xlsx", A.SHEET_NAME)
    params = calibrate(panel)
    jobs = [(d, T, r) for d in DGPS for T in LENGTHS for r in range(args.reps)]
    with Pool(args.workers, initializer=init, initargs=(params,)) as pool:
        results = pool.map(one, jobs, chunksize=8)
    acc = pd.DataFrame([row for rows, _ in results for row in rows])
    sel = pd.DataFrame([s for _, s in results])
    acc.to_csv(out / "mc_dgp_replications.csv", index=False, encoding="utf-8-sig")
    key = ["DGP", "T", "Rep"]
    naive = acc[acc.Method == "Naive"].set_index(key)["RMSE"]
    acc["Rel_RMSE"] = acc["RMSE"] / acc.set_index(key).index.map(naive).to_numpy()
    acc["Rank_RMSE"] = acc.groupby(key)["RMSE"].rank()
    acc["Rank_MASE"] = acc.groupby(key)["MASE"].rank()
    summary = (acc.groupby(["DGP", "T", "Method"])
               .agg(Mean_rel_RMSE=("Rel_RMSE", "mean"), Median_rel_RMSE=("Rel_RMSE", "median"),
                    Share_beats_Naive=("Rel_RMSE", lambda r: float((r < 1).mean())),
                    Mean_MASE=("MASE", "mean"), Mean_rank_RMSE=("Rank_RMSE", "mean"),
                    Mean_rank_MASE=("Rank_MASE", "mean"))
               .reset_index().sort_values(["DGP", "T", "Mean_rank_MASE"]))
    sel_sum = sel.groupby(["DGP", "T"]).mean(numeric_only=True).drop(columns="Rep").reset_index()
    design = pd.DataFrame([
        ("Replications per DGP and length", args.reps),
        ("Lengths T", ", ".join(map(str, LENGTHS))),
        ("Initial training (observations)", A.INITIAL_TRAIN_YEARS),
        ("Drift mu (log), median of 14 series", params["mu"]),
        ("Volatility sigma (log), median of 14 series", params["sigma"]),
        ("AR(1) phi of log deviations from a linear trend, median of 14 series", params["phi"]),
        ("Break (rw_break)", "drift mu -> -mu/2 and level -0.30 at t = round(0.6 T)"),
        ("Shocks (rw_shocks)", "; ".join(f"{1995 + k}: {v:+.2f}" for k, v in SHOCKS.items())),
        ("Bandwidth grid", f"{A.BANDWIDTH_GRID[0]:.2f}-{A.BANDWIDTH_GRID[-1]:.2f} ({len(A.BANDWIDTH_GRID)})"),
        ("Seeds", "7000 + 100000*dgp_index + 1000*length_index + replication"),
    ], columns=["Parameter", "Value"])
    summary.to_csv(out / "mc_dgp_accuracy.csv", index=False, encoding="utf-8-sig")
    sel_sum.to_csv(out / "mc_dgp_selection.csv", index=False, encoding="utf-8-sig")
    design.to_csv(out / "mc_dgp_design.csv", index=False, encoding="utf-8-sig")
    print(design.to_string(index=False))
    with pd.option_context("display.width", 220, "display.max_rows", 500):
        print(summary.round(3).to_string(index=False)); print(sel_sum.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
