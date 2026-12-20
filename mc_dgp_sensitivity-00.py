"""Sensitivity of the extended Monte Carlo study to persistence (phi) and noise (sigma).

Requested in the first review round (Forecasting, R1, Reviewer 1, comment 4: "different autocorrelation,
noise"). Reuses simulate(), combinations() and the models of mc_dgp_extension-00.py; only phi and sigma are
varied, the drift mu stays at its calibrated value.

Grid:
  ts_ar1, ar1_level : phi in {0.3, 0.6, 0.9} x sigma in {0.10, 0.30} x T in {24, 40}
  rw                : sigma in {0.10, 0.30} x T in {24, 40} (phi does not enter a random walk)
Seeds: 9000 + 100000*setting_index + replication.

Outputs: mc_sens_accuracy.csv, mc_sens_selection.csv, mc_sens_design.csv, mc_sens_replications.csv
Usage: python mc_dgp_sensitivity-00.py [--reps 200] [--workers 2] [--output-dir ...]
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
spec = importlib.util.spec_from_file_location("mcext", HERE / "mc_dgp_extension-00.py")
E = importlib.util.module_from_spec(spec)
sys.modules["mcext"] = E
spec.loader.exec_module(E)
A = E.A

PHIS = (0.3, 0.6, 0.9)
SIGMAS = (0.10, 0.30)
LENGTHS = (24, 40)


def settings(mu: float) -> list[dict]:
    out = []
    for dgp in ("ts_ar1", "ar1_level"):
        for phi in PHIS:
            for sigma in SIGMAS:
                for T in LENGTHS:
                    out.append({"DGP": dgp, "phi": phi, "sigma": sigma, "T": T, "mu": mu})
    for sigma in SIGMAS:
        for T in LENGTHS:
            out.append({"DGP": "rw", "phi": np.nan, "sigma": sigma, "T": T, "mu": mu})
    return out


def one(args):
    k, s, rep = args
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(9000 + 100000 * k + rep)
    p = {"mu": s["mu"], "sigma": s["sigma"], "phi": 0.0 if np.isnan(s["phi"]) else s["phi"]}
    y = E.simulate(rng, s["DGP"], s["T"], p)
    years = np.arange(1995, 1995 + s["T"])
    roll = A.rolling_origin_predictions(years, y)
    preds = dict(roll.predictions)
    preds[A.ADAPTIVE_METHOD] = roll.adaptive_predictions
    preds.update(E.combinations(roll))
    tag = {"DGP": s["DGP"], "phi": s["phi"], "sigma": s["sigma"], "T": s["T"], "Rep": rep}
    rows = []
    for method, pred in preds.items():
        m = A.regression_metrics(roll.actual, pred, roll.mase_scales, roll.rmsse_scales)
        rows.append({**tag, "Method": method, "RMSE": m["RMSE"], "MASE": m["MASE"]})
    chosen = np.asarray(roll.selected_models, dtype=object)
    sel = {**tag, "Switch_rate": float(np.mean(chosen[1:] != chosen[:-1])),
           "Baseline_share": float(np.isin(chosen, ["Naive", "Drift"]).mean()),
           "LWLR_share": float(np.isin(chosen, ["Gaussian LWLR", "Exponential LWLR"]).mean())}
    return rows, sel


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=200)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--output-dir", type=Path, default=HERE / "outputs-00_revision-R1" / "simulation_sensitivity")
    args = ap.parse_args()
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    panel = A.load_and_validate_panel(HERE / "prepared_7sector_buy_sell_panel.xlsx", A.SHEET_NAME)
    mu = E.calibrate(panel)["mu"]
    grid = settings(mu)
    jobs = [(k, s, r) for k, s in enumerate(grid) for r in range(args.reps)]
    with Pool(args.workers) as pool:
        results = pool.map(one, jobs, chunksize=8)
    acc = pd.DataFrame([row for rows, _ in results for row in rows])
    sel = pd.DataFrame([s for _, s in results])
    acc.to_csv(out / "mc_sens_replications.csv", index=False, encoding="utf-8-sig")
    key = ["DGP", "phi", "sigma", "T", "Rep"]
    acc["phi_key"] = acc["phi"].fillna(-1)
    k2 = ["DGP", "phi_key", "sigma", "T", "Rep"]
    naive = acc[acc.Method == "Naive"].set_index(k2)["RMSE"]
    acc["Rel_RMSE"] = acc["RMSE"] / acc.set_index(k2).index.map(naive).to_numpy()
    acc["Rank_RMSE"] = acc.groupby(k2)["RMSE"].rank()
    acc["Rank_MASE"] = acc.groupby(k2)["MASE"].rank()
    g = ["DGP", "phi_key", "sigma", "T", "Method"]
    summary = (acc.groupby(g)
               .agg(Mean_rel_RMSE=("Rel_RMSE", "mean"), Share_beats_Naive=("Rel_RMSE", lambda r: float((r < 1).mean())),
                    Mean_MASE=("MASE", "mean"), Mean_rank_RMSE=("Rank_RMSE", "mean"), Mean_rank_MASE=("Rank_MASE", "mean"))
               .reset_index().rename(columns={"phi_key": "phi"}))
    summary["phi"] = summary["phi"].replace(-1, np.nan)
    summary = summary.sort_values(["DGP", "phi", "sigma", "T", "Mean_rank_MASE"])
    sel["phi_key"] = sel["phi"].fillna(-1)
    sel_sum = (sel.groupby(["DGP", "phi_key", "sigma", "T"])[["Switch_rate", "Baseline_share", "LWLR_share"]]
               .mean().reset_index().rename(columns={"phi_key": "phi"}))
    sel_sum["phi"] = sel_sum["phi"].replace(-1, np.nan)
    design = pd.DataFrame([("Replications per setting", args.reps), ("Settings", len(grid)),
                           ("phi grid", ", ".join(map(str, PHIS))), ("sigma grid", ", ".join(map(str, SIGMAS))),
                           ("Lengths T", ", ".join(map(str, LENGTHS))), ("Drift mu (log), calibrated", mu),
                           ("Seeds", "9000 + 100000*setting_index + replication")], columns=["Parameter", "Value"])
    summary.to_csv(out / "mc_sens_accuracy.csv", index=False, encoding="utf-8-sig")
    sel_sum.to_csv(out / "mc_sens_selection.csv", index=False, encoding="utf-8-sig")
    design.to_csv(out / "mc_sens_design.csv", index=False, encoding="utf-8-sig")
    print(design.to_string(index=False))
    best = summary.loc[summary.groupby(["DGP", "phi", "sigma", "T"], dropna=False).Mean_rank_MASE.idxmin()]
    print(best.to_string(index=False))


if __name__ == "__main__":
    main()
