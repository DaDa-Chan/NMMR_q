"""
Regression limit of the batch-V diagonal term on the RHC data.

On the folds of the main analysis, fit by least squares the same linear family
as the parametric outcome bridge, h = b0 + bA*A + bW'W + bX'X, compute its
cross-fitted POR, and compare the outcome bridges of NMMR-V and NMMR-RW with
this regression fit. Writes results/rhc_diag_regression.csv.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import src.data.ate.rhc_protocol_data as rd  # noqa: E402
from src.experiments import rhc_protocol as P  # noqa: E402
from src.experiments.rhc_protocol import _fold_datasets, repetition_seeds  # noqa: E402
from src.data.ate.rhc_protocol_data import RHCFrameDataset  # noqa: E402

MAIN = ROOT / "results/rhc_main_mps"
BAD = 4197  # the 29 g/dL albumin record, clipped by NMMR-RW
frame = rd.build_rhc_frame().reset_index(drop=True)
n = len(frame)
y = frame["Y"].to_numpy(float)
a = frame["A"].to_numpy(int)
main = pd.read_csv(MAIN / "results.csv")
cfg = __import__("json").loads((MAIN / "run_config.json").read_text())
cols = list(rd.W_COLUMNS) + list(rd.X_COLUMNS)

rows = []
raw = RHCFrameDataset(frame)
for rep in range(20):
    seeds = repetition_seeds(cfg["base_seed"], rep)
    plan = P.build_fold_plan(raw, cfg["n_splits"], seeds.split_seed)
    assert plan.fold_plan_hash == main[(main.repetition == rep) & (main.method == "nmmr_v")].fold_plan_hash.iloc[0]
    fold_ds = _fold_datasets(frame, plan.splits, "cpu")
    m0, m1 = np.full(n, np.nan), np.full(n, np.nan)
    for (tr, ev), ds in zip(plan.splits, fold_ds):
        d = ds.data[cols].to_numpy(float)
        tr = np.asarray(tr); ev = np.asarray(ev)
        # Same linear family as the parametric bridge, fitted by least squares
        # (the regressors as their own instruments) instead of with (1, Z, A, X).
        feats = lambda idx, av: np.column_stack([av, d[idx]])
        fit = Ridge(alpha=1e-3).fit(feats(tr, a[tr]), y[tr])  # tiny penalty for numerical stability (near-collinear dummies)
        m0[ev] = fit.predict(feats(ev, np.zeros(len(ev))))
        m1[ev] = fit.predict(feats(ev, np.ones(len(ev))))
    pv = np.load(MAIN / "predictions" / f"rep{rep:03d}" / "nmmr_v.npz")
    pc = np.load(MAIN / "predictions" / f"rep{rep:03d}" / "nmmr_c.npz")
    por = lambda p: float(np.mean(p["h1"] - p["h0"]))
    tau_reg = float(np.mean(m1 - m0))
    # Function level: slope of (h_V - h_RW) on (m - h_RW) at the observed points, without the clipped record.
    m_obs = np.where(a == 1, m1, m0)
    keep = np.arange(n) != BAD
    dv = (pv["h_observed"] - pc["h_observed"])[keep]
    dm = (m_obs - pc["h_observed"])[keep]
    slope = float(dv @ dm / (dm @ dm))
    rows.append(dict(rep=rep, reg_por=tau_reg, V_por=por(pv), RW_por=por(pc),
                     frac=(por(pv) - por(pc)) / (tau_reg - por(pc)), slope=slope,
                     mse_V=float(np.mean((pv["h_observed"] - m_obs)[keep] ** 2)),
                     mse_RW=float(np.mean((pc["h_observed"] - m_obs)[keep] ** 2))))
    print(rows[-1], flush=True)

r = pd.DataFrame(rows)
r.to_csv(ROOT / "results/rhc_diag_regression.csv", index=False)
pd.set_option("display.width", 200)
print(r.round(3).to_string(index=False))
print(r.drop(columns="rep").median().round(3).to_string())
print("range", {c: (round(r[c].min(), 3), round(r[c].max(), 3)) for c in ["reg_por", "frac", "slope"]})
print("V-RW POR diff all negative:", bool(((r.V_por - r.RW_por) < 0).all()), "mse_V<mse_RW all:", bool((r.mse_V < r.mse_RW).all()))
