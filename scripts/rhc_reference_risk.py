"""
Held-out moment risk of simple outcome bridges on the RHC folds, for reference.

The neural outcome bridges are scored on each outer evaluation fold with the
reference kernel (product kernel, median bandwidths fitted on the fold's
gradient-training subset, multiplier 1). This script rebuilds that kernel for
every fold of the main analysis, checks that it reproduces the stored risk of
the NMMR-V and NMMR-RW bridges, and scores
  - a constant bridge (training-fold mean of Y),
  - a per-arm constant bridge (training-fold mean of Y in each arm),
  - the least-squares fit of Y on (A, W, X) (regression limit of the diagonal term),
  - the parametric proximal outcome bridge,
with the same V- and U-statistic risks. Writes results/rhc_reference_risk.csv.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import src.data.ate.rhc_protocol_data as rd  # noqa: E402
from src.experiments import rhc_diagnostics as D  # noqa: E402
from src.experiments.rhc_protocol import repetition_seeds  # noqa: E402
from src.models.NMMRh.nmmr_h_loss import NMMR_H_Loss  # noqa: E402

RUN = ROOT / "results/rhc_main_mps"
_, cfg = D.load_run(RUN)
frame = rd.build_rhc_frame().reset_index(drop=True)
y_all = frame["Y"].to_numpy(float)
a_all = frame["A"].to_numpy(float)
stored = pd.concat(pd.read_csv(p) for p in RUN.glob("predictions/rep*/*_folds.csv"))
stored = stored[stored.bridge == "H"] if "bridge" in stored else stored
loss_v, loss_u = NMMR_H_Loss(use_u_statistic=False), NMMR_H_Loss(diag_tau=0.0)
t = lambda v: torch.as_tensor(np.asarray(v, float)).reshape(-1, 1).float()
cols = list(rd.W_COLUMNS) + list(rd.X_COLUMNS)
METHODS = ["nmmr_v", "nmmr_c", "nmmr_u", "nmmr_u_clip", "parametric_proximal"]

rows = []
for rep in range(20):
    split_seed = repetition_seeds(cfg["base_seed"], rep).split_seed
    plan = D.fold_plan(frame, cfg, rep)
    # one parametric fit failed, so load only the files that exist
    preds = {m: D.load_predictions(RUN, rep, m)["h_observed"] for m in METHODS
             if (RUN / "predictions" / f"rep{rep:03d}" / f"{m}.npz").exists()}
    for k, tr, ev, ds in D.iter_folds(frame, plan):
        K = D.reference_kernel(ds, tr, ev, split_seed, k)
        y = t(y_all[ev])
        reg, d = D.fit_regression(ds, cols, a_all, y_all, tr)
        cands = {
            "constant": np.full(len(ev), y_all[tr].mean()),
            "arm_mean": np.where(a_all[ev] == 1, y_all[tr][a_all[tr] == 1].mean(), y_all[tr][a_all[tr] == 0].mean()),
            "regression": reg.predict(np.column_stack([a_all[ev], d[ev]])),
            **{m: p[ev] for m, p in preds.items()},
        }
        for name, h in cands.items():
            with torch.no_grad():
                rows.append(dict(rep=rep, fold=k, n_eval=len(ev), bridge=name,
                                 V=float(loss_v(t(h), y, K)), U=float(loss_u(t(h), y, K))))
        # check against the stored scores of the trained bridges
        for m in ["nmmr_v", "nmmr_c"]:
            s = stored[(stored.repetition == rep) & (stored.method == m) & (stored.fold == k)].iloc[0]
            mine = [r for r in rows if r["rep"] == rep and r["fold"] == k and r["bridge"] == m][0]
            assert np.isclose(mine["V"], s.moment_risk, rtol=1e-3), (rep, k, m, mine["V"], s.moment_risk)
            assert np.isclose(mine["U"], s.moment_risk_u, rtol=1e-3, atol=1e-6), (rep, k, m, mine["U"], s.moment_risk_u)
    print("rep", rep, "done", flush=True)

R = pd.DataFrame(rows)
R.to_csv(ROOT / "results/rhc_reference_risk.csv", index=False)
R["wV"], R["wU"] = R.V * R.n_eval, R.U * R.n_eval
g = R.groupby(["bridge", "rep"])[["wV", "wU", "n_eval"]].sum()
g["V"], g["U"] = g.wV / g.n_eval, g.wU / g.n_eval
summary = g.groupby("bridge")[["V", "U"]].agg(["median", "min", "max"])
pd.set_option("display.width", 200)
print(summary.round(4).to_string())
