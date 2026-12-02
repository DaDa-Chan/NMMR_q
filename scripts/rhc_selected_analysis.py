"""
Compare the RHC runs on the screened covariate set with the main analysis.

Reads results/rhc_main_mps, results/rhc_x_selected and results/rhc_x_selected_tuned
(same folds and seeds), and prints
  1. per-method medians of PDR/POR/PIPW and paired differences with the main run;
  2. the contribution of the 29 g/dL albumin record to the NMMR-V PDR;
  3. bridge checks: residual R^2 of Y - h on the screened and on all 67 covariates,
     normalization and weighted imbalance of q;
  4. the regression limit of the diagonal term on the screened set (folds of the run).
Writes results/rhc_x_selected_diag.csv (per-repetition bridge checks).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import src.data.ate.rhc_protocol_data as rd  # noqa: E402
from src.experiments import rhc_diagnostics as D  # noqa: E402

R = ROOT / "results"
RUNS = {"main": R / "rhc_main_mps", "selected": R / "rhc_x_selected", "selected_tuned": R / "rhc_x_selected_tuned"}
METHODS = ["nmmr_v", "nmmr_c", "nmmr_u", "nmmr_u_clip"]
BAD = D.BAD_RECORD
REPS = range(20)
pd.set_option("display.width", 250)

res = {k: D.load_run(v)[0] for k, v in RUNS.items()}
hashes = {k: r.groupby("repetition").fold_plan_hash.first() for k, r in res.items()}
assert all((hashes[k] == hashes["main"]).all() for k in RUNS), "runs do not share fold plans"

# 1. estimates and paired differences
for m in METHODS:
    t = {k: r[r.method == m].set_index("repetition").sort_index() for k, r in res.items()}
    tab = {}
    for k in RUNS:
        tab[k] = t[k][["tau_pdr", "tau_por", "tau_pipw", "pdr_se"]].median().to_dict()
        tab[k]["ci_excludes_0"] = int(((t[k].pdr_ci_upper < 0) | (t[k].pdr_ci_lower > 0)).sum())
    print(f"\n-- {m}\n" + pd.DataFrame(tab).T.round(3).to_string())
    for k in ["selected", "selected_tuned"]:
        d = t[k].tau_pdr - t["main"].tau_pdr
        print(f"  {k} - main: PDR median {d.median():.3f} (negative {(d < 0).sum()}/20), "
              f"POR median {(t[k].tau_por - t['main'].tau_por).median():.3f}")
comb = {k: pd.read_csv(v / "combined.csv").set_index("method") for k, v in RUNS.items()}
print("\n-- combined PDR [CI]")
for k in RUNS:
    print(k, comb[k][["psi", "ci_lower", "ci_upper", "por_median", "pipw_median"]].round(2).to_string(), sep="\n")
for k in RUNS:
    v = res[k][res[k].method == "nmmr_v"].set_index("repetition").tau_por
    c = res[k][res[k].method == "nmmr_c"].set_index("repetition").tau_por
    print(f"{k}: V POR < RW POR in {(v < c).sum()}/20, median gap {(v - c).median():.3f}")

# Data shared by the remaining checks (rows and Y, A are identical across covariate sets)
f67 = rd.build_rhc_frame().reset_index(drop=True)
fsel = rd.build_rhc_frame(x_set="selected").reset_index(drop=True)
assert (f67.Y.values == fsel.Y.values).all() and (f67.A.values == fsel.A.values).all()
y, a = f67.Y.to_numpy(float), f67.A.to_numpy(int)
n = len(y)
keep = D.without_record(n)

# 2. contribution of the bad record to the NMMR-V PDR
print("\n-- NMMR-V: record", BAD, f"(A={a[BAD]}, Y={y[BAD]:.0f})")
for k, d in RUNS.items():
    rows = []
    for rep in REPS:
        z = D.load_predictions(d, rep, "nmmr_v")
        psi = D.dr_scores(z, y, a)
        rows.append(dict(pdr=psi.mean(), contribution=psi[BAD] / n, pdr_without=psi[keep].mean(),
                         se=psi.std() / np.sqrt(n), se_without=psi[keep].std() / np.sqrt(n - 1),
                         q=z["q_observed"][BAD], residual=y[BAD] - z["h_observed"][BAD]))
    print(k, pd.DataFrame(rows).median().round(3).to_dict())

# 3. bridge checks
X67 = D.standardize(f67, rd.X_COLUMNS)
XS = D.standardize(fsel, rd.SELECTED_X_COLUMNS)
S67 = D.standardize(f67, list(rd.X_COLUMNS) + list(rd.W_COLUMNS))
SS = D.standardize(fsel, list(rd.SELECTED_X_COLUMNS) + list(rd.W_COLUMNS))
rows = []
for k, d in RUNS.items():
    for m in METHODS:
        for rep in REPS:
            z = D.load_predictions(d, rep, m)
            r_, q = y - z["h_observed"], z["q_observed"]
            o = dict(run=k, method=m, rep=rep, q_max=q.max(), q_bad=q[BAD])
            for arm in (1, 0):
                o[f"R2sel_{arm}"] = D.residual_r2(r_, a, XS, arm)
                o[f"R2all_{arm}"] = D.residual_r2(r_, a, X67, arm)
                o[f"norm_{arm}"], o[f"imbSel_{arm}"] = D.q_balance(q, a, SS, arm)
                o[f"imbAll_{arm}"] = D.q_balance(q, a, S67, arm)[1]
            rows.append(o)
Dg = pd.DataFrame(rows)
Dg.to_csv(R / "rhc_x_selected_diag.csv", index=False)
print("\n-- bridge checks (median over repetitions)")
print(Dg.drop(columns="rep").groupby(["method", "run"], sort=False).median().round(3).to_string())
for arm in (1, 0):
    i = a == arm
    print(f"reference arm {arm}: R2(Y~Xsel)={LinearRegression().fit(XS[i], y[i]).score(XS[i], y[i]):.3f} "
          f"R2(Y~X67)={LinearRegression().fit(X67[i], y[i]).score(X67[i], y[i]):.3f}")

# 4. regression limit of the diagonal term on the screened set
_, cfg = D.load_run(RUNS["selected"])
cols = list(rd.W_COLUMNS) + list(rd.SELECTED_X_COLUMNS)
rr = []
for rep in REPS:
    plan = D.fold_plan(fsel, cfg, rep)
    assert plan.fold_plan_hash == hashes["selected"][rep]
    m0, m1 = D.regression_limit(fsel, plan, cols)
    pv, pc = D.load_predictions(RUNS["selected"], rep, "nmmr_v"), D.load_predictions(RUNS["selected"], rep, "nmmr_c")
    m_obs = np.where(a == 1, m1, m0)
    rr.append(dict(reg_por=np.mean(m1 - m0), mse_V=np.mean((pv["h_observed"] - m_obs)[keep] ** 2),
                   mse_RW=np.mean((pc["h_observed"] - m_obs)[keep] ** 2)))
rr = pd.DataFrame(rr)
print("\n-- regression limit (screened set):", rr.median().round(3).to_dict(),
      f"range [{rr.reg_por.min():.3f}, {rr.reg_por.max():.3f}]", "mse_V < mse_RW in all:", bool((rr.mse_V < rr.mse_RW).all()))
