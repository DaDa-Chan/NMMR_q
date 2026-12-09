"""
Arm-wise bias of POR/PIPW/PDR: how far each estimate of E[Y(1)] and E[Y(0)] is from
the truth, and whether the two arm errors cancel in the ATE. Uses only saved
out-of-fold predictions; nothing is refitted.

For arm a, on the training sample of one repetition:
  POR_a  = mean h_a
  PIPW_a = mean I(A=a) q Y
  PDR_a  = mean [I(A=a) q (Y - h) + h_a]
The truth E[Y(a)] = E[h0(a, W, X)] is a Monte Carlo average of the true outcome
bridge over fresh draws of the scenario.

  python scripts/analyze_arm_bias.py --scenario S1 \
      --dirs results/v2_E2_n500_1000 results/v2_E2_n2000_CV results/v2_E2_n5000_CV \
             results/v2_E2_n10000 results/v2_E2_n2000_U results/v2_E2_n5000_U \
      --out_dir results/v2_analysis/arm_bias

--max_rep N keeps only repetitions 1..N (repetitions are numbered from 1 and run
in that order), so that runs still in progress, or methods run with different
numbers of repetitions, are compared on the same repetitions; a warning lists
the (n, method) cells with fewer than N.
"""
import argparse
import re
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.experiments.scenarios import get_scenario  # noqa: E402

DEFAULT_METHODS = ("oracle", "parametric_proximal", "nmmr_v", "nmmr_c", "nmmr_u_clip", "nmmr_u")
ESTIMATORS = ("pdr", "por", "pipw")
_PRED_RE = re.compile(r"/n(\d+)/rep(\d+)/([^/]+)\.npz$")


def true_arm_means(spec, n_mc: int, n_chunks: int, seed: int):
    """E[h0(1,W,X)], E[h0(0,W,X)] and the MC standard error of each."""
    m1, m0 = [], []
    for c in range(n_chunks):
        df = spec.generate_test(n_mc, seed + c)
        w, x = df["W"].to_numpy(), df[["X1", "X2"]].to_numpy()
        m1.append(spec.true_h(w, np.ones_like(w), x).mean())
        m0.append(spec.true_h(w, np.zeros_like(w), x).mean())
    se = lambda v: float(np.std(v, ddof=1) / np.sqrt(len(v)))  # noqa: E731
    return float(np.mean(m1)), float(np.mean(m0)), se(m1), se(m0)


def arm_errors(y, a, q, h_obs, h1, h0, mu1, mu0):
    row = {}
    for arm, h_arm, mu in ((1, h1, mu1), (0, h0, mu0)):
        ind = (a == arm).astype(float)
        row[f"por{arm}"] = h_arm.mean() - mu
        row[f"pipw{arm}"] = np.mean(ind * q * y) - mu
        row[f"pdr{arm}"] = np.mean(ind * q * (y - h_obs) + h_arm) - mu
        row[f"qnorm{arm}"] = np.mean(ind * q)  # should be about 1
    return row


def collect(dirs, scenario_id, methods, mu1, mu0, max_rep=None) -> pd.DataFrame:
    if max_rep is not None and int(max_rep) < 1:
        raise ValueError(f"max_rep must be at least 1, got {max_rep}.")
    rows = []
    for d in dirs:
        for f in sorted(d.glob(f"predictions/{scenario_id}/n*/rep*/*.npz")):
            n, rep, method = _PRED_RE.search(f.as_posix()).groups()
            if method not in methods:
                continue
            if max_rep is not None and int(rep) > int(max_rep):
                continue
            inp = np.load(d / "common" / "prediction_inputs" / f"{scenario_id}_n{n}_rep{rep}.npz")
            p = np.load(f)
            rows.append({"dir": d.name, "n": int(n), "repetition": int(rep), "method": method,
                         **arm_errors(inp["train_y"], inp["train_a"], p["q_observed_oof"], p["h_observed_oof"],
                                      p["h1_oof"], p["h0_oof"], mu1, mu0)})
    df = pd.DataFrame(rows)
    dup = df.duplicated(["n", "repetition", "method"])
    if dup.any():
        raise ValueError(f"{int(dup.sum())} (n, repetition, method) cells appear in more than one directory.")
    if max_rep is not None:
        counts = df.groupby(["n", "method"])["repetition"].nunique()
        short = counts[counts < int(max_rep)]
        if len(short):
            warnings.warn(f"{len(short)} (n, method) cell(s) have fewer than max_rep={int(max_rep)} repetitions: "
                          f"{[f'{k}: {v}' for k, v in short.head(10).items()]}", stacklevel=2)
    return df


def summarise(df: pd.DataFrame, methods) -> pd.DataFrame:
    out = []
    for (n, method), g in df.groupby(["n", "method"]):
        for est in ESTIMATORS:
            e1, e0 = g[f"{est}1"].to_numpy(), g[f"{est}0"].to_numpy()
            d = e1 - e0
            r = len(g)
            out.append({"n": n, "method": method, "estimator": est, "R": r,
                        "bias1": e1.mean(), "bias0": e0.mean(), "bias_ate": d.mean(),
                        "mcse1": e1.std(ddof=1) / np.sqrt(r), "mcse0": e0.std(ddof=1) / np.sqrt(r),
                        "mcse_ate": d.std(ddof=1) / np.sqrt(r),
                        "sd1": e1.std(ddof=1), "sd0": e0.std(ddof=1), "sd_ate": d.std(ddof=1),
                        "corr": float(np.corrcoef(e1, e0)[0, 1]) if r > 2 else np.nan,
                        "qnorm1_median": g["qnorm1"].median(), "qnorm0_median": g["qnorm0"].median()})
    res = pd.DataFrame(out)
    res["method"] = pd.Categorical(res["method"], categories=list(methods), ordered=True)
    res["estimator"] = pd.Categorical(res["estimator"], categories=list(ESTIMATORS), ordered=True)
    return res.sort_values(["estimator", "n", "method"]).reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scenario", required=True)
    parser.add_argument("--dirs", nargs="+", required=True)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--methods", default=",".join(DEFAULT_METHODS))
    parser.add_argument("--n_mc", type=int, default=1_000_000, help="draws per Monte Carlo chunk")
    parser.add_argument("--n_chunks", type=int, default=4)
    parser.add_argument("--mc_seed", type=int, default=987650)
    parser.add_argument("--max_rep", type=int, default=None, help="use only repetitions 1..max_rep")
    args = parser.parse_args()

    spec = get_scenario(args.scenario)
    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    mu1, mu0, se1, se0 = true_arm_means(spec, args.n_mc, args.n_chunks, args.mc_seed)
    print(f"truth: E[Y(1)]={mu1:.4f} (MC se {se1:.4f})  E[Y(0)]={mu0:.4f} (MC se {se0:.4f})  "
          f"difference={mu1 - mu0:.4f}  registered ATE={spec.true_ate}")

    df = collect([Path(d) for d in args.dirs], args.scenario, set(methods), mu1, mu0, max_rep=args.max_rep)
    summary = summarise(df, methods)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "arm_errors_by_repetition.csv", index=False)
    summary.to_csv(out / "arm_bias_summary.csv", index=False)
    pd.DataFrame([{"scenario": args.scenario, "mu1": mu1, "mu0": mu0, "mc_se1": se1, "mc_se0": se0,
                   "n_mc": args.n_mc, "n_chunks": args.n_chunks, "mc_seed": args.mc_seed,
                   "max_rep": args.max_rep}]).to_csv(
        out / "arm_truth.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(summary[["estimator", "n", "method", "R", "bias1", "bias0", "bias_ate", "mcse1", "mcse0", "corr"]]
              .to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(f"written to {out}")


if __name__ == "__main__":
    main()
