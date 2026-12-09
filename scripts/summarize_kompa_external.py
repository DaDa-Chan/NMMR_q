"""
Summarize the external Kompa et al. (2022) NMMR baseline runs.

Spec: plan/计划与流程/外部基线_Kompa复现.md, sections 7-9 (local).
Reads results/kompa_external/<arm>/n<n>/seed<k>/ written by scripts/run_kompa_external.py and the
upstream paper's per-seed results in external/kompa_nmmr/upstream/results/aggregated_results_for_figures/.
Imports neither repository's `src`.

Writes to results_summary/kompa_external/:
  runs.csv            one row per run: c-MSE recomputed from <seed>.pred.txt, training-check fields
  cmse.csv            per (dataset, arm, n): count and quartiles of c-MSE
  reproduction.csv    v / u medians against the paper's interquartile range
  paired.csv          per-seed differences for the planned contrasts, with a Wilcoxon signed-rank test
  noise.csv           |c-MSE(v_rerun) - c-MSE(v)| on the same seed
  shrinkage.csv       Demand: distance to the naive A,W->Y curve relative to the truth's distance
  shrinkage_paired.csv  paired Wilcoxon of the shrinkage index, same contrasts as paired.csv
  training_check.csv  per (dataset, arm, n): runs failing the section 7 criteria
  trajectory.csv      per (dataset, arm, n): runs whose c-MSE rose / fell from the 50% to the 100% snapshot
                      (descriptive, plan section 14.3 L2)
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_IN = PROJECT_ROOT / "results" / "kompa_external"
DEFAULT_OUT = PROJECT_ROOT / "results_summary" / "kompa_external"
PAPER_DIR = PROJECT_ROOT / "external" / "kompa_nmmr" / "upstream" / "results" / "aggregated_results_for_figures"

# arm suffix -> method name in the paper's boxplot files
PAPER_METHOD = {"v": "nmmr_v", "u": "nmmr_u"}
# (treatment arm, control arm): delta = c-MSE(treatment) - c-MSE(control) on the same seed
CONTRASTS = [("vc", "v"), ("u_d3", "u"), ("vc", "u_d3"), ("u_d3", "v"),
             # convergence sub-experiment, plan section 14.3
             ("vc_long", "v_long"), ("vc_long", "u_d3_long"),
             ("vc_long8", "v_long8"), ("vc_long8", "u_d3_long8")]
LOSS_TOL = 0.01    # section 7: relative change of the mean training loss within the last 10% of epochs
CURVE_TOL = 0.05   # section 7: c-MSE change between the 90% and 100% snapshots, relative to the final c-MSE


def split_arm(arm):
    dataset, rest = arm.split("_", 1)
    return dataset, rest


def load_runs(in_root: Path) -> pd.DataFrame:
    rows = []
    for res_file in sorted(in_root.glob("*/n*/seed*/result.json")):
        res = json.loads(res_file.read_text())
        run_dir = res_file.parent
        dataset, method = split_arm(res["arm"])
        pred = np.loadtxt(run_dir / res["pred_file"]).reshape(-1)
        row = {"dataset": dataset, "arm": method, "n": res["n"], "seed": res["seed"],
               "seconds": res["seconds"], "smoke": res.get("smoke_n_epochs_override") is not None,
               "upstream_oos_loss": res["upstream_oos_loss"], "pred": pred,
               "loss_rel_change": np.nan, "curve_rel_change": np.nan,
               "cmse_at_50": np.nan, "cmse_at_100": np.nan}
        truth = None
        if res.get("diagnostics_file"):
            d = np.load(run_dir / res["diagnostics_file"])
            truth = d["structural"].reshape(-1)
            losses = d["epoch_losses"]
            m = len(losses)
            a = losses[int(0.90 * m):int(0.95 * m)]
            b = losses[int(0.95 * m):]
            if len(a) and len(b):
                row["loss_rel_change"] = abs(a.mean() - b.mean()) / max(abs(b.mean()), 1e-12)
            epochs, preds = d["snapshot_epochs"], d["snapshot_preds"]
            n_ep = res["n_epochs"]
            at90 = [i for i, e in enumerate(epochs) if e == int(round(0.9 * n_ep))]
            if at90 and len(epochs) and epochs[-1] == n_ep:
                c90 = np.mean((preds[at90[0]].reshape(-1) - truth) ** 2)
                c100 = np.mean((preds[-1].reshape(-1) - truth) ** 2)
                row["curve_rel_change"] = abs(c90 - c100) / max(c100, 1e-12)
            at50 = [i for i, e in enumerate(epochs) if e == int(round(0.5 * n_ep))]
            if at50 and len(epochs) and epochs[-1] == n_ep:
                row["cmse_at_50"] = float(np.mean((preds[at50[0]].reshape(-1) - truth) ** 2))
                row["cmse_at_100"] = float(np.mean((preds[-1].reshape(-1) - truth) ** 2))
        row["truth"] = truth
        rows.append(row)
    if not rows:
        raise SystemExit(f"no result.json under {in_root}")
    df = pd.DataFrame(rows)
    # the naive runs have no diagnostics file: take the true curve from any run of the same dataset
    for ds in df.dataset.unique():
        known = [t for t in df.loc[df.dataset == ds, "truth"] if t is not None]
        if not known:
            raise SystemExit(f"no true curve available for {ds}")
        df.loc[df.dataset == ds, "truth"] = pd.Series([known[0]] * (df.dataset == ds).sum(),
                                                      index=df.index[df.dataset == ds])
    df["cmse"] = [float(np.mean((p - t) ** 2)) for p, t in zip(df.pred, df.truth)]
    return df


def quartiles(x):
    return pd.Series({"count": len(x), "q25": x.quantile(0.25), "median": x.median(),
                      "q75": x.quantile(0.75), "mean": x.mean()})


def paired(df, treat, ctrl, dataset, col="cmse"):
    a = df[(df.dataset == dataset) & (df.arm == treat)].set_index(["n", "seed"])[col].dropna()
    b = df[(df.dataset == dataset) & (df.arm == ctrl)].set_index(["n", "seed"])[col].dropna()
    j = pd.concat([a.rename("t"), b.rename("c")], axis=1, join="inner")
    rows = []
    for n, g in j.groupby(level="n"):
        delta = g.t - g.c
        p = wilcoxon(delta).pvalue if len(delta) >= 5 and np.any(delta != 0) else np.nan
        rows.append({"dataset": dataset, "contrast": f"{treat} - {ctrl}", "n": n, "pairs": len(delta),
                     "median_delta": delta.median(), "n_delta_negative": int((delta < 0).sum()),
                     "median_treat": g.t.median(), "median_ctrl": g.c.median(), "wilcoxon_p": p})
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--in", dest="inp", default=str(DEFAULT_IN))
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--allow-smoke", action="store_true", help="keep runs with an n_epochs override")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    df = load_runs(Path(args.inp))
    if df.smoke.any() and not args.allow_smoke:
        raise SystemExit("found smoke runs (n_epochs override); remove them or pass --allow-smoke")

    df.drop(columns=["pred", "truth"]).sort_values(["dataset", "arm", "n", "seed"]).to_csv(out / "runs.csv", index=False)

    cmse = df.groupby(["dataset", "arm", "n"]).cmse.apply(quartiles).unstack().reset_index()
    cmse.to_csv(out / "cmse.csv", index=False)

    # reproduction check against the paper's 20 per-seed values
    rep_rows = []
    for ds in df.dataset.unique():
        paper_file = PAPER_DIR / f"{ds}_boxplot_data.csv"
        if not paper_file.exists():
            continue
        paper = pd.read_csv(paper_file)
        for arm, method in PAPER_METHOD.items():
            ours = df[(df.dataset == ds) & (df.arm == arm)]
            for n, g in ours.groupby("n"):
                ref = paper[(paper.method == method) & (paper.sample_size == n)].oos_mse
                if ref.empty:
                    continue
                q25, q75 = ref.quantile(0.25), ref.quantile(0.75)
                med = g.cmse.median()
                rep_rows.append({"dataset": ds, "arm": arm, "n": n, "runs": len(g), "our_median": med,
                                 "paper_q25": q25, "paper_median": ref.median(), "paper_q75": q75,
                                 "median_in_paper_iqr": bool(q25 <= med <= q75)})
    pd.DataFrame(rep_rows).to_csv(out / "reproduction.csv", index=False)

    pair_rows = []
    for ds in df.dataset.unique():
        for t, c in CONTRASTS:
            pair_rows += paired(df, t, c, ds)
    pd.DataFrame(pair_rows).to_csv(out / "paired.csv", index=False)

    noise_rows = []
    for ds in df.dataset.unique():
        a = df[(df.dataset == ds) & (df.arm == "v_rerun")].set_index(["n", "seed"]).cmse
        b = df[(df.dataset == ds) & (df.arm == "v")].set_index(["n", "seed"]).cmse
        j = pd.concat([a.rename("rerun"), b.rename("v")], axis=1, join="inner")
        for n, g in j.groupby(level="n"):
            d = (g.rerun - g.v).abs()
            noise_rows.append({"dataset": ds, "n": n, "pairs": len(d), "median_abs_diff": d.median(),
                               "max_abs_diff": d.max(), "median_v": g.v.median()})
    pd.DataFrame(noise_rows).to_csv(out / "noise.csv", index=False)

    # shrinkage index: ||mu_hat - mu_naive|| / ||mu - mu_naive|| on the test grid, same (n, seed)
    shr_rows = []
    dem = df[df.dataset == "demand"]
    naive = dem[dem.arm == "naive_awy"].set_index(["n", "seed"])
    if not naive.empty:
        for _, r in dem[dem.arm != "naive_awy"].iterrows():
            key = (r.n, r.seed)
            if key not in naive.index:
                continue
            p_naive = naive.loc[key, "pred"]
            denom = np.linalg.norm(r.truth - p_naive)
            shr_rows.append({"arm": r.arm, "n": r.n, "seed": r.seed,
                             "shrinkage_index": np.linalg.norm(r.pred - p_naive) / denom})
    shr = pd.DataFrame(shr_rows)
    if not shr.empty:
        shr.groupby(["arm", "n"]).shrinkage_index.apply(quartiles).unstack().reset_index() \
            .to_csv(out / "shrinkage.csv", index=False)
        # same contrasts as paired.csv; a positive delta means the treated arm is farther from the naive curve
        shr["dataset"] = "demand"
        shr_pair_rows = []
        for t, c in CONTRASTS:
            shr_pair_rows += paired(shr, t, c, "demand", col="shrinkage_index")
        pd.DataFrame(shr_pair_rows).to_csv(out / "shrinkage_paired.csv", index=False)

    chk = df[~df.arm.isin(["naive_awy"])].copy()
    chk["loss_fail"] = chk.loss_rel_change > LOSS_TOL
    chk["curve_fail"] = chk.curve_rel_change > CURVE_TOL
    chk.groupby(["dataset", "arm", "n"]).agg(
        runs=("seed", "size"), loss_fail=("loss_fail", "sum"), curve_fail=("curve_fail", "sum"),
        median_loss_rel_change=("loss_rel_change", "median"),
        median_curve_rel_change=("curve_rel_change", "median"),
        median_seconds=("seconds", "median")).reset_index().to_csv(out / "training_check.csv", index=False)

    traj = df.dropna(subset=["cmse_at_50", "cmse_at_100"]).copy()
    traj["rose"] = traj.cmse_at_100 > traj.cmse_at_50
    traj.groupby(["dataset", "arm", "n"]).agg(
        runs=("seed", "size"), rose=("rose", "sum"),
        median_cmse_at_50=("cmse_at_50", "median"), median_cmse_at_100=("cmse_at_100", "median")
    ).reset_index().to_csv(out / "trajectory.csv", index=False)

    print(f"{len(df)} runs summarized -> {out}")


if __name__ == "__main__":
    main()
