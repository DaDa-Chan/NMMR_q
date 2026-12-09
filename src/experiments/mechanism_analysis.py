"""
Mechanism metrics for the fitted bridges, computed from saved predictions
(plan/论文补充/01_非线性模拟方案.md, section 4).

For arm a write d_a = m*(a,.) - h0(a,.) (the direction in which the diagonal term
of in-batch V training pulls the outcome bridge, m* = E[Y|A,W,X]) and
e_a = h_hat(a,.) - h0(a,.). Per (method, n, repetition, evaluation set, arm):

  lambda      E[e d] / E[d^2], the coefficient of e on d: 0 means no shift along the
              regression target, 1 a shift of the full size m* - h0. NaN where
              d is identically 0 (m* = h0 on that arm).
  resid_mse   E[(e - lambda d)^2], the error left after the shift along d
              (E[e^2] where lambda is NaN).
  rmse        E[e^2]^{1/2}, error against the true bridge.
  mse_to_m    E[(h_hat - m*)^2].
  d_ms        E[d^2] on the evaluation set (the size of the pull target).
  mean_share, linear_share, nonlinear_share
              (arm evaluation only, appendix) E[e^2] split into the squared mean,
              the best linear approximation in (W, X1, X2) and the remainder.

Treatment bridge, on the test points with A = a only (where I_a q enters):
  q_sd_ratio, q_p99_ratio, q_p999_ratio   SD and 99% / 99.9% quantiles of q_hat_a over
                                          those of q0_a;
  qr_p10, qr_median, qr_p90               quantiles of q_hat_a / q0_a;
  q_max, q0_max                           maxima (appendix; dominated by single values);
  q_clip_frac                             share of q_hat_a at or above output_clip_levels(n).

Evaluation sets, all shared across methods of the same (scenario, n, repetition):
  arm     test points with A = a (the distribution of the arm's moment condition);
  pooled  all test points (the (W, X) distribution that standardizes POR);
  oof     the training sample, with the out-of-fold predictions h{a}_oof that the
          effect estimates are computed from.

These are descriptive. lambda alone does not attribute an ATE difference to the
diagonal term; the paired difference lambda(nmmr_v) - lambda(nmmr_c) on the same
data is the main comparison, because the approximation error of any method may
also correlate with d.
"""
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from src.models.experiment_common import output_clip_levels

MECHANISM_METHODS: Tuple[str, ...] = ("oracle", "parametric_proximal", "nmmr_c", "nmmr_v", "nmmr_u",
                                      "nmmr_u_clip", "nmmr_v_clip", "nmmr_c_noclip")
EVALUATIONS: Tuple[str, ...] = ("arm", "pooled", "oof")
H_METRICS: Tuple[str, ...] = ("lambda", "resid_mse", "rmse", "mse_to_m", "d_ms")
DECOMP_METRICS: Tuple[str, ...] = ("mean_share", "linear_share", "nonlinear_share")
Q_METRICS: Tuple[str, ...] = ("q_sd_ratio", "q_p99_ratio", "q_p999_ratio", "qr_p10", "qr_median", "qr_p90",
                              "q_max", "q0_max", "q_clip_frac")
_CLIP_TOL = 1.0 - 1e-6  # as in sgd_experiment_protocol.compute_clip_diagnostics
_Z90 = 1.6448536269514722


def projection_metrics(e: np.ndarray, d: np.ndarray, d_tol: float = 1e-12) -> Dict[str, float]:
    """Coefficient of e on d and the remaining error (see module docstring)."""
    e, d = np.asarray(e, dtype=float), np.asarray(d, dtype=float)
    e_ms, d_ms = float(np.mean(e ** 2)), float(np.mean(d ** 2))
    if d_ms > d_tol:
        lam = float(np.mean(e * d) / d_ms)
        resid = float(np.mean((e - lam * d) ** 2))
    else:
        lam, resid = float("nan"), e_ms
    return {"lambda": lam, "resid_mse": resid, "rmse": float(np.sqrt(e_ms)),
            "mse_to_m": float(np.mean((e - d) ** 2)), "d_ms": d_ms}


def error_decomposition(e: np.ndarray, w: np.ndarray, x: np.ndarray) -> Dict[str, float]:
    """Shares of E[e^2]: squared mean, best linear fit in (W, X1, X2) to e - mean, remainder."""
    e = np.asarray(e, dtype=float)
    total = float(np.mean(e ** 2))
    if total <= 0:
        return {k: float("nan") for k in DECOMP_METRICS}
    mu = float(e.mean())
    design = np.column_stack([w, x]).astype(float)
    design = design - design.mean(axis=0)
    centred = e - mu
    coef = np.linalg.lstsq(design, centred, rcond=None)[0]
    lin = design @ coef
    rest = centred - lin
    return {"mean_share": mu ** 2 / total, "linear_share": float(np.mean(lin ** 2)) / total,
            "nonlinear_share": float(np.mean(rest ** 2)) / total}


def q_metrics(q_hat: np.ndarray, q_true: np.ndarray, clip_level: float) -> Dict[str, float]:
    """Treatment-bridge summaries on the test points of one arm (see module docstring)."""
    q_hat, q_true = np.asarray(q_hat, dtype=float), np.asarray(q_true, dtype=float)
    ratio = q_hat / q_true
    return {
        "q_sd_ratio": float(np.std(q_hat) / np.std(q_true)),
        "q_p99_ratio": float(np.quantile(q_hat, 0.99) / np.quantile(q_true, 0.99)),
        "q_p999_ratio": float(np.quantile(q_hat, 0.999) / np.quantile(q_true, 0.999)),
        "qr_p10": float(np.quantile(ratio, 0.10)),
        "qr_median": float(np.median(ratio)),
        "qr_p90": float(np.quantile(ratio, 0.90)),
        "q_max": float(q_hat.max()),
        "q0_max": float(q_true.max()),
        "q_clip_frac": float(np.mean(q_hat >= clip_level * _CLIP_TOL)),
    }


def _xs(c, prefix: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    x = np.column_stack([c[f"{prefix}_x1"], c[f"{prefix}_x2"]]).astype(float)
    return c[f"{prefix}_a"].astype(float), c[f"{prefix}_z"].astype(float), c[f"{prefix}_w"].astype(float), x


def repetition_rows(pred, inputs, spec, n: int) -> List[Dict[str, float]]:
    """All (evaluation, arm) rows of one fitted method on one repetition.

    `pred` holds h{a}_test, q{a}_test and h{a}_oof; `inputs` the matching
    common/prediction_inputs arrays; `spec` a ScenarioSpec with true_h, true_q
    and true_regression."""
    if spec.true_regression is None:
        raise ValueError(f"Scenario {spec.scenario_id} has no true_regression; mechanism metrics need m*.")
    a_te, z_te, w_te, x_te = _xs(inputs, "test")
    _, _, w_tr, x_tr = _xs(inputs, "train")
    b_q, _ = output_clip_levels(n)
    rows = []
    for arm in (0, 1):
        level_te, level_tr = np.full_like(w_te, arm), np.full_like(w_tr, arm)
        h_hat_te = np.asarray(pred[f"h{arm}_test"], dtype=float)
        e_te = h_hat_te - spec.true_h(w_te, level_te, x_te)
        d_te = spec.true_regression(w_te, level_te, x_te) - spec.true_h(w_te, level_te, x_te)
        mask = a_te == arm

        arm_row = {"evaluation": "arm", "arm": arm, "n_eval": int(mask.sum()),
                   **projection_metrics(e_te[mask], d_te[mask]),
                   **error_decomposition(e_te[mask], w_te[mask], x_te[mask])}
        q_hat = np.asarray(pred[f"q{arm}_test"], dtype=float)[mask]
        q_true = spec.true_q(z_te[mask], np.full(int(mask.sum()), arm, dtype=float), x_te[mask])
        arm_row.update(q_metrics(q_hat, q_true, b_q))
        rows.append(arm_row)

        rows.append({"evaluation": "pooled", "arm": arm, "n_eval": int(w_te.size),
                     **projection_metrics(e_te, d_te)})

        h_hat_tr = np.asarray(pred[f"h{arm}_oof"], dtype=float)
        e_tr = h_hat_tr - spec.true_h(w_tr, level_tr, x_tr)
        d_tr = spec.true_regression(w_tr, level_tr, x_tr) - spec.true_h(w_tr, level_tr, x_tr)
        rows.append({"evaluation": "oof", "arm": arm, "n_eval": int(w_tr.size),
                     **projection_metrics(e_tr, d_tr)})
    return rows


def mechanism_table(effect: pd.DataFrame, spec, methods: Iterable[str] = MECHANISM_METHODS) -> pd.DataFrame:
    """Per-repetition rows for every (method, n, repetition) of `effect` whose predictions exist.

    `effect` is the merged effect table of v2_analysis.load_results (one row per
    fitted method and repetition, with `source_dir`). Reads
    predictions/{scenario}/n{n}/rep{rep:04d}/{method}.npz and
    common/prediction_inputs/{scenario}_n{n}_rep{rep:04d}.npz in that directory."""
    rows = []
    sub = effect[effect.method.isin(list(methods)) & (effect.variant.fillna("") == "")]
    for r in sub.itertuples():
        base = Path(r.source_dir)
        pred_path = base / "predictions" / r.scenario / f"n{int(r.n)}" / f"rep{int(r.repetition):04d}" / f"{r.method}.npz"
        inp_path = base / "common" / "prediction_inputs" / f"{r.scenario}_n{int(r.n)}_rep{int(r.repetition):04d}.npz"
        if not (pred_path.exists() and inp_path.exists()):
            continue
        with np.load(pred_path) as p, np.load(inp_path) as c:
            for row in repetition_rows(p, c, spec, int(r.n)):
                rows.append({"scenario": r.scenario, "method": r.method, "n": int(r.n),
                             "repetition": int(r.repetition), **row})
    cols = (["scenario", "method", "n", "repetition", "evaluation", "arm", "n_eval"]
            + list(H_METRICS) + list(DECOMP_METRICS) + list(Q_METRICS))
    return pd.DataFrame(rows).reindex(columns=cols) if rows else pd.DataFrame(columns=cols)


def summarize_mechanism(rows: pd.DataFrame) -> pd.DataFrame:
    """Mean and Monte Carlo SE over repetitions per (method, n, evaluation, arm)."""
    metrics = [m for m in H_METRICS + DECOMP_METRICS + Q_METRICS if m in rows.columns]
    out = []
    for key, g in rows.groupby(["scenario", "method", "n", "evaluation", "arm"]):
        rec = dict(zip(["scenario", "method", "n", "evaluation", "arm"], key), R=len(g))
        for m in metrics:
            v = g[m].dropna().to_numpy(dtype=float)
            rec[m] = float(v.mean()) if v.size else float("nan")
            rec[f"{m}_mcse"] = float(v.std(ddof=1) / np.sqrt(v.size)) if v.size > 1 else float("nan")
        out.append(rec)
    return pd.DataFrame(out)


def paired_differences(rows: pd.DataFrame, method_a: str = "nmmr_v", method_b: str = "nmmr_c",
                       metrics: Sequence[str] = ("lambda", "rmse")) -> pd.DataFrame:
    """Paired differences method_a - method_b on the same (n, repetition, evaluation, arm):
    mean, Monte Carlo SE, 90% interval and number of positive differences."""
    key = ["scenario", "n", "repetition", "evaluation", "arm"]
    a = rows[rows.method == method_a].set_index(key)
    b = rows[rows.method == method_b].set_index(key)
    both = a.join(b, how="inner", lsuffix="_a", rsuffix="_b")
    out = []
    for grp, g in both.groupby(level=["scenario", "n", "evaluation", "arm"]):
        for m in metrics:
            diff = (g[f"{m}_a"] - g[f"{m}_b"]).dropna().to_numpy(dtype=float)
            if diff.size == 0:
                continue
            mean = float(diff.mean())
            se = float(diff.std(ddof=1) / np.sqrt(diff.size)) if diff.size > 1 else float("nan")
            out.append(dict(zip(["scenario", "n", "evaluation", "arm"], grp), metric=m,
                            contrast=f"{method_a} - {method_b}", R=int(diff.size), mean=mean, mcse=se,
                            ci90_lower=mean - _Z90 * se, ci90_upper=mean + _Z90 * se,
                            n_positive=int((diff > 0).sum())))
    return pd.DataFrame(out)


def run_mechanism_analysis(results_dirs: Sequence[Path], spec, out_dir: Path,
                           methods: Iterable[str] = MECHANISM_METHODS,
                           max_rep: Optional[int] = None) -> Dict[str, Path]:
    """Load result directories, compute the three tables and write them as CSV.

    max_rep is passed to v2_analysis.load_results: only repetitions 1..max_rep are used.
    """
    from src.experiments.v2_analysis import load_results

    effect, _, _ = load_results([Path(d) for d in results_dirs], max_rep=max_rep)
    effect = effect[effect.scenario == spec.scenario_id]
    rows = mechanism_table(effect, spec, methods)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {"rows": out_dir / "mechanism_rows.csv", "summary": out_dir / "mechanism_summary.csv",
             "paired": out_dir / "mechanism_paired.csv"}
    rows.to_csv(paths["rows"], index=False)
    summarize_mechanism(rows).to_csv(paths["summary"], index=False)
    paired_differences(rows).to_csv(paths["paired"], index=False)
    return paths
