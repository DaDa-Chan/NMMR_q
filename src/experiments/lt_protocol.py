"""
Light Tunnel (Causal Chamber lt_proximal_v1) analysis: cross-fitted POR, PIPW
and PDR for NMMR-V, NMMR-V+clip, NMMR-RW, NMMR-U+clip, NMMR-U (signed, no
clipping) and the full-sample V fit (``nmmr_vfull``), plus three reference
estimators, evaluated against the paired intervention measurements.

Per scenario and repetition:

1. One A-stratified ``n_splits``-fold plan (``build_fold_plan``), shared by
   every method and both bridges.
2. For each outer fold, X, Z, W and Y are standardized with that fold's
   training rows only (``lt_dataset``).
3. Each NMMR method fits Q (kernel on (W, X)) and H (kernel on (A, Z, X)) fold
   by fold through the simulation helpers ``_run_cross_fitting`` (one-fold
   plans), so training, checkpointing (validation U-risk) and early stopping
   are those of the simulations. Fitted outcome-bridge values are mapped back
   to sensor counts with the fold's transform.
4. POR, PIPW and PDR for each arm mean and for the ATE; the PDR
   influence-function standard error; and, against the intervention
   reference, arm errors, ATE error, ArmRMSE and the paired standard error of
   the ATE error.

Methods. All NMMR methods use S1's frozen H-V / Q-V configurations.
NMMR-V+clip, NMMR-RW and NMMR-U+clip use the same output clipping (q at
``output_clip_levels(n)``, h at ``H_CLIP_STD`` on the standardized scale),
so they differ only in the diagonal weight: 1/(b-1), 1/(n_tr-1) and 0.
The full-sample V fit uses NMMR-RW's settings and clipping but pairs each
batch row with all gradient-training rows, so its expected batch gradient is
that of the full-sample V-statistic, the objective NMMR-RW matches in
expectation up to the factor n_tr/(n_tr-1). The full-batch V fits (``nmmr_vfb_*``,
see ``check_full_batch_config``) minimize c * R_V with the exact gradient, with
NMMR-RW's settings and clipping: run A (``_a``) under the mini-batch rules counted in
pseudo-epochs, run B (``_b``, ``_b_lr3``, ``_b_lr10``) to the numerical convergence
criterion, and ``_bval`` the lowest-validation checkpoint of run B's trajectory.
Unlike the simulations' NMMR-U and NMMR-U+clip, which use the tuned H-U / Q-U
configurations, the U fits here keep the V architecture and optimizer
settings and switch only the loss to the in-batch U-statistic; NMMR-U is
NMMR-U+clip without the output clipping. The NMMR
methods share the initialization seeds and the batch order (seeds derived
from one tag, ``INIT_TAG``), unlike the simulations, where each method
derives its own.

Reference estimators (same fold plan): Naive (difference of arm means),
OLS-X (least squares of Y on (1, A, X), averaged over all rows), Backdoor-U
(cross-fitted per-arm regression of Y on the hidden (U, X)).

The hidden U, the intervention measurements and pA are read only by
Backdoor-U and by the evaluation, never by an NMMR fit. A reference
estimator's arm means are stored in the ``*_pdr`` columns of ``results.csv``
(it has no separate POR/PIPW).
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

from src.data.ate.lt_data import EVAL_COLUMNS, LtTransform, intervention_reference, load_lt_frames, lt_dataset
from src.experiments.effects import compute_influence_ci
from src.experiments.rhc_tuning import _git_commit, frame_fingerprint
from src.experiments.sgd_experiment_protocol import (
    _derive_bridge_init_seed, build_fold_plan, load_frozen_config, nmmr_method_param_overrides,
)
from src.models.experiment_common import output_clip_levels
from src.utils import get_device, make_seed_bundle

PROJECT_ROOT = Path(__file__).resolve().parents[2]
NMMR_METHODS = ("nmmr_v", "nmmr_v_clip", "nmmr_c", "nmmr_u_clip", "nmmr_u", "nmmr_vfull",
                "nmmr_vfb_a", "nmmr_vfb_b", "nmmr_vfb_bval", "nmmr_vfb_b_lr3", "nmmr_vfb_b_lr10",
                "nmmr_vfb_b_lbfgs", "nmmr_vfb_b_slow")
REFERENCE_METHODS = ("naive", "ols_x", "backdoor_u")
ALL_METHODS = NMMR_METHODS + REFERENCE_METHODS
INIT_TAG = "nmmr_v"          # shared seed tag: all NMMR methods use the same initializations
H_CLIP_STD = 5.0             # outcome-bridge clip on the standardized outcome scale
DEFAULT_N_SPLITS = 5
DEFAULT_BASE_SEED = 20261212
FROZEN_DIR = PROJECT_ROOT / "configs" / "sgd_frozen"
ESTIMATORS = ("por", "pipw", "pdr")

RESULT_COLUMNS = (
    ["scenario", "repetition", "method", "n", "split_seed", "init_seed", "fold_plan_hash",
     "mu0_ref", "mu1_ref", "ate_ref", "ate_ref_se"]
    + [f"{k}_{e}" for e in ESTIMATORS for k in ("mu0", "mu1", "tau", "e0", "e1", "e_ate", "arm_rmse")]
    + ["pdr_se", "pdr_ci_lower", "pdr_ci_upper", "pdr_error_se_paired",
       "q_clip_level", "h_clip_level", "q_clip_frac_arm0", "q_clip_frac_arm1", "h_clip_frac",
       "q_max_arm0", "q_max_arm1", "q_p99_arm0", "q_p99_arm1", "q_mean_ind_arm0", "q_mean_ind_arm1",
       "seconds", "failure_reason"]
)


# ---------------------------------------------------------------------------
# Configurations
# ---------------------------------------------------------------------------

def load_v_configs(frozen_dir: Path = FROZEN_DIR, n_splits: int = DEFAULT_N_SPLITS) -> Dict[str, Dict[str, Any]]:
    """S1's frozen H-V and Q-V training parameters."""
    _, h = load_frozen_config(Path(frozen_dir) / "h_v_frozen_config.json", "H-V", n_splits)
    _, q = load_frozen_config(Path(frozen_dir) / "q_v_frozen_config.json", "Q-V", n_splits)
    return {"H": h, "Q": q}


def lt_param_overrides(method: str, n: int) -> Dict[str, Any]:
    """
    S1's per-method overrides, with the H clip level on the standardized
    outcome scale. NMMR-U and NMMR-U+clip switch both losses to the in-batch
    U-statistic (diagonal weight 0) on the V configurations; only U+clip clips.
    """
    if method not in NMMR_METHODS:
        raise ValueError(f"Unknown NMMR method {method!r}; expected one of {NMMR_METHODS}.")
    overrides = nmmr_method_param_overrides(method, n)
    if "h_output_clip" in overrides:
        overrides["h_output_clip"] = H_CLIP_STD
    if method in ("nmmr_u", "nmmr_u_clip"):
        overrides.update(use_u_statistic=True, loss_name="U_statistic")
    return overrides


def training_override(patience: Optional[int] = None, scheduler_patience: Optional[int] = None,
                      n_epochs: Optional[int] = None, record_trace: bool = False) -> Dict[str, Any]:
    """Training-length overrides applied to both bridges (only the arguments given)."""
    out: Dict[str, Any] = {}
    if patience is not None:
        out["patience"] = int(patience)
    if scheduler_patience is not None:
        out["scheduler_patience"] = int(scheduler_patience)
    if n_epochs is not None:
        out["n_epochs"] = int(n_epochs)
    if record_trace:
        out["record_training_trace"] = True
    return out


# ---------------------------------------------------------------------------
# Fitting
# ---------------------------------------------------------------------------

def fold_datasets(frame: pd.DataFrame, splits, device) -> List[tuple]:
    return [lt_dataset(frame, fit_rows=train_idx, device=device) for train_idx, _ in splits]


def fit_nmmr_lt(method: str, folds: List[tuple], splits, split_seed: int, rep_init_seed: int,
                configs: Dict[str, Dict[str, Any]], n: int,
                train_override: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Out-of-fold predictions of one NMMR method; h in sensor counts, q unscaled."""
    from src.models.NMMRh.nmmr_h_experiments import _run_cross_fitting as run_cf_h
    from src.models.NMMRq.nmmr_q_experiments import _run_cross_fitting as run_cf_q

    overrides = {**lt_param_overrides(method, n), **(train_override or {})}
    q_params = {**configs["Q"], **overrides}
    h_params = {**configs["H"], **overrides}
    q_base = _derive_bridge_init_seed(rep_init_seed, INIT_TAG, "Q")
    h_base = _derive_bridge_init_seed(rep_init_seed, INIT_TAG, "H")

    out = {k: np.full(n, np.nan) for k in ("q_observed", "h_observed", "h0", "h1", "h_observed_std")}
    diagnostics: List[Dict[str, Any]] = []
    for k, ((train_idx, eval_idx), (ds, transform)) in enumerate(zip(splits, folds), start=1):
        common = dict(dataset=ds, n_splits=len(splits), data_configs={}, random_seed=split_seed + k - 1,
                      log_folder=None, fold_plan=[(train_idx, eval_idx)])
        _, _, q_full, q_diag, _ = run_cf_q(data_name="rhc", train_params=q_params, tag=f"{method}_q_f{k}",
                                           init_seed=make_seed_bundle(q_base, k).init_seed, **common)
        _, _, h_full, h_diag, _ = run_cf_h(data_name="rhc", train_params=h_params, tag=f"{method}_h_f{k}",
                                           init_seed=make_seed_bundle(h_base, k).init_seed, **common)
        out["q_observed"][eval_idx] = np.asarray(q_full).reshape(-1)[eval_idx]
        h_std = {key: np.asarray(h_full[key]).reshape(-1)[eval_idx] for key in ("h_fact", "h_0", "h_1")}
        out["h_observed_std"][eval_idx] = h_std["h_fact"]
        out["h_observed"][eval_idx] = transform.outcome_to_counts(h_std["h_fact"])
        out["h0"][eval_idx] = transform.outcome_to_counts(h_std["h_0"])
        out["h1"][eval_idx] = transform.outcome_to_counts(h_std["h_1"])
        for bridge, diag in (("Q", q_diag), ("H", h_diag)):
            for d in diag:
                diagnostics.append({**d, "fold": k, "bridge": bridge})
    for key, values in out.items():
        if not np.all(np.isfinite(values)):
            raise ValueError(f"{method}: non-finite or missing out-of-fold {key}.")
    out.update(q_clip_level=q_params.get("q_output_clip"), h_clip_level=h_params.get("h_output_clip"),
               fold_diagnostics=diagnostics)
    return out


def fit_reference(method: str, frame: pd.DataFrame, ev: pd.DataFrame, splits, seed: int) -> Dict[str, float]:
    """Arm means of the reference estimators."""
    y, a, x = frame["Y"].to_numpy(float), frame["A"].to_numpy(float), frame["X"].to_numpy(float)
    if method == "naive":
        return {"mu1": float(y[a == 1].mean()), "mu0": float(y[a == 0].mean())}
    if method == "ols_x":
        design = np.column_stack([np.ones_like(y), a, x])
        beta = np.linalg.lstsq(design, y, rcond=None)[0]
        return {"mu1": float(np.mean(beta[0] + beta[1] + beta[2] * x)), "mu0": float(np.mean(beta[0] + beta[2] * x))}
    if method == "backdoor_u":
        ux = np.column_stack([ev["U"].to_numpy(float), x])
        m = {0: np.full(len(y), np.nan), 1: np.full(len(y), np.nan)}
        for train_idx, eval_idx in splits:
            for arm in (0, 1):
                tr = np.asarray(train_idx)[a[train_idx] == arm]
                model = RandomForestRegressor(n_estimators=300, min_samples_leaf=10, n_jobs=-1, random_state=seed)
                m[arm][eval_idx] = model.fit(ux[tr], y[tr]).predict(ux[eval_idx])
        return {"mu1": float(m[1].mean()), "mu0": float(m[0].mean())}
    raise ValueError(f"Unknown reference method {method!r}.")


# ---------------------------------------------------------------------------
# Effects and evaluation
# ---------------------------------------------------------------------------

def arm_scores(y: np.ndarray, a: np.ndarray, preds: Dict[str, np.ndarray]) -> Dict[str, Dict[int, np.ndarray]]:
    """Per-sample scores whose means are the POR, PIPW and PDR estimates of E[Y(a)]."""
    q, h_obs = preds["q_observed"], preds["h_observed"]
    out: Dict[str, Dict[int, np.ndarray]] = {e: {} for e in ESTIMATORS}
    for arm, h_arm in ((1, preds["h1"]), (0, preds["h0"])):
        ind = (a == arm).astype(float)
        out["por"][arm] = h_arm
        out["pipw"][arm] = ind * q * y
        out["pdr"][arm] = h_arm + ind * q * (y - h_obs)
    return out


def evaluate(mu: Dict[str, Dict[int, float]], ref: Dict[str, float]) -> Dict[str, float]:
    row: Dict[str, float] = {}
    for est, m in mu.items():
        e1, e0 = m[1] - ref["mu1_ref"], m[0] - ref["mu0_ref"]
        row.update({f"mu1_{est}": m[1], f"mu0_{est}": m[0], f"tau_{est}": m[1] - m[0],
                    f"e1_{est}": e1, f"e0_{est}": e0, f"e_ate_{est}": e1 - e0,
                    f"arm_rmse_{est}": float(np.sqrt((e0 ** 2 + e1 ** 2) / 2))})
    return row


def paired_error_se(phi: np.ndarray, ev: pd.DataFrame) -> float:
    """SE of mean(phi_i - D_i), D_i = R1_i - R0_i: estimate and reference come from the same rows."""
    diff = np.asarray(phi, float) - (ev["R1"].to_numpy(float) - ev["R0"].to_numpy(float))
    return float(diff.std(ddof=1) / np.sqrt(len(diff)))


def nmmr_row(frame: pd.DataFrame, ev: pd.DataFrame, preds: Dict[str, Any], ref: Dict[str, float]) -> Dict[str, Any]:
    y, a = frame["Y"].to_numpy(float), frame["A"].to_numpy(float)
    scores = arm_scores(y, a, preds)
    row = evaluate({e: {arm: float(np.mean(s[arm])) for arm in (0, 1)} for e, s in scores.items()}, ref)
    phi = scores["pdr"][1] - scores["pdr"][0]
    ci = compute_influence_ci(phi)
    row.update(pdr_se=ci["se"], pdr_ci_lower=ci["ci_lower"], pdr_ci_upper=ci["ci_upper"],
               pdr_error_se_paired=paired_error_se(phi, ev),
               q_clip_level=preds["q_clip_level"], h_clip_level=preds["h_clip_level"])
    q = preds["q_observed"]
    for arm in (0, 1):
        k = a == arm
        row[f"q_max_arm{arm}"] = float(q[k].max())
        row[f"q_p99_arm{arm}"] = float(np.quantile(q[k], 0.99))
        row[f"q_mean_ind_arm{arm}"] = float(np.mean(k * q))  # should be close to 1
        row[f"q_clip_frac_arm{arm}"] = (float(np.mean(q[k] >= preds["q_clip_level"] - 1e-6))
                                        if preds["q_clip_level"] is not None else np.nan)
    row["h_clip_frac"] = (float(np.mean(np.abs(preds["h_observed_std"]) >= preds["h_clip_level"] - 1e-6))
                          if preds["h_clip_level"] is not None else np.nan)
    return row


# ---------------------------------------------------------------------------
# The whole run
# ---------------------------------------------------------------------------

def repetition_seeds(base_seed: int, repetition: int):
    return make_seed_bundle(base_seed, repetition)


def run_lt_protocol(scenarios: Sequence[str], out_dir: Path, repetitions: Sequence[int],
                    methods: Sequence[str] = ALL_METHODS, base_seed: int = DEFAULT_BASE_SEED,
                    n_splits: int = DEFAULT_N_SPLITS, train_override: Optional[Dict[str, Any]] = None,
                    configs: Optional[Dict[str, Dict[str, Any]]] = None, data_dir: Optional[Path] = None,
                    device: Any = None, log: Callable[[str], None] = print) -> pd.DataFrame:
    """
    Run the given scenarios, repetitions and methods. Results are appended to
    ``results.csv`` per (scenario, repetition, method), so an interrupted run
    resumes when the run config matches; out-of-fold predictions and PDR scores
    go to ``predictions/{scenario}/rep{r:03d}/{method}.npz`` and fold
    diagnostics to ``..._folds.csv`` (validation curves to ``..._curves.npz``).
    """
    unknown = [m for m in methods if m not in ALL_METHODS]
    if unknown:
        raise ValueError(f"Unknown methods {unknown}; expected a subset of {ALL_METHODS}.")
    if configs is None and any(m in NMMR_METHODS for m in methods):
        configs = load_v_configs(n_splits=n_splits)
    device = device if device is not None else get_device()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    frames = {s: load_lt_frames(s, data_dir) for s in scenarios}
    run_config = {
        "base_seed": base_seed, "n_splits": n_splits, "configs": configs, "init_tag": INIT_TAG,
        "h_clip_std": H_CLIP_STD, "train_override": dict(train_override or {}),
        "frames": {s: frame_fingerprint(f) for s, (f, _) in frames.items()},
    }
    config_path = out_dir / "run_config.json"
    if config_path.exists():
        previous = json.loads(config_path.read_text())
        previous.pop("git_commit", None)
        merged_frames = {**previous.get("frames", {}), **run_config["frames"]}
        clash = any(previous.get("frames", {}).get(s) not in (None, fp) for s, fp in run_config["frames"].items())
        prev_core = {k: v for k, v in previous.items() if k != "frames"}
        new_core = {k: v for k, v in json.loads(json.dumps(run_config)).items() if k != "frames"}
        if clash or prev_core != new_core:
            raise ValueError(f"{config_path} exists with a different run config; use a new output directory.")
        run_config["frames"] = merged_frames
    config_path.write_text(json.dumps({**run_config, "git_commit": _git_commit()}, indent=2, default=str))

    results_path = out_dir / "results.csv"
    done = set()
    if results_path.exists():
        prev = pd.read_csv(results_path)
        done = {(r.scenario, int(r.repetition), r.method) for r in prev.itertuples()}

    for scenario, (frame, ev) in frames.items():
        n = len(frame)
        ref = intervention_reference(ev)
        raw_ds, _ = lt_dataset(frame)
        for rep in repetitions:
            todo = [m for m in methods if (scenario, int(rep), m) not in done]
            if not todo:
                continue
            seeds = repetition_seeds(base_seed, int(rep))
            plan = build_fold_plan(raw_ds, n_splits, seeds.split_seed)
            folds = fold_datasets(frame, plan.splits, device) if any(m in NMMR_METHODS for m in todo) else None
            for method in todo:
                t0 = time.monotonic()
                row: Dict[str, Any] = {"scenario": scenario, "repetition": int(rep), "method": method, "n": n,
                                       "split_seed": seeds.split_seed, "init_seed": seeds.init_seed,
                                       "fold_plan_hash": plan.fold_plan_hash, "failure_reason": "", **ref}
                try:
                    if method in REFERENCE_METHODS:
                        mu = fit_reference(method, frame, ev, plan.splits, seeds.split_seed)
                        row.update(evaluate({"pdr": {1: mu["mu1"], 0: mu["mu0"]}}, ref))
                    else:
                        preds = fit_nmmr_lt(method, folds, plan.splits, seeds.split_seed, seeds.init_seed,
                                            configs, n, train_override)
                        row.update(nmmr_row(frame, ev, preds, ref))
                        y, a = frame["Y"].to_numpy(float), frame["A"].to_numpy(float)
                        sc = arm_scores(y, a, preds)
                        pred_dir = out_dir / "predictions" / scenario / f"rep{int(rep):03d}"
                        pred_dir.mkdir(parents=True, exist_ok=True)
                        np.savez(pred_dir / f"{method}.npz",
                                 **{k: preds[k] for k in ("q_observed", "h_observed", "h0", "h1", "h_observed_std")},
                                 pdr_score=sc["pdr"][1] - sc["pdr"][0], pdr_score_arm1=sc["pdr"][1],
                                 pdr_score_arm0=sc["pdr"][0])
                        fold_diag = [dict(d) for d in preds["fold_diagnostics"]]
                        curves = {f"{d['bridge']}_f{d['fold']}": np.asarray(d.pop("val_curve"), float)
                                  for d in fold_diag if "val_curve" in d}
                        if curves:
                            np.savez(pred_dir / f"{method}_curves.npz", **curves)
                        pd.DataFrame(fold_diag).assign(scenario=scenario, repetition=int(rep), method=method).to_csv(
                            pred_dir / f"{method}_folds.csv", index=False)
                except Exception as exc:  # recorded, never silently dropped
                    row["failure_reason"] = f"{type(exc).__name__}: {exc}"
                row["seconds"] = time.monotonic() - t0
                pd.DataFrame([row]).reindex(columns=RESULT_COLUMNS).to_csv(
                    results_path, mode="a", header=not results_path.exists(), index=False)
                log(f"[{scenario} rep {rep} {method}] ATE(PDR)={row.get('tau_pdr', float('nan')):.2f} "
                    f"ref={ref['ate_ref']:.2f} ({row['seconds']:.0f}s)"
                    f"{' FAIL ' + row['failure_reason'] if row['failure_reason'] else ''}")
    return pd.read_csv(results_path)


# ---------------------------------------------------------------------------
# Summaries
# ---------------------------------------------------------------------------

def summarize(results: pd.DataFrame) -> pd.DataFrame:
    """Median and IQR over repetitions of the PDR errors, per scenario and method (successful runs only)."""
    ok = results[results["failure_reason"].fillna("") == ""].copy()
    ok["abs_e_ate_pdr"] = ok["e_ate_pdr"].abs()
    rows = []
    for (s, m), g in ok.groupby(["scenario", "method"]):
        row = {"scenario": s, "method": m, "n_success": len(g),
               "n_failed": int(((results.scenario == s) & (results.method == m)
                                & (results.failure_reason.fillna("") != "")).sum())}
        for col in ("abs_e_ate_pdr", "e0_pdr", "e1_pdr", "arm_rmse_pdr", "tau_pdr", "pdr_se", "pdr_error_se_paired"):
            v = g[col].to_numpy(float)
            v = v[np.isfinite(v)]
            if v.size == 0:  # e.g. standard errors of the reference estimators
                row[f"{col}_median"] = row[f"{col}_q25"] = row[f"{col}_q75"] = np.nan
                continue
            row[f"{col}_median"] = float(np.median(v))
            row[f"{col}_q25"], row[f"{col}_q75"] = float(np.quantile(v, 0.25)), float(np.quantile(v, 0.75))
        rows.append(row)
    return pd.DataFrame(rows)


def paired_comparison(results: pd.DataFrame, out_dir: Path, treat: str = "nmmr_c", ctrl: str = "nmmr_v_clip") -> pd.DataFrame:
    """Per repetition: |e_ate| difference treat - ctrl (PDR) and the SE of the signed estimate difference."""
    ok = results[results["failure_reason"].fillna("") == ""]
    rows = []
    for s, g in ok.groupby("scenario"):
        a = g[g.method == treat].set_index("repetition")
        b = g[g.method == ctrl].set_index("repetition")
        for rep in sorted(set(a.index) & set(b.index)):
            pa = np.load(Path(out_dir) / "predictions" / s / f"rep{rep:03d}" / f"{treat}.npz")["pdr_score"]
            pb = np.load(Path(out_dir) / "predictions" / s / f"rep{rep:03d}" / f"{ctrl}.npz")["pdr_score"]
            d = pa - pb
            rows.append({"scenario": s, "repetition": rep,
                         "abs_err_diff": abs(a.loc[rep, "e_ate_pdr"]) - abs(b.loc[rep, "e_ate_pdr"]),
                         "arm_rmse_diff": a.loc[rep, "arm_rmse_pdr"] - b.loc[rep, "arm_rmse_pdr"],
                         "estimate_diff": float(d.mean()), "estimate_diff_se": float(d.std(ddof=1) / np.sqrt(len(d)))})
    return pd.DataFrame(rows)
