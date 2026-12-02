"""
Shared helpers for the diagnostics of RHC runs (results/<run> written by
scripts/run_rhc_protocol.py).

  load_run              results.csv and run_config.json of a run
  fold_plan, iter_folds the cross-fitting folds of a repetition, rebuilt from the seeds
  load_predictions      saved bridge predictions of one method and repetition
  regression_limit      cross-fitted least-squares fit of Y on (A, W, X): the
                        regression limit of the batch-V diagonal term
  reference_kernel      the kernel used to score held-out moment risk
  standardize, residual_r2, q_balance, dr_scores
                        bridge checks
"""
import json
from pathlib import Path
from typing import Dict, Iterator, List, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, Ridge

from src.data.ate.rhc_protocol_data import RHCFrameDataset
from src.experiments import rhc_protocol as P
from src.experiments.rhc_protocol import _fold_datasets, repetition_seeds
from src.models.experiment_common import _stratified_index_split
from src.models.kernel_utils import block_kernel_matrix, fit_block_kernel

BAD_RECORD = 4197  # 0-based row of the 29 g/dL albumin record
EXACT_BLOCKS = (True, False, False)  # kernel blocks of h: A (exact), Z, X
RIDGE_ALPHA = 1e-3  # tiny penalty for numerical stability (near-collinear dummies)


def load_run(run_dir: Path) -> Tuple[pd.DataFrame, Dict]:
    run_dir = Path(run_dir)
    return pd.read_csv(run_dir / "results.csv"), json.loads((run_dir / "run_config.json").read_text())


def fold_plan(frame: pd.DataFrame, cfg: Dict, rep: int):
    """Fold plan of repetition `rep` (same seeds as the run)."""
    return P.build_fold_plan(RHCFrameDataset(frame), cfg["n_splits"], repetition_seeds(cfg["base_seed"], rep).split_seed)


def iter_folds(frame: pd.DataFrame, plan) -> Iterator[Tuple[int, np.ndarray, np.ndarray, object]]:
    """(k, train_idx, eval_idx, fold dataset) for k = 1..n_splits."""
    for k, ((tr, ev), ds) in enumerate(zip(plan.splits, _fold_datasets(frame, plan.splits, "cpu")), start=1):
        yield k, np.asarray(tr), np.asarray(ev), ds


def load_predictions(run_dir: Path, rep: int, method: str):
    return np.load(Path(run_dir) / "predictions" / f"rep{rep:03d}" / f"{method}.npz")


def _design(a: np.ndarray, d: np.ndarray) -> np.ndarray:
    return np.column_stack([a, d])


def fit_regression(ds, cols: Sequence[str], a: np.ndarray, y: np.ndarray, tr: np.ndarray) -> Tuple[Ridge, np.ndarray]:
    """Least-squares fit of Y on (A, cols) on the training rows; returns the fit and the fold's column matrix."""
    d = ds.data[list(cols)].to_numpy(float)
    return Ridge(alpha=RIDGE_ALPHA).fit(_design(a[tr], d[tr]), y[tr]), d


def regression_limit(frame: pd.DataFrame, plan, cols: Sequence[str]) -> Tuple[np.ndarray, np.ndarray]:
    """Cross-fitted predictions m0 = m(0, .), m1 = m(1, .) of the regression of Y on (A, cols)."""
    y, a = frame["Y"].to_numpy(float), frame["A"].to_numpy(int)
    n = len(y)
    m0, m1 = np.full(n, np.nan), np.full(n, np.nan)
    for _, tr, ev, ds in iter_folds(frame, plan):
        fit, d = fit_regression(ds, cols, a, y, tr)
        m0[ev] = fit.predict(_design(np.zeros(len(ev)), d[ev]))
        m1[ev] = fit.predict(_design(np.ones(len(ev)), d[ev]))
    return m0, m1


def reference_kernel(ds, train_idx: np.ndarray, eval_idx: np.ndarray, split_seed: int, k: int):
    """
    Kernel used to score held-out moment risk on fold k: product kernel, median
    bandwidths fitted on the fold's gradient-training subset (loader seed
    split_seed + k, as in fit_nmmr_method), multiplier 1.
    """
    sub, _ = _stratified_index_split(ds, list(train_idx), val_fraction=0.2, seed=split_seed + k)
    sub = np.asarray(sub)
    sig = fit_block_kernel([ds.A[sub], ds.Z[sub], ds.X[sub]], "product", EXACT_BLOCKS)
    return block_kernel_matrix([ds.A[eval_idx], ds.Z[eval_idx], ds.X[eval_idx]], "product", sig, 1.0, EXACT_BLOCKS)


def standardize(df: pd.DataFrame, cols: Sequence[str]) -> np.ndarray:
    s = df[list(cols)].astype(float)
    return ((s - s.mean()) / s.std(ddof=0).replace(0, 1)).to_numpy()


def residual_r2(resid: np.ndarray, a: np.ndarray, X: np.ndarray, arm: int) -> float:
    """R^2 of the linear regression of the residual on X within one arm."""
    i = a == arm
    return LinearRegression().fit(X[i], resid[i]).score(X[i], resid[i])


def q_balance(q: np.ndarray, a: np.ndarray, S: np.ndarray, arm: int) -> Tuple[float, float]:
    """Normalization mean(1{A=arm} q) and the largest weighted mean of the standardized columns S."""
    wq = (a == arm) * q
    return wq.mean(), np.max(np.abs((wq[:, None] * S).sum(0) / wq.sum()))


def dr_scores(z, y: np.ndarray, a: np.ndarray) -> np.ndarray:
    """Doubly robust scores h1 - h0 + (2A - 1) q (Y - h)."""
    return z["h1"] - z["h0"] + np.where(a == 1, 1, -1) * z["q_observed"] * (y - z["h_observed"])


def without_record(n: int, record: int = BAD_RECORD) -> np.ndarray:
    return np.arange(n) != record
