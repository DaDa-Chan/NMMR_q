"""
Systematic design of the RHC experiments (plan/计划与流程/RHC系统实验设计.md).

All methods share one configuration except the learning rate, which each
method picks at each batch size by a convergence-only rule (section 4 of the
plan). This module holds
  - the fixed settings and the update budget (section 2),
  - write_configs: a selected/ directory for run_rhc_protocol,
  - bridge_check / select_learning_rates: the learning-rate rule and the
    stability check, read from the runs' fold diagnostics and validation curves,
  - the directory layout of the design runs.
"""
import json
import math
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import numpy as np
import pandas as pd

METHODS = ("nmmr_v", "nmmr_c", "nmmr_u", "nmmr_u_clip")
BATCH_SIZES = (64, 256, 1024)
LR_GRID = (1e-4, 3e-4, 1e-3, 3e-3)
TUNING_SEED = 20261126
ESTIMATION_SEED = 20261127

# Gradient-training subset of an outer training fold: n = 5735, 5 folds of 1147,
# training fold 4588, 20% held out for early stopping -> 3670 rows. The loaders
# keep the last partial batch, so an epoch has ceil(3670 / b) updates.
N_GRAD_TRAIN = 3670
UPDATE_BUDGET = 40000
UPDATE_PATIENCE = 3000
CONVERGED_BEFORE = 0.5   # best checkpoint within this share of the budget
JITTER_RATIO = 0.15      # median |v_{t+1} - v_t| around the best epoch / (v_ref - v_best)
# Reference point of the jitter ratio: the validation score after this many
# updates (one epoch at b = 64). The first epoch has 58 updates at b = 64 but
# only 4 at b = 1024, where v_1 is still the untrained score (about 100 for H),
# which made the ratio vanish at large b.
REF_UPDATES = 58

FIXED = {
    "H": {"model_name": "nmmr_h", "network_depth": 2, "network_width": 128},
    "Q": {"model_name": "nmmr_q", "network_depth": 2, "network_width": 64},
}
SHARED = {
    "l2_penalty": 1e-6,
    "n_splits": 5,
    "kernel_form": "product",
    "use_scheduler": False,
    "early_stopping_min_delta": 0.0,
    "checkpoint_criterion": "u_statistic",
    "record_training_trace": True,
    "full_train_loss": False,  # skip the [d, n, n] kernel on the whole training set each epoch (memory, time)
    "log_metrics": False,
}
LOSS = {"V": {"loss_name": "V_statistic", "use_u_statistic": False},
        "U": {"loss_name": "U_statistic", "use_u_statistic": True}}


def steps_per_epoch(batch_size: int) -> int:
    return math.ceil(N_GRAD_TRAIN / batch_size)


def epoch_budget(batch_size: int, updates: int = UPDATE_BUDGET) -> Dict[str, int]:
    """Epoch cap for an update budget; the patience stays UPDATE_PATIENCE updates whatever the budget."""
    s = steps_per_epoch(batch_size)
    return {"n_epochs": math.ceil(updates / s), "patience": math.ceil(UPDATE_PATIENCE / s)}


def ref_epoch(batch_size: int) -> int:
    """0-based epoch at which REF_UPDATES updates have been made."""
    return math.ceil(REF_UPDATES / steps_per_epoch(batch_size)) - 1


def train_params(bridge: str, objective: str, batch_size: int, multiplier: float, learning_rate: float,
                 grad_clip_norm: Optional[float] = None, updates: int = UPDATE_BUDGET) -> Dict[str, Any]:
    p = {**FIXED[bridge], **SHARED, **LOSS[objective], **epoch_budget(batch_size, updates),
         "batch_size": int(batch_size), "kernel_bandwidth_multiplier": float(multiplier),
         "learning_rate": float(learning_rate)}
    if grad_clip_norm is not None:
        p["grad_clip_norm"] = float(grad_clip_norm)
    return p


def write_configs(out: Path, batch_size: int, multiplier: float, lr_h: float, lr_q: float,
                  grad_clip_norm: Optional[float] = None, budget_h: int = UPDATE_BUDGET,
                  budget_q: int = UPDATE_BUDGET) -> Path:
    """
    Write H-V, H-U, Q-V, Q-U selected.json files (the layout run_rhc_protocol
    reads). V and U files differ only in the loss; NMMR-RW reads the V files and
    NMMR-U+clip the U files, the method definitions add the diagonal weight and clipping.
    budget_h / budget_q: update budgets (a doubled budget keeps the same patience).
    """
    out = Path(out)
    for bridge, lr, updates in (("H", lr_h, budget_h), ("Q", lr_q, budget_q)):
        for objective in ("V", "U"):
            task = f"{bridge}-{objective}"
            payload = {"task": task, "source": "rhc_design",
                       "train_params": train_params(bridge, objective, batch_size, multiplier, lr, grad_clip_norm,
                                                     int(updates))}
            (out / task).mkdir(parents=True, exist_ok=True)
            (out / task / "selected.json").write_text(json.dumps(payload, indent=2))
    return out


# ---------------------------------------------------------------------------
# Directory layout
# ---------------------------------------------------------------------------

def lr_tag(lr: float) -> str:
    return f"lr{lr:.0e}".replace("e-0", "e-")


def lr_run_dir(root: Path, batch_size: int, method: str, lr: float, multiplier: float = 1.0) -> Path:
    return Path(root) / "lr" / f"b{batch_size}_c{multiplier:g}" / method / lr_tag(lr)


def cell_run_dir(root: Path, stage: str, batch_size: int, multiplier: float, method: str, tag: str = "") -> Path:
    cell = f"b{batch_size}_c{multiplier:g}" + (f"_{tag}" if tag else "")
    return Path(root) / stage / cell / method


# ---------------------------------------------------------------------------
# Learning-rate rule and stability check (plan, section 4)
# ---------------------------------------------------------------------------

def jitter_ratio(curve: np.ndarray, best_epoch: int, patience: int, ref: int = 0) -> float:
    """
    Epoch-to-epoch jitter of the validation score around the best epoch,
    relative to the improvement after the reference epoch `ref` (ref_epoch(b),
    the same number of updates at every batch size):
        median_{t in W} |v_{t+1} - v_t| / (v_ref - v_best),
    W = [best - patience // 2, best + patience // 2] cut to the curve (the
    window covers the same number of updates at every batch size). The median
    of the uncentred absolute differences is about the plateau's standard
    deviation and also grows under a steady drift. Comparing with the best
    value instead would flag ordinary noise, because the best epoch is the
    lowest point of a noisy sequence. Returns inf when v_ref <= v_best or the
    curve ends before the reference epoch.
    """
    if curve.size <= ref:
        return float("inf")
    best, first = curve[best_epoch], curve[ref]
    if not first > best:
        return float("inf")
    half = patience // 2
    w = curve[max(0, best_epoch - half): min(curve.size, best_epoch + half + 1)]
    if w.size < 2:
        return 0.0
    return float(np.median(np.abs(np.diff(w))) / (first - best))


def bridge_check(diag: pd.DataFrame, curves: Dict[str, np.ndarray], bridge: str, batch_size: int,
                 budget: int = UPDATE_BUDGET) -> Dict[str, Any]:
    """
    Convergence and stability of one bridge over the folds of one run.
    diag: rows of <method>_folds.csv for this bridge (needs record_training_trace).
    budget: the update budget to judge convergence against. A run trained with
    UPDATE_BUDGET whose folds all early-stopped is the same run under a larger
    budget (same seeds, same patience), so it can be judged against 2 x the
    budget without rerunning; a fold that hit the cap would need a rerun.
    """
    s = steps_per_epoch(batch_size)
    patience = epoch_budget(batch_size)["patience"]
    ref = ref_epoch(batch_size)
    rows = []
    for _, d in diag.iterrows():
        curve = curves.get(f"{bridge}_f{int(d.fold)}", np.array([]))
        best_step = (int(d.best_epoch) + 1) * s
        rows.append({
            "fold": int(d.fold),
            "early_stopped": d.stop_reason == "early_stopping",
            "best_step": best_step,
            "finite": bool(curve.size) and bool(np.all(np.isfinite(curve))),
            "jitter": jitter_ratio(curve, int(d.best_epoch), patience, ref) if curve.size else float("nan"),
        })
    f = pd.DataFrame(rows)
    converged = bool(f.early_stopped.all() and (f.best_step <= CONVERGED_BEFORE * budget).all())
    stable = bool(f.finite.all() and (f.jitter <= JITTER_RATIO).all())
    return {"converged": converged, "stable": stable, "passes": converged and stable,
            "max_best_step": int(f.best_step.max()), "min_best_step": int(f.best_step.min()),
            "max_jitter": float(f.jitter.max()), "all_early_stopped": bool(f.early_stopped.all()),
            "budget": int(budget), "needs_rerun": bool(budget > UPDATE_BUDGET and not f.early_stopped.all())}


def check_run(run_dir: Path, method: str, batch_size: int, rep: int = 0,
              budget: int = UPDATE_BUDGET) -> List[Dict[str, Any]]:
    pred = Path(run_dir) / "predictions" / f"rep{rep:03d}"
    folds, curves = pred / f"{method}_folds.csv", pred / f"{method}_curves.npz"
    if not folds.exists() or not curves.exists():
        return []
    diag = pd.read_csv(folds)
    z = dict(np.load(curves))
    return [{"bridge": b, **bridge_check(diag[diag.bridge == b], z, b, batch_size, budget)} for b in ("H", "Q")]


def select_learning_rates(root: Path, batch_sizes: Iterable[int] = BATCH_SIZES, methods: Iterable[str] = METHODS,
                          grid: Iterable[float] = LR_GRID, multiplier: float = 1.0) -> pd.DataFrame:
    """
    For each batch size x method x bridge: the smallest learning rate in the grid
    whose run converged (all folds early-stopped, best checkpoint in the first
    half of the budget) and passed the stability check. If none passes, the
    budget is doubled (plan, section 4) and the same runs are judged again; runs
    with a fold at the cap are marked needs_rerun. Rows for every learning rate
    (and budget tried) are returned; `selected` marks the choice.
    """
    runs = [(b, m, lr) for b in batch_sizes for m in methods for lr in sorted(grid)]
    rows = [{"batch_size": b, "method": m, "lr": lr, **r}
            for b, m, lr in runs for r in check_run(lr_run_dir(root, b, m, lr, multiplier), m, b)]
    t = pd.DataFrame(rows)
    if t.empty:
        return t
    failed = {k for k, g in t.groupby(["batch_size", "method", "bridge"]) if not g.passes.any()}
    doubled = [{"batch_size": b, "method": m, "lr": lr, **r}
               for b, m, lr in runs if any((b, m, br) in failed for br in ("H", "Q"))
               for r in check_run(lr_run_dir(root, b, m, lr, multiplier), m, b, budget=2 * UPDATE_BUDGET)
               if (b, m, r["bridge"]) in failed]
    t = pd.concat([t, pd.DataFrame(doubled)], ignore_index=True) if doubled else t
    t["selected"] = False
    for _, g in t.groupby(["batch_size", "method", "bridge"]):
        g = g[g.budget == g.budget[g.passes].min()] if g.passes.any() else g.iloc[:0]
        ok = g[g.passes]
        if len(ok):
            t.loc[ok.lr.idxmin(), "selected"] = True
    return t


def selected_lr_table(t: pd.DataFrame) -> pd.DataFrame:
    """batch_size x method -> lr_h, lr_q, budget_h, budget_q (NaN where nothing passed)."""
    s = t[t.selected].pivot_table(index=["batch_size", "method"], columns="bridge", values=["lr", "budget"])
    s.columns = [f"{v}_{b.lower()}" for v, b in s.columns]
    return s.reset_index()
