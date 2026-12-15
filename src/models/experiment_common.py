import copy
import math
from collections import deque
from dataclasses import dataclass, field

import numpy as np
import torch

from torch.utils.data import DataLoader, Subset
from sklearn.model_selection import KFold, StratifiedKFold, train_test_split
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from src.utils import make_seed_bundle


def to_bool(value: Any, default: bool = False) -> bool:
    """
    Robustly parse a flag that may come from a JSON config as a real
    bool, or (for configs not yet migrated) as a "True"/"False" string.
    """
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() == "true"
    return bool(value)


DIAG_WEIGHT_RULES = ("corrected", "fixed_alpha")


def check_diag_weight_config(train_params: Dict[str, Any]) -> Optional[str]:
    """
    Validate the optional diagonal-weight configuration of the NMMR losses and
    return the normalized rule name, or None when the legacy U/V switch is in effect.

    Keys:
      diag_weight_rule: None/"none" (legacy: `use_u_statistic` picks U or V),
                        "corrected"   (tau = 1/(n_train - 1), so the expected
                                       mini-batch loss is n/(n-1) * full-sample V),
                        "fixed_alpha" (tau = diag_alpha / (batch_size - 1)).
      diag_alpha:       required for "fixed_alpha", must be >= 0.

    A diagonal rule replaces the U/V switch, so it is an error to combine it
    with use_u_statistic=True or with a loss_name that claims plain U or V.
    """
    rule = train_params.get('diag_weight_rule')
    if rule is None or (isinstance(rule, str) and rule.strip().lower() in ("", "none")):
        return None
    rule = str(rule).strip().lower()
    if rule not in DIAG_WEIGHT_RULES:
        raise ValueError(f"Unknown diag_weight_rule {rule!r}; expected one of {DIAG_WEIGHT_RULES} or None.")
    if to_bool(train_params.get('use_u_statistic', False)):
        raise ValueError("diag_weight_rule cannot be combined with use_u_statistic=True.")
    loss_name = train_params.get('loss_name')
    if loss_name is not None and str(loss_name).strip().lower() in ("u_statistic", "v_statistic"):
        raise ValueError(
            f"loss_name={loss_name!r} labels a plain U/V loss, but diag_weight_rule={rule!r} "
            "is set; use a distinct loss_name (e.g. 'diag_corrected')."
        )
    if rule == "fixed_alpha":
        alpha = train_params.get('diag_alpha')
        if alpha is None or float(alpha) < 0:
            raise ValueError("diag_weight_rule='fixed_alpha' requires diag_alpha >= 0.")
    return rule


def resolve_diag_tau(train_params: Dict[str, Any], n_train: int) -> Optional[float]:
    """
    Effective diagonal weight tau of the mini-batch NMMR loss
        L(B) = r_B^T K_off r_B / (b (b-1)) + tau * sum_{i in B} r_i^2 K_ii / b,
    whose expectation over uniformly drawn batches is R_U + tau * D.
    Returns None when the legacy U/V switch is in effect.

    n_train is the number of gradient-training samples of this fold.
    """
    rule = check_diag_weight_config(train_params)
    if rule is None:
        return None
    if rule == "corrected":
        if n_train < 2:
            raise ValueError("diag_weight_rule='corrected' needs at least 2 training samples.")
        return 1.0 / (n_train - 1)
    batch_size = int(train_params['batch_size'])
    if batch_size < 2:
        raise ValueError("diag_weight_rule='fixed_alpha' needs batch_size >= 2.")
    return float(train_params['diag_alpha']) / (batch_size - 1)


def check_full_pairing_config(train_params: Dict[str, Any]) -> bool:
    """
    Whether the training loss is the full-pairing V loss (train_params['full_pairing']):
    every batch row is paired with all gradient-training rows, so the expected
    batch loss and gradient are those of the full-sample V-statistic. It trains
    the V objective, so it cannot be combined with use_u_statistic, a diagonal
    rule or abs_u.
    """
    if not to_bool(train_params.get('full_pairing', False)):
        return False
    if to_bool(train_params.get('use_u_statistic', False)):
        raise ValueError("full_pairing cannot be combined with use_u_statistic=True.")
    if check_diag_weight_config(train_params) is not None:
        raise ValueError("full_pairing cannot be combined with a diag_weight_rule.")
    if to_bool(train_params.get('abs_u', False)):
        raise ValueError("full_pairing cannot be combined with abs_u.")
    loss_name = train_params.get('loss_name')
    if loss_name is not None and str(loss_name).strip().lower() == "u_statistic":
        raise ValueError("full_pairing trains the V objective; loss_name must not be 'U_statistic'.")
    if train_params.get('full_batch_rule') is not None:
        raise ValueError("full_pairing cannot be combined with full_batch_rule.")
    return True


# ---------------------------------------------------------------------------
# Full-batch V training (exact gradient of c * R_V, c = n_tr / (n_tr - 1))
# ---------------------------------------------------------------------------

FULL_BATCH_RULES = ("rw_aligned", "converge")
FULL_BATCH_SELECT = ("final", "best_val")
# Defaults of the "converge" rule; each can be overridden by the train_params key of the same name.
FULL_BATCH_DEFAULTS: Dict[str, Any] = {
    "fb_max_steps": 50000,     # step cap
    "fb_window": 1000,         # window of the relative-decrease check
    "fb_rel_tol": 1e-4,        # |relative change| of J over the window (a rise does not count as converged)
    "fb_grad_tol": 1e-3,       # full-gradient norm relative to its first-step value
    "fb_val_every": 10,        # steps between validation scores (recorded; used by select="best_val")
    "fb_lr_multiplier": 1.0,   # learning rate = frozen learning rate x this (Adam)
    "fb_optimizer": "adam",    # "adam" (the trainer's Adam) or "lbfgs" (strong-Wolfe L-BFGS, no learning rate)
    "fb_sched_patience": None, # Adam: scheduler patience in steps; None = scheduler_patience x ceil(n_tr/b)
    "fb_min_lr": None,         # Adam: scheduler floor; None = scheduler_min_lr
    "fb_lbfgs_history": 50,    # L-BFGS history size
}


def check_full_batch_config(train_params: Dict[str, Any]) -> Optional[str]:
    """
    Validate the full-batch V options and return the rule, or None when the
    trainer runs its usual mini-batch loop.

      full_batch_rule:   "rw_aligned" -- the mini-batch rules of the frozen config
                         (early stopping, ReduceLROnPlateau on the validation score,
                         epoch cap) counted in pseudo-epochs of ceil(n_tr / batch_size)
                         exact-gradient steps, with the device's precision (AMP on CUDA);
                         "converge" -- float32, no early stopping, the scheduler on the
                         training objective J, stopped by the numerical convergence
                         criterion (FULL_BATCH_DEFAULTS).
      full_batch_select: "final" (default) or "best_val" (the checkpoint with the lowest
                         validation score on the same trajectory); "converge" only.

    The loss is c * R_V with c = n_tr / (n_tr - 1), the expected NMMR-RW batch loss, so
    with the same weight decay both have the same training objective
    J = c * R_V + (lambda / 2) * ||theta||^2.
    """
    rule = train_params.get('full_batch_rule')
    if rule is None:
        if train_params.get('full_batch_select') is not None:
            raise ValueError("full_batch_select requires full_batch_rule.")
        return None
    rule = str(rule).strip().lower()
    if rule not in FULL_BATCH_RULES:
        raise ValueError(f"Unknown full_batch_rule {rule!r}; expected one of {FULL_BATCH_RULES}.")
    if to_bool(train_params.get('use_u_statistic', False)):
        raise ValueError("full_batch_rule cannot be combined with use_u_statistic=True.")
    if check_diag_weight_config(train_params) is not None:
        raise ValueError("full_batch_rule cannot be combined with a diag_weight_rule.")
    if to_bool(train_params.get('abs_u', False)):
        raise ValueError("full_batch_rule cannot be combined with abs_u.")
    if to_bool(train_params.get('full_pairing', False)):
        raise ValueError("full_batch_rule cannot be combined with full_pairing.")
    select = str(train_params.get('full_batch_select') or "final").strip().lower()
    if select not in FULL_BATCH_SELECT:
        raise ValueError(f"Unknown full_batch_select {select!r}; expected one of {FULL_BATCH_SELECT}.")
    if select != "final" and rule != "converge":
        raise ValueError("full_batch_select='best_val' is only defined for full_batch_rule='converge'.")
    return rule


def full_batch_options(train_params: Dict[str, Any]) -> Dict[str, Any]:
    """FULL_BATCH_DEFAULTS overridden by train_params, plus the selection rule."""
    out = {k: train_params.get(k, v) for k, v in FULL_BATCH_DEFAULTS.items()}
    out["fb_optimizer"] = str(out["fb_optimizer"]).strip().lower()
    if out["fb_optimizer"] not in ("adam", "lbfgs"):
        raise ValueError(f"Unknown fb_optimizer {out['fb_optimizer']!r}; expected 'adam' or 'lbfgs'.")
    out["fb_lbfgs_history"] = int(out["fb_lbfgs_history"])
    out["fb_max_steps"] = int(out["fb_max_steps"])
    out["fb_window"] = int(out["fb_window"])
    out["fb_val_every"] = int(out["fb_val_every"])
    for k in ("fb_rel_tol", "fb_grad_tol", "fb_lr_multiplier"):
        out[k] = float(out[k])
    if out["fb_max_steps"] < 1 or out["fb_window"] < 1 or out["fb_val_every"] < 1 or out["fb_lr_multiplier"] <= 0:
        raise ValueError(f"Invalid full-batch options: {out}.")
    out["select"] = str(train_params.get('full_batch_select') or "final").strip().lower()
    return out


def l2_value(nets) -> torch.Tensor:
    """(1/2) * sum of squared parameters over the given networks (Adam's weight_decay penalty without lambda)."""
    total = None
    for net in nets:
        for p in net.parameters():
            v = p.detach().float().pow(2).sum()
            total = v if total is None else total + v
    return 0.5 * total


def _full_grad_sq(nets, l2: float) -> torch.Tensor:
    """Squared norm of grad(c * R_V) + lambda * theta, as a 0-d tensor (no device sync)."""
    total = None
    for net in nets:
        for p in net.parameters():
            g = p.grad.detach().float() if p.grad is not None else torch.zeros_like(p, dtype=torch.float32)
            v = (g + l2 * p.detach().float()).pow(2).sum()
            total = v if total is None else total + v
    return total


def _full_grad_norm(nets, l2: float) -> float:
    """Norm of grad(c * R_V) + lambda * theta: Adam adds the weight decay inside step(), so .grad lacks it."""
    return math.sqrt(float(_full_grad_sq(nets, l2).item()))


def run_full_batch(nets, optimizers, objective, val_score, *, rule: str, steps_per_epoch: int,
                   train_params: Dict[str, Any], l2: float, use_amp: bool, scaler, grad_clip_norm,
                   min_delta: float) -> Dict[str, Any]:
    """
    Exact-gradient training loop shared by the NMMR H and Q trainers.

    nets / optimizers: parallel lists (Q: one network and one Adam per arm).
    objective(): the training loss c * R_V summed over nets (a scalar tensor with gradients);
                 it is called inside autocast when use_amp.
    val_score(): the checkpoint criterion on the validation split (float; called under no_grad).
    min_delta: the trainer's early-stopping min_delta (its own default when the config has none).

    Leaves the networks at the selected parameters and returns a dict of what happened
    (see the keys at the end).
    """
    params_all = [p for net in nets for p in net.parameters()]

    def take_states():
        return [copy.deepcopy(net.state_dict()) for net in nets]

    def load_states(states):
        for net, st in zip(nets, states):
            net.load_state_dict(st)

    def score_now():
        for net in nets:
            net.eval()
        with torch.no_grad():
            v = float(val_score())
        for net in nets:
            net.train()
        return v

    def clip_grads():
        if grad_clip_norm is not None:
            torch.nn.utils.clip_grad_norm_(params_all, grad_clip_norm)

    sched_factor = train_params.get('scheduler_factor', 0.5)
    sched_min_lr = train_params.get('scheduler_min_lr', 1e-6)
    use_scheduler = to_bool(train_params.get('use_scheduler', True))
    val_curve: List[float] = []
    n_nonfinite_train = n_nonfinite_val = n_lr_reductions = 0
    for net in nets:
        net.train()

    if rule == "rw_aligned":
        n_epochs = int(train_params['n_epochs'])
        patience = train_params.get('patience', 20)
        use_early_stopping = to_bool(train_params.get('use_early_stopping', True))
        schedulers = [torch.optim.lr_scheduler.ReduceLROnPlateau(
            opt, mode='min', factor=sched_factor, patience=train_params.get('scheduler_patience', 5),
            min_lr=sched_min_lr) for opt in optimizers] if use_scheduler else []
        best, best_states, best_epoch, counter = None, None, None, 0
        stop_reason, last_epoch, n_steps = "max_epochs", -1, 0
        for epoch in range(n_epochs):
            last_epoch = epoch
            for _ in range(steps_per_epoch):
                for opt in optimizers:
                    opt.zero_grad()
                with torch.amp.autocast(device_type='cuda', enabled=use_amp):
                    loss = objective()
                if not math.isfinite(float(loss.detach().item())):
                    n_nonfinite_train += 1
                if scaler is not None:
                    scaler.scale(loss).backward()
                    if grad_clip_norm is not None:
                        for opt in optimizers:
                            scaler.unscale_(opt)
                        clip_grads()
                    for opt in optimizers:
                        scaler.step(opt)
                    scaler.update()
                else:
                    loss.backward()
                    clip_grads()
                    for opt in optimizers:
                        opt.step()
                n_steps += 1
            score = score_now()
            val_curve.append(score)
            if not math.isfinite(score):
                n_nonfinite_val += 1
                continue
            if schedulers:
                lr_before = optimizers[0].param_groups[0]['lr']
                for sch in schedulers:
                    sch.step(score)
                if optimizers[0].param_groups[0]['lr'] < lr_before:
                    n_lr_reductions += 1
            if best is None or score < best - min_delta:
                best, best_states, best_epoch, counter = score, take_states(), epoch, 0
            else:
                counter += 1
                if use_early_stopping and counter >= patience:
                    stop_reason = "early_stopping"
                    break
        restored = best_states is not None
        if restored:
            load_states(best_states)
        else:
            stop_reason = "no_valid_checkpoint"
        return {"best_index": best_epoch if restored else 0, "best_val_score": best, "last_index": last_epoch,
                "stop_reason": stop_reason, "stopped_early": stop_reason == "early_stopping",
                "best_state_restored": restored, "n_steps": n_steps, "n_lr_reductions": n_lr_reductions,
                "final_lr": optimizers[0].param_groups[0]['lr'], "val_curve": val_curve,
                "n_nonfinite_train": n_nonfinite_train, "n_nonfinite_val": n_nonfinite_val,
                "fb_rel_decrease": None, "fb_grad_ratio": None}

    if rule != "converge":
        raise ValueError(f"Unknown full_batch_rule {rule!r}.")
    opts = full_batch_options(train_params)
    lbfgs = None
    if opts["fb_optimizer"] == "lbfgs":
        # One L-BFGS iteration (strong-Wolfe line search) per step on J with the L2 term written
        # into the closure; the trainer's Adam optimizers and the scheduler are not used.
        lbfgs = torch.optim.LBFGS(params_all, lr=1.0, max_iter=1, history_size=opts["fb_lbfgs_history"],
                                  line_search_fn="strong_wolfe", tolerance_grad=0.0, tolerance_change=0.0)
        schedulers = []
    else:
        for opt in optimizers:
            for g in opt.param_groups:
                g['lr'] = g['lr'] * opts["fb_lr_multiplier"]
        sched_patience = (int(opts["fb_sched_patience"]) if opts["fb_sched_patience"] is not None
                          else int(train_params.get('scheduler_patience', 5)) * steps_per_epoch)
        floor = float(opts["fb_min_lr"]) if opts["fb_min_lr"] is not None else sched_min_lr
        schedulers = [torch.optim.lr_scheduler.ReduceLROnPlateau(
            opt, mode='min', factor=sched_factor, patience=sched_patience, min_lr=floor)
            for opt in optimizers] if use_scheduler else []

    def lbfgs_closure():
        lbfgs.zero_grad()
        total = objective() + l2 * 0.5 * sum(p.float().pow(2).sum() for p in params_all)
        total.backward()
        return total
    window = deque(maxlen=opts["fb_window"] + 1)
    g0 = None
    rel = grad_ratio = None
    best, best_states, best_step = None, None, None
    stop_reason, step = "max_steps", -1
    for step in range(opts["fb_max_steps"]):
        if lbfgs is not None:
            # J before the step; the gradient left by the last closure call (it already includes lambda*theta).
            j = float(lbfgs.step(lbfgs_closure).detach().item())
            gnorm = math.sqrt(max(float(_full_grad_sq(nets, 0.0).item()), 0.0))
            if g0 is None:
                g0 = gnorm if gnorm > 0 else 1.0
            if not math.isfinite(j):
                n_nonfinite_train += 1
                stop_reason = "nonfinite"
                break
        else:
            for opt in optimizers:
                opt.zero_grad()
            loss = objective()
            loss.backward()
            # One device sync per step: J (with the L2 term) and the full-gradient norm together.
            j, gsq = torch.stack([loss.detach().float() + l2 * l2_value(nets), _full_grad_sq(nets, l2)]).tolist()
            gnorm = math.sqrt(max(gsq, 0.0))
            if g0 is None:
                g0 = gnorm if gnorm > 0 else 1.0
            if not math.isfinite(j):
                n_nonfinite_train += 1
                stop_reason = "nonfinite"
                break
            clip_grads()
            for opt in optimizers:
                opt.step()
        if schedulers:
            lr_before = optimizers[0].param_groups[0]['lr']
            for sch in schedulers:
                sch.step(j)
            if optimizers[0].param_groups[0]['lr'] < lr_before:
                n_lr_reductions += 1
        window.append(j)
        grad_ratio = gnorm / g0
        if step % opts["fb_val_every"] == 0:
            score = score_now()
            val_curve.append(score)
            if not math.isfinite(score):
                n_nonfinite_val += 1
            elif opts["select"] == "best_val" and (best is None or score < best):
                best, best_states, best_step = score, take_states(), step
        if len(window) == window.maxlen:
            rel = (window[0] - window[-1]) / max(abs(window[0]), 1e-12)
            # |rel|: J must be flat over the window; a negative rel (J rose, e.g. Adam oscillating)
            # is not convergence. fb_rel_decrease keeps the signed value.
            if abs(rel) < opts["fb_rel_tol"] and grad_ratio < opts["fb_grad_tol"]:
                stop_reason = "converged"
                break
    restored = True
    best_index = step
    if opts["select"] == "best_val":
        if best_states is not None:
            load_states(best_states)
            best_index = best_step
        else:
            restored = False
    return {"best_index": best_index, "best_val_score": best, "last_index": step, "stop_reason": stop_reason,
            "stopped_early": False, "best_state_restored": restored, "n_steps": step + 1,
            "n_lr_reductions": n_lr_reductions,
            "final_lr": float("nan") if lbfgs is not None else optimizers[0].param_groups[0]['lr'],
            "val_curve": val_curve, "n_nonfinite_train": n_nonfinite_train, "n_nonfinite_val": n_nonfinite_val,
            "fb_rel_decrease": rel, "fb_grad_ratio": grad_ratio}


CHECKPOINT_CRITERIA = ("u_statistic", "training_loss")


def resolve_checkpoint_criterion(train_params: Dict[str, Any]) -> str:
    """
    Validation score used for early stopping, the LR scheduler and best-checkpoint
    selection.

      "u_statistic"   (default): the held-out U-statistic moment risk under the
                      candidate's own training kernel, for every training
                      objective. It is unbiased for the population risk; the
                      V-statistic adds a residual-variance term D/m that acts as
                      another diagonal penalty.
      "training_loss" (legacy):  the candidate's own training loss (U, V or the
                      diagonal-weighted loss) on the validation split, i.e. the
                      behaviour before this option existed.

    For U-statistic training both choices give bit-identical scores.
    """
    value = train_params.get('checkpoint_criterion', 'u_statistic')
    value = str(value).strip().lower()
    if value not in CHECKPOINT_CRITERIA:
        raise ValueError(f"Unknown checkpoint_criterion {value!r}; expected one of {CHECKPOINT_CRITERIA}.")
    return value


def read_output_clip(train_params, key):
    """
    Optional output-clipping level from train_params[key].
    None (or a missing key) disables clipping; otherwise a positive float.
    """
    value = train_params.get(key)
    if value is None:
        return None
    value = float(value)
    if not value > 0:
        raise ValueError(f"{key} must be a positive number or None, got {value!r}.")
    return value


def output_clip_levels(n: int, q_base: float = 10.0, h_base: float = 20.0, n_ref: int = 500) -> Tuple[float, float]:
    """
    Output-clipping levels for sample size n:
        B_q = q_base * log(n) / log(n_ref),   B_h = h_base * sqrt(log(n) / log(n_ref)).
    They grow slowly with n (the theory needs B_n -> infinity) and are chosen
    to be inactive on the S1 scenario for n >= n_ref. The caller passes them
    to the trainers as train_params["q_output_clip"] / ["h_output_clip"].
    """
    if n < 2:
        raise ValueError("output_clip_levels needs n >= 2.")
    ratio = math.log(n) / math.log(n_ref)
    return q_base * ratio, h_base * math.sqrt(ratio)


OUTPUT_CLIP_RULES = ("sample_size",)


def resolve_output_clip_rule(train_params: Dict[str, Any], n: int) -> Dict[str, Any]:
    """
    Resolve train_params['output_clip_rule'] into the numeric clip keys.

    "sample_size" sets q_output_clip / h_output_clip to output_clip_levels(n),
    the rule the formal protocol applies to the clipped methods, with n the
    size of the dataset being cross-fitted (the pilot dataset during HPO, the
    repetition's training sample in the formal runs). It is used by HPO, where
    one config is evaluated on datasets of several sizes. Without the key the
    params are returned unchanged. An explicit numeric clip key wins over the rule.
    """
    rule = train_params.get('output_clip_rule')
    if rule is None:
        return train_params
    rule = str(rule).strip().lower()
    if rule not in OUTPUT_CLIP_RULES:
        raise ValueError(f"Unknown output_clip_rule {rule!r}; expected one of {OUTPUT_CLIP_RULES}.")
    b_q, b_h = output_clip_levels(n)
    resolved = {k: v for k, v in train_params.items() if k != 'output_clip_rule'}
    resolved.setdefault('q_output_clip', b_q)
    resolved.setdefault('h_output_clip', b_h)
    return resolved


def check_loss_name_matches_u_statistic(train_params: Dict[str, Any]) -> None:
    """
    Guard against a config where `loss_name` and `use_u_statistic` disagree
    about whether this run is U-statistic or V-statistic (e.g. loss_name=
    "U_statistic" but use_u_statistic=false). Raises on mismatch instead of
    silently training with one and labeling/logging with the other.
    """
    loss_name = train_params.get('loss_name')
    use_u_statistic = to_bool(train_params.get('use_u_statistic', False))
    if loss_name is None:
        return
    loss_name_lower = str(loss_name).strip().lower()
    if loss_name_lower not in ("u_statistic", "v_statistic"):
        return
    expects_u = loss_name_lower == "u_statistic"
    if expects_u != use_u_statistic:
        raise ValueError(
            f"Config inconsistency: loss_name={loss_name!r} implies "
            f"use_u_statistic={expects_u}, but use_u_statistic={use_u_statistic} was given."
        )


@dataclass
class TrainResult:
    """
    Structured outcome of one Trainer.train() call, returned alongside the
    trained model so callers (cross-fitting, HPO, standalone training) can
    inspect how training actually went instead of parsing console output.
    """
    best_epoch: int = 0
    best_val_score: Optional[float] = None
    last_epoch: int = 0
    stopped_early: bool = False
    stop_reason: str = "max_epochs"  # "max_epochs" | "early_stopping" | "no_valid_checkpoint"
    n_lr_reductions: int = 0
    final_learning_rate: Optional[float] = None
    train_seconds: float = 0.0
    best_state_restored: bool = False
    n_nonfinite_train: int = 0
    n_nonfinite_val: int = 0
    kernel_bandwidth: Optional[float] = None
    seed: Optional[int] = None
    # Optimizer steps actually taken (H: one network; Q: one count per arm).
    n_steps: int = 0
    n_steps_arm0: Optional[int] = None
    n_steps_arm1: Optional[int] = None
    # Validation score of every epoch (the checkpoint criterion), in order.
    val_curve: Optional[List[float]] = None
    # Only for the absolute-value U loss (abs_u=True); see abs_u_trace.
    abs_u_diagnostics: Optional[Dict[str, Any]] = None
    # Full-batch V runs and the training-objective record (record_train_objective); see extra_trace.
    extra_diagnostics: Optional[Dict[str, Any]] = None


def abs_u_trace(train_result: Optional["TrainResult"]) -> Dict[str, Any]:
    """Per-fold diagnostics of an abs-U fit (empty for every other loss)."""
    if train_result is None or not train_result.abs_u_diagnostics:
        return {}
    return dict(train_result.abs_u_diagnostics)


# Numeric per-fold keys of TrainResult.extra_diagnostics (the simulation protocol stores them
# with the predictions as h_<key> / q_<key>).
EXTRA_DIAGNOSTIC_KEYS: Tuple[str, ...] = (
    "fb_steps", "fb_rel_decrease", "fb_grad_ratio", "fb_final_lr", "fb_lr_multiplier",
    "train_rv", "train_ru", "train_j",
)


def reshuffle_global_rng(offset: Optional[int]) -> None:
    """
    Reseed the global torch RNG from its current state and `offset` (train_params
    'reshuffle_offset'). Called by the trainers after the networks are initialized,
    it changes only the mini-batch order of the shuffled DataLoader (which draws from
    the global RNG), not the initialization or the inner validation split. None: no-op.
    """
    if offset is None:
        return
    drawn = int(torch.randint(0, 2 ** 31 - 1, (1,)).item())
    torch.manual_seed((drawn * 1000003 + int(offset)) % (2 ** 63 - 1))


def extra_trace(train_result: Optional["TrainResult"]) -> Dict[str, Any]:
    """Per-fold full-batch / training-objective diagnostics (empty when none were recorded)."""
    if train_result is None or not train_result.extra_diagnostics:
        return {}
    return dict(train_result.extra_diagnostics)


def read_grad_clip_norm(train_params: Dict[str, Any]) -> Optional[float]:
    """Optional gradient-norm clipping threshold; None (default) leaves training unchanged."""
    value = train_params.get('grad_clip_norm')
    if value is None:
        return None
    value = float(value)
    if not value > 0:
        raise ValueError(f"grad_clip_norm must be positive, got {value}.")
    return value


def training_trace(train_result: "TrainResult", train_params: Dict[str, Any]) -> Dict[str, Any]:
    """
    Extra per-fold diagnostics, only when train_params['record_training_trace']
    is true (so existing outputs keep their columns): optimizer steps and the
    validation curve (as a list; callers that write CSVs should store it apart).
    """
    if not to_bool(train_params.get('record_training_trace', False)):
        return {}
    out: Dict[str, Any] = {"n_steps": train_result.n_steps, "last_epoch": train_result.last_epoch,
                           "val_curve": list(train_result.val_curve or [])}
    if train_result.n_steps_arm0 is not None:
        out["n_steps_arm0"] = train_result.n_steps_arm0
        out["n_steps_arm1"] = train_result.n_steps_arm1
    return out


def _locate_split_file(
    base_path: Path,
    explicit_name: Optional[str],
    fallback_names: List[str],
) -> Optional[Path]:

    candidates: List[str] = []
    if explicit_name:
        candidates.append(explicit_name)
    candidates.extend(fallback_names)

    for name in candidates:
        candidate_path = base_path / name
        if candidate_path.exists():
            return candidate_path
    return None


def _parse_optuna_space(
    train_params: Dict[str, Any],
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """
    将 train_params 拆分为 固定的 (base) 和 可变的 (search_space)。
    """
    base_params = {}
    search_space = {}
    for key, value in train_params.items():
        if isinstance(value, dict) and "type" in value:
            # 这是一个 Optuna 搜索参数
            search_space[key] = value
        else:
            # 这是一个固定的基础参数
            base_params[key] = value
    return base_params, search_space


def _suggest_from_trial(
    trial, param_name: str, config: Dict[str, Any]
) -> Any:
    param_type = config["type"]
    if param_type == "categorical":
        return trial.suggest_categorical(param_name, config["choices"])
    elif param_type == "float":
        return trial.suggest_float(
            param_name,
            config["low"],
            config["high"],
            log=config.get("log", False),
        )
    elif param_type == "int":
        return trial.suggest_int(
            param_name,
            config["low"],
            config["high"],
            step=config.get("step", 1),
        )
    else:
        raise ValueError(f"未知的 Optuna 参数类型: {param_type}")


def _get_a_labels(dataset, indices) -> np.ndarray:
    """
    取出给定 indices 对应的处理变量 A,展平为一维 numpy 数组,供分层抽样使用。
    """
    index_tensor = torch.as_tensor(indices, dtype=torch.long)
    return dataset.A[index_tensor].detach().cpu().numpy().reshape(-1)


def _stratified_kfold_split(dataset, n_splits: int, seed: int) -> List[Tuple[np.ndarray, np.ndarray]]:
    """
    按 dataset.A 分层的 K-fold 划分,用法与 KFold(...).split(...) 一致,
    返回 (train_idx, val_idx) 的列表。
    某个 A 取值样本数不足以分层时(每类样本数需 >= n_splits),回退到普通 KFold。
    """
    indices = np.arange(len(dataset))
    a_labels = _get_a_labels(dataset, indices)
    try:
        splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        return list(splitter.split(indices, a_labels))
    except ValueError:
        splitter = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
        return list(splitter.split(indices))


def _stratified_index_split(dataset,
                            indices,
                            val_fraction: float,
                            seed: int) -> Tuple[np.ndarray, np.ndarray]:
    """
    Split `indices` into (train_idx, val_idx), stratified by dataset.A so the
    A=0/A=1 ratio in each half matches the ratio in `indices` overall, with
    `val_fraction` of the samples going to val_idx. Falls back to a plain
    random split when stratification isn't possible (too few samples of some
    treatment level to stratify).
    """
    if len(indices) == 0:
        raise ValueError("Cannot split an empty set of indices.")

    indices_arr = np.asarray(indices)

    try:
        a_labels = _get_a_labels(dataset, indices_arr)
        train_idx, val_idx = train_test_split(
            indices_arr, test_size=val_fraction, random_state=seed, stratify=a_labels,
        )
    except ValueError:
        rng = np.random.RandomState(seed)
        shuffled = indices_arr.copy()
        rng.shuffle(shuffled)
        split = max(1, int((1 - val_fraction) * len(shuffled)))
        train_idx = shuffled[:split]
        val_idx = shuffled[split:] if split < len(shuffled) else shuffled[:split]

    return train_idx, val_idx


def _build_loaders_for_fold(dataset,
                            indices: List[int],
                            batch_size: int,
                            seed: int):
    """
    将 fold 内部再划分为 train/val(按处理变量 A 分层抽样,保证 train/val 中
    A=0/A=1 的比例与原 fold 整体比例一致),以便 cross-fitting 阶段训练。
    某个 A 取值样本数过少无法分层时,回退到纯随机切分。
    """
    train_idx, val_idx = _stratified_index_split(dataset, indices, val_fraction=0.2, seed=seed)

    train_idx = train_idx.tolist()
    val_idx = val_idx.tolist()

    train_loader = DataLoader(
        dataset=Subset(dataset, train_idx),
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
    )
    val_loader = DataLoader(
        dataset=Subset(dataset, val_idx),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )
    return train_loader, val_loader


def nested_hpo_fold_split(
    dataset,
    n_splits: int,
    seed: int,
    earlystop_val_fraction: float = 0.1,
) -> List[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """
    Three-way nested split for HPO.

    For each of `n_splits` outer folds (stratified by A):
      - score_k: the held-out ~1/n_splits of the data. Used ONLY to compute
        this candidate's final HPO score; it never enters this candidate's
        gradient training or early stopping.
      - develop_k: the remaining folds, itself split (stratified by A) into
          - gradient_train_k (~1 - earlystop_val_fraction of develop_k):
            gradient updates and the frozen kernel bandwidth come from here.
          - earlystop_val_k (~earlystop_val_fraction of develop_k): used for
            the scheduler and early-stopping/best-epoch selection.

    All candidates evaluated with the same (dataset, n_splits, seed) get an
    identical split, so comparisons between candidates are not confounded by
    different fold assignments.

    Returns a list of (gradient_train_idx, earlystop_val_idx, score_idx),
    one tuple per outer fold.
    """
    outer_splits = _stratified_kfold_split(dataset, n_splits, seed)
    nested = []
    for fold_idx, (develop_idx, score_idx) in enumerate(outer_splits, start=1):
        gradient_train_idx, earlystop_val_idx = _stratified_index_split(
            dataset, develop_idx, val_fraction=earlystop_val_fraction, seed=seed + fold_idx,
        )
        nested.append((gradient_train_idx, earlystop_val_idx, score_idx))
    return nested


def weighted_fold_mean(scores: List[float], sizes: List[int]) -> float:
    """Sample-size-weighted mean of per-fold HPO scores."""
    scores_arr = np.asarray(scores, dtype=float)
    sizes_arr = np.asarray(sizes, dtype=float)
    return float(np.sum(sizes_arr * scores_arr) / np.sum(sizes_arr))


def fold_score_dispersion(scores: List[float]) -> Tuple[float, float]:
    """
    Cross-fold standard deviation and standard error of a candidate's
    per-fold HPO scores.
    """
    scores_arr = np.asarray(scores, dtype=float)
    if len(scores_arr) <= 1:
        return 0.0, 0.0
    sd = float(np.std(scores_arr, ddof=1))
    se = sd / math.sqrt(len(scores_arr))
    return sd, se


def insufficient_treatment_groups_reason(
    dataset,
    labeled_index_sets: Dict[str, np.ndarray],
    min_per_group: int = 1,
) -> Optional[str]:
    """
    A treatment group with too few samples in a fold is a pre-specified HPO
    trial failure. Checks every named
    index set (e.g. {"gradient_train": ..., "earlystop_val": ..., "score": ...})
    for at least `min_per_group` samples of each treatment level; returns a
    human-readable reason for the first violation found, or None if all are OK.
    """
    for label, idx in labeled_index_sets.items():
        if len(idx) == 0:
            return f"{label}_empty"
        a_labels = _get_a_labels(dataset, idx)
        n0 = int((a_labels < 0.5).sum())
        n1 = int((a_labels > 0.5).sum())
        if n0 < min_per_group or n1 < min_per_group:
            return f"{label}_insufficient_treatment_groups(n0={n0}, n1={n1})"
    return None


def fold_control_seeds(study_seed: int, fold_idx: int) -> Tuple[int, int]:
    """
    Round 1 Optuna trials: every trial evaluated on the same fold must use the
    SAME model-initialization seed and the SAME DataLoader shuffle seed,
    derived only from (study_seed, fold_idx) -- never trial.number -- so a
    trial's score differs because of its hyperparameters, not because of a
    different random draw.

    Returns two INDEPENDENT seeds (not one reused for both roles) because
    model init consumes a variable amount of global RNG state depending on
    network_depth/network_width; if the shuffle order were taken from
    whatever global RNG state is left after init, a deeper network's
    initialization would silently shift the DataLoader's shuffle order even
    though fold_idx (and thus the intended shuffle seed) is the same.
    """
    bundle = make_seed_bundle(study_seed, fold_idx)
    return bundle.init_seed, bundle.data_seed


def build_fold_record(
    fold_idx: int,
    init_seed: Optional[int],
    shuffle_seed: Optional[int],
    params: Dict[str, Any],
    score: float,
    train_result: Optional[TrainResult],
    failure_reason: Optional[str] = None,
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    One row of the Round 1 / Round 2 HPO record. `train_result` is None when the fold failed before
    training produced any result (e.g. insufficient treatment groups).
    """
    record: Dict[str, Any] = {
        "fold_id": fold_idx,
        "init_seed": init_seed,
        "shuffle_seed": shuffle_seed,
        **{f"param.{k}": v for k, v in params.items()},
        "score": score,
        "failure_reason": failure_reason,
    }
    if train_result is not None:
        record.update({
            "best_epoch": train_result.best_epoch,
            "best_val_score": train_result.best_val_score,
            "last_epoch": train_result.last_epoch,
            "stopped_early": train_result.stopped_early,
            "stop_reason": train_result.stop_reason,
            "best_state_restored": train_result.best_state_restored,
            "n_lr_reductions": train_result.n_lr_reductions,
            "final_learning_rate": train_result.final_learning_rate,
            "kernel_bandwidth": train_result.kernel_bandwidth,
            "train_seconds": train_result.train_seconds,
            "n_nonfinite_train": train_result.n_nonfinite_train,
            "n_nonfinite_val": train_result.n_nonfinite_val,
            **abs_u_trace(train_result),
        })
    if extra:
        record.update(extra)
    return record


def pick_simplest_within_one_se(candidates: List[Dict[str, Any]],
                                bandwidth_key: Optional[str] = None) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """
    Generic one-standard-error selection rule over a plain list of candidate dicts
    (not tied to Optuna) each carrying at least: `value`, `fold_se`,
    `network_depth`, `network_width`, `l2_penalty`, `total_train_seconds`.

    Rule:
      1. lambda_min = the candidate with the lowest (best) `value`.
      2. SE_min = lambda_min's `fold_se`.
      3. Among candidates with `value` <= lambda_min["value"] + SE_min, pick
         the "simplest": shallower network -> narrower network -> stronger
         L2 (larger l2_penalty) -> shorter total training time as the final
         tie-break. With `bandwidth_key` set (a searched kernel bandwidth
         multiplier), a larger bandwidth (smoother kernel) is preferred right
         after width; without it the order is unchanged.

    Returns (selected, best): `best` is the pure-minimum candidate, kept for audit.
    """
    if not candidates:
        raise RuntimeError("No candidates to select from.")

    best = min(candidates, key=lambda c: c["value"])
    se_min = best.get("fold_se", 0.0) or 0.0
    threshold = best["value"] + se_min

    within_band = [c for c in candidates if c["value"] <= threshold]

    def simplicity_key(c):
        bandwidth = (-(c.get(bandwidth_key, 0.0) or 0.0),) if bandwidth_key else ()
        return (
            c.get("network_depth", float("inf")),
            c.get("network_width", float("inf")),
            *bandwidth,  # larger bandwidth (smoother kernel) sorts first
            -(c.get("l2_penalty", 0.0) or 0.0),  # larger l2_penalty (stronger) sorts first
            c.get("total_train_seconds", float("inf")),
        )

    selected = min(within_band, key=simplicity_key)
    return selected, best


def select_one_se_candidate(study):
    """
    Apply the one-standard-error candidate selection rule
    to a completed Optuna study -- a thin Optuna-specific wrapper around
    `pick_simplest_within_one_se`.

    Expects every COMPLETE trial to carry these user attrs (set by the
    objective() in nmmr_q_experiments.py / nmmr_h_experiments.py):
    `fold_se`, `network_depth`, `network_width`, `l2_penalty`,
    `total_train_seconds`.

    Returns (selected_trial, best_trial): `best_trial` is the pure-minimum
    trial, kept for audit.
    """
    import optuna  # local import: only HPO selection needs this, not every caller of this module

    completed = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    if not completed:
        raise RuntimeError("No completed HPO trials to select a candidate from.")

    by_number = {t.number: t for t in completed}
    candidates = [
        {"value": t.value, "_trial_number": t.number, **t.user_attrs}
        for t in completed
    ]
    selected, best = pick_simplest_within_one_se(candidates)
    return by_number[selected["_trial_number"]], by_number[best["_trial_number"]]


def finite_valued_trials(study) -> List[Any]:
    """
    `inf`/`NaN`/non-COMPLETE trials must
    never participate in ranking -- a trial that returned +inf from a
    pre-specified failure condition is still Optuna-COMPLETE, so filtering
    on state alone is not enough.
    """
    import optuna
    import math

    completed = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    return [t for t in completed if t.value is not None and math.isfinite(t.value)]


class NoFiniteRound1TrialError(RuntimeError):
    """
    Every Round 1 trial for this study was non-finite (+inf from a
    pre-specified failure condition) or never reached Optuna's COMPLETE
    state. Raised before one-SE/top-k selection runs, and distinct from a
    Round 2 failure.
    """


class NoFiniteRound2CandidateError(RuntimeError):
    """
    Every Round 2 top-k candidate failed (value=inf) after multi-seed
    re-evaluation. Distinct from NoFiniteRound1TrialError so
    run_pilot_protocol.py can report round1_failed vs round2_failed
    correctly instead of lumping every RuntimeError together.
    """


def summarize_trial_failure_reasons(trials) -> Dict[str, int]:
    """
    Count each distinct `failure_reason` user attr across `trials` (Optuna
    Trial objects), falling back to the trial's own state name for a trial
    that has no failure_reason recorded (e.g. it errored out entirely
    before the per-fold try/except could set one). Used to report WHY a
    Round 1 study had no finite trial, instead of just that it didn't.
    """
    reason_counts: Dict[str, int] = {}
    for t in trials:
        reason = t.user_attrs.get("failure_reason") or f"trial_state_{t.state.name}"
        reason_counts[reason] = reason_counts.get(reason, 0) + 1
    return reason_counts


def select_top_k_candidates(study, k: int = 5) -> List[Any]:
    """
    Rank Round 1's finite-valued completed trials (see finite_valued_trials)
    by raw mean held-out score (no SE band; that applies only to the final
    selection) and keep the best `k` to carry into Round 2's multi-seed
    re-evaluation.
    """
    return sorted(finite_valued_trials(study), key=lambda t: t.value)[:k]


def _build_dataset_view(dataset, indices: List[int]):
    """
    创建仅包含所选索引的“视图”，以便 trainer.predict 可以像操作完整数据集一样使用。
    """
    if len(indices) == 0:
        raise ValueError("评估折没有样本。")
    reference_tensor = getattr(dataset, 'X', getattr(dataset, 'A', None))
    base_device = reference_tensor.device if isinstance(reference_tensor, torch.Tensor) else torch.device('cpu')
    default_dtype = reference_tensor.dtype if isinstance(reference_tensor, torch.Tensor) else torch.float32
    index_tensor = torch.as_tensor(indices, device=base_device, dtype=torch.long)
    view = type('DatasetView', (), {})()

    target_len = len(indices)

    for attr in ['X', 'A', 'Z', 'W', 'U', 'Y']:
        tensor = getattr(dataset, attr, None)
        if tensor is not None:
            try:
                setattr(view, attr, tensor.index_select(0, index_tensor))
            except RuntimeError:
                setattr(view, attr, torch.zeros((target_len, 1), device=base_device, dtype=default_dtype))
        else:
            setattr(view, attr, torch.zeros((target_len, 1), device=base_device, dtype=default_dtype))

    return view
