"""
Shared SGD protocol for P0/E1/E2: scenario dispatch, repetition seeds, the
A-stratified fold plan shared by every method, method dispatch (plain
functions), effect and bridge-error computation, and the result files below.
It never tunes hyperparameters; Optuna runs only in scripts/run_pilot_protocol.py.

Methods:
  oracle               analytical true bridges of the scenario, no fitting
  parametric_proximal  correctly specified linear H / exponential-tilt Q,
                       fit per fold (src/models/LINEAR/linear_model.py)
  nmmr_*               neural MMR bridges from FrozenConfigs (see NMMR_METHODS)
  ls                   naive OLS H/Q baseline, in two propensity variants
                       (oracleP, cfP), each its own row
  ls_qf                as ls, on a fixed 14-column quadratic feature expansion
  2sls                 two-stage least squares: W instrumented by Z for H,
                       Z instrumented by W for Q; predictions use the actual W/Z

Saved inputs and predictions are enough to recompute POR/PIPW/PDR and the
test-set bridge moments without retraining.

Output layout:

    results/<run_id>/
    ├── run_config.json
    ├── common/
    │   ├── repetitions.csv
    │   ├── folds.csv
    │   ├── fold_diagnostics.csv       (per-fold H/Q training diagnostics)
    │   ├── failures.csv
    │   └── prediction_inputs/
    │       └── {scenario}_n{n}_rep{repetition:04d}.npz
    │           (train/test Y,A,Z,W,X1,X2 -- ONE per (scenario,n,repetition),
    │           shared by every method; never the DataFrame, model weights,
    │           U, epoch logs, or GPU/CPU info)
    ├── predictions/{scenario}/n{n}/rep{repetition:04d}/
    │   ├── {method}.npz               (no-variant methods)
    │   └── {method}__{variant}.npz    (ls/ls_qf/2sls's oracleP/cfP)
    │       (h_observed_oof, h0_oof, h1_oof, q_observed_oof, h0_test,
    │       h1_test, q0_test, q1_test -- ONE per successful
    │       (scenario,n,repetition,method,variant); a failed method never
    │       gets one)
    ├── e1/
    │   └── bridge_results.csv         (also carries h/q_moment_l2/linf)
    └── e2/
        └── effect_results.csv         (also carries h/q_train_seconds,
                                         evaluation_seconds, total_seconds)

No resume/checkpoint support: `ensure_run_config` refuses to run into an
`output_dir` that already has a `run_config.json`, so every real run must
use a brand-new `output_dir`. If a run is interrupted or fails outright,
delete that incomplete output_dir and start over from scratch (see
README's "SGD P0/E1/E2 实验运行规则") -- this module never reads back its
own previous CSV rows to decide what to skip or repair. A method's result
is only ever written once BOTH its bridge and effect metrics, and every
required value (OOF/test predictions, POR/PIPW/PDR, bridge MSE, held-out
moment risk), are finite -- NonFiniteResultError routes it to
common/failures.csv instead, and that one method's failure does not stop
the rest of the run.
"""
import hashlib
import json
import time
import warnings
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

from src.data.ate.data_class import SGDDataset
from src.models.experiment_common import EXTRA_DIAGNOSTIC_KEYS, _get_a_labels, output_clip_levels
from src.models.hpo_protocol import (
    FrozenConfig,
    _dataframe_sha256,
    _get_git_commit,
    validate_frozen_config,
    validate_method_ids,
)
from src.utils import get_device, make_seed_bundle

from .effects import (
    H_MOMENT_FEATURE_NAMES,
    Q_MOMENT_FEATURE_NAMES,
    compute_bridge_mae,
    compute_bridge_mse,
    compute_effect_scores,
    compute_h_test_moments,
    compute_q_distribution_diagnostics,
    compute_q_test_moments,
)
from .scenarios import ScenarioSpec, get_scenario

ALLOWED_METHODS: Tuple[str, ...] = (
    "oracle", "parametric_proximal", "nmmr_u", "nmmr_v", "nmmr_c", "nmmr_u_clip", "nmmr_v_clip",
    "nmmr_c_noclip", "nmmr_abs_uq", "nmmr_c_tuned", "nmmr_vfull",
    "nmmr_vfb_a", "nmmr_vfb_b", "nmmr_vfb_bval", "nmmr_vfb_b_lr3", "nmmr_vfb_b_lr10",
    "nmmr_vfb_b_lbfgs", "nmmr_vfb_b_slow", "nmmr_c_rec", "nmmr_c_reshuffle", "ls", "ls_qf", "2sls",
)
# Neural MMR methods. nmmr_c is the corrected method
# (diagonal weight tau = 1/(n_train-1) plus output clipping) and reuses the
# H-V/Q-V frozen configs; nmmr_u_clip / nmmr_v_clip are NMMR-U /
# NMMR-V plus output clipping only. nmmr_v_clip differs from nmmr_c only in the
# diagonal weight, so it isolates that effect (small-scale check); nmmr_u_clip
# separates clipping from the diagonal weight on the U side. nmmr_c_noclip is
# nmmr_c without output clipping; it shares nmmr_c's seed tag, so on the same
# repetition the two start from the same initialization and differ only in the clipping.
# nmmr_abs_uq is NMMR-U with the absolute value of the batch U-statistic on the
# treatment bridge only (the released DeepMMR code of Zhang et al.): H reads the
# H-U config, Q the separately tuned Q-ABSU config, which carries abs_u and
# early stopping on |validation U|. It shares nmmr_u's seed tag, so its outcome
# bridge is fitted exactly as nmmr_u's. nmmr_c_tuned is nmmr_c with its own tuned
# configs (H-RW, Q-RW) instead of the borrowed H-V/Q-V; it shares nmmr_c's seed tag.
# nmmr_vfull is the full-sample V fit: nmmr_c's configs, clipping, batch size and
# schedule, but each batch row is paired with all gradient-training rows, so the
# expected batch gradient is that of the full-sample V-statistic. NMMR-RW has the
# same expected objective up to the factor n/(n-1), so the two differ only in the
# gradient noise. It shares nmmr_c's seed tag (same initializations).
# nmmr_vfb_* are full-batch V fits (exact gradient of c * R_V, c = n_tr/(n_tr-1), the
# expected NMMR-RW batch loss) with nmmr_c's configs and clipping: _a follows the
# mini-batch rules in pseudo-epochs of ceil(n_tr/b) steps (run A); _b trains to the
# numerical convergence criterion and keeps the final networks (run B), _bval keeps the
# lowest-validation checkpoint of the same trajectory, _b_lr3/_b_lr10 are run B at 3x/10x
# the learning rate (pilot). nmmr_c_rec is nmmr_c that also records its training
# objective (same training path); nmmr_c_reshuffle is nmmr_c with another batch order
# (same initialization), the noise baseline. All share nmmr_c's seed tag.
NMMR_METHODS: Tuple[str, ...] = ("nmmr_u", "nmmr_v", "nmmr_c", "nmmr_u_clip", "nmmr_v_clip", "nmmr_c_noclip",
                                 "nmmr_abs_uq", "nmmr_c_tuned", "nmmr_vfull",
                                 "nmmr_vfb_a", "nmmr_vfb_b", "nmmr_vfb_bval", "nmmr_vfb_b_lr3", "nmmr_vfb_b_lr10",
                                 "nmmr_vfb_b_lbfgs", "nmmr_vfb_b_slow", "nmmr_c_rec", "nmmr_c_reshuffle")
# Only these methods read a FrozenConfig -- oracle uses the scenario
# registry's analytical truth, parametric_proximal/ls/ls_qf/2sls only ever
# use the correct/naive functional FORM (parameters are estimated per fold, never frozen).
METHODS_REQUIRING_FROZEN_CONFIG: Tuple[str, ...] = NMMR_METHODS
METHOD_FROZEN_IDS: Dict[str, Tuple[str, str]] = {
    "nmmr_u": ("H-U", "Q-U"),
    "nmmr_v": ("H-V", "Q-V"),
    "nmmr_c": ("H-V", "Q-V"),
    "nmmr_u_clip": ("H-U", "Q-U"),
    "nmmr_v_clip": ("H-V", "Q-V"),
    "nmmr_c_noclip": ("H-V", "Q-V"),
    "nmmr_abs_uq": ("H-U", "Q-ABSU"),
    "nmmr_c_tuned": ("H-RW", "Q-RW"),
    "nmmr_vfull": ("H-V", "Q-V"),
    "nmmr_vfb_a": ("H-V", "Q-V"),
    "nmmr_vfb_b": ("H-V", "Q-V"),
    "nmmr_vfb_bval": ("H-V", "Q-V"),
    "nmmr_vfb_b_lr3": ("H-V", "Q-V"),
    "nmmr_vfb_b_lr10": ("H-V", "Q-V"),
    "nmmr_vfb_b_lbfgs": ("H-V", "Q-V"),
    "nmmr_vfb_b_slow": ("H-V", "Q-V"),
    "nmmr_c_rec": ("H-V", "Q-V"),
    "nmmr_c_reshuffle": ("H-V", "Q-V"),
}
# Methods whose networks clip their outputs at output_clip_levels(n).
CLIPPED_METHODS: Tuple[str, ...] = ("nmmr_c", "nmmr_u_clip", "nmmr_v_clip", "nmmr_c_tuned", "nmmr_vfull",
                                     "nmmr_vfb_a", "nmmr_vfb_b", "nmmr_vfb_bval", "nmmr_vfb_b_lr3",
                                     "nmmr_vfb_b_lr10", "nmmr_vfb_b_lbfgs", "nmmr_vfb_b_slow", "nmmr_c_rec",
                                     "nmmr_c_reshuffle")
# Full-batch V methods and their extra train_params (see check_full_batch_config).
FULL_BATCH_METHOD_PARAMS: Dict[str, Dict[str, Any]] = {
    "nmmr_vfb_a": {"full_batch_rule": "rw_aligned"},
    "nmmr_vfb_b": {"full_batch_rule": "converge"},
    "nmmr_vfb_bval": {"full_batch_rule": "converge", "full_batch_select": "best_val"},
    "nmmr_vfb_b_lr3": {"full_batch_rule": "converge", "fb_lr_multiplier": 3.0},
    "nmmr_vfb_b_lr10": {"full_batch_rule": "converge", "fb_lr_multiplier": 10.0},
    # Pilot alternatives for run B: L-BFGS, and Adam with a slower learning-rate decay.
    "nmmr_vfb_b_lbfgs": {"full_batch_rule": "converge", "fb_optimizer": "lbfgs"},
    "nmmr_vfb_b_slow": {"full_batch_rule": "converge", "fb_sched_patience": 1000, "fb_min_lr": 1e-5},
}
# "ls"/"ls_qf"/"2sls" are each requested as ONE CLI token but always expand
# into their two pre-defined propensity variants, one row each. Every other
# method has no variant (kept as "" throughout).
LS_VARIANTS: Tuple[str, ...] = ("oracleP", "cfP")
# Methods that expand into LS_VARIANTS rows rather than a single variant="" row.
_VARIANT_EXPANDED_METHODS: Tuple[str, ...] = ("ls", "ls_qf", "2sls")

# Stable integer tags so a (scenario, method, bridge) combination always
# derives an independent seed, regardless of call order; scenario and
# repetition are already part of the RepetitionSeeds it is derived from.
_SCENARIO_ORDINALS: Dict[str, int] = {"S1": 1, "S2": 2, "S3": 3, "S4": 4,
                                     "NL1": 11, "NL2": 12, "NL3": 13, "NL4": 14, "NL5": 15, "NL6": 16}
_METHOD_TAGS: Dict[str, int] = {"nmmr_u": 101, "nmmr_v": 102, "nmmr_c": 103, "nmmr_u_clip": 104, "nmmr_v_clip": 105,
                               "nmmr_c_noclip": 103, "nmmr_abs_uq": 101, "nmmr_c_tuned": 103,
                               "nmmr_vfull": 103, "nmmr_vfb_a": 103, "nmmr_vfb_b": 103, "nmmr_vfb_bval": 103,
                               "nmmr_vfb_b_lr3": 103, "nmmr_vfb_b_lr10": 103, "nmmr_vfb_b_lbfgs": 103,
                               "nmmr_vfb_b_slow": 103, "nmmr_c_rec": 103,
                               "nmmr_c_reshuffle": 103}
_BRIDGE_TAGS: Dict[str, int] = {"H": 1, "Q": 0}
# Per-fold abs-U diagnostics saved as q_<key> arrays in the predictions file.
ABS_U_DIAGNOSTIC_KEYS: Tuple[str, ...] = (
    "abs_u_neg_batch_share", "abs_u_neg_batch_share_best_epoch", "abs_u_first_neg_epoch",
    "abs_u_best_val_signed_u", "abs_u_max_q_train",
)

RESULT_ROW_KEY_COLUMNS: List[str] = ["run_stage", "scenario", "n", "repetition", "method", "variant"]


# ---------------------------------------------------------------------------
# Seeds
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class RepetitionSeeds:
    """The four independently-saved seeds one (scenario, n, repetition)
    needs."""
    data_seed: int
    test_seed: int
    split_seed: int
    init_seed: int


def derive_repetition_seeds(base_seed: int, scenario_id: str, n: int, repetition: int) -> RepetitionSeeds:
    """
    Deterministic, independent seeds for one (scenario, n, repetition),
    using the project's existing SeedSequence-based derivation
    (src/utils.make_seed_bundle) rather than inventing a new one.
    `test_seed` is not one of SeedBundle's five roles, so it is taken from a
    SEPARATE spawn (extra trailing entropy component `1`) rather than
    reusing any of data/split/init/tuning/bootstrap for a second purpose.
    """
    if scenario_id not in _SCENARIO_ORDINALS:
        raise ValueError(f"Unknown scenario_id {scenario_id!r}; known: {sorted(_SCENARIO_ORDINALS)}.")
    scenario_ord = _SCENARIO_ORDINALS[scenario_id]
    bundle = make_seed_bundle(base_seed, scenario_ord, n, repetition)
    test_bundle = make_seed_bundle(base_seed, scenario_ord, n, repetition, 1)
    return RepetitionSeeds(
        data_seed=bundle.data_seed,
        test_seed=test_bundle.data_seed,
        split_seed=bundle.split_seed,
        init_seed=bundle.init_seed,
    )


def _derive_bridge_init_seed(base_init_seed: int, method: str, bridge: str) -> int:
    """Base seed each fold's model init derives from, for ONE (method,
    bridge) pair within one repetition -- independent across method AND
    bridge even when both share the same `base_init_seed`."""
    if method not in _METHOD_TAGS:
        raise ValueError(f"Unknown method {method!r}; known: {sorted(_METHOD_TAGS)}.")
    if bridge not in _BRIDGE_TAGS:
        raise ValueError(f"Unknown bridge {bridge!r}; expected 'H' or 'Q'.")
    return make_seed_bundle(base_init_seed, _METHOD_TAGS[method], _BRIDGE_TAGS[bridge]).init_seed


# ---------------------------------------------------------------------------
# Fold plan: one A-stratified split, shared by H and Q, used as-is
# ---------------------------------------------------------------------------

def _hash_indices(idx: Sequence[int]) -> str:
    arr = np.asarray(sorted(int(i) for i in idx), dtype=np.int64)
    return hashlib.sha256(arr.tobytes()).hexdigest()


@dataclass(frozen=True)
class FoldRecord:
    fold_id: int
    n_train: int
    n_eval: int
    n_train_a0: int
    n_train_a1: int
    n_eval_a0: int
    n_eval_a1: int
    train_idx_hash: str
    eval_idx_hash: str


@dataclass(frozen=True)
class FoldPlan:
    n_splits: int
    split_seed: int
    splits: List[Tuple[np.ndarray, np.ndarray]]
    records: List[FoldRecord]
    fold_plan_hash: str


def build_fold_plan(dataset: Any, n_splits: int, split_seed: int) -> FoldPlan:
    """
    The one A-stratified fold plan a repetition uses for both H and Q. Every
    check is explicit rather than relying on StratifiedKFold's warnings:

    1. `A` must contain both 0 and 1, and no other value.
    2. Each treatment group must have at least `n_splits` samples.
    3. Each fold's train AND eval split must itself contain both groups.

    Raises a `ValueError` naming the specific violation on any failure --
    never falls back to a plain KFold; the caller records that as this
    repetition's failure instead.
    """
    indices = np.arange(len(dataset))
    a_labels = _get_a_labels(dataset, indices)

    valid_a = np.isin(a_labels, [0.0, 1.0])
    if not valid_a.all():
        bad = sorted(set(a_labels[~valid_a].tolist()))
        raise ValueError(f"A must only take values in {{0, 1}}; found other value(s): {bad}.")
    n_a0 = int((a_labels < 0.5).sum())
    n_a1 = int((a_labels > 0.5).sum())
    if n_a0 == 0 or n_a1 == 0:
        raise ValueError(
            f"A must contain both treatment groups 0 and 1; found only one group "
            f"(n_a0={n_a0}, n_a1={n_a1})."
        )
    if n_a0 < n_splits or n_a1 < n_splits:
        raise ValueError(
            f"Each treatment group must have at least n_splits={n_splits} samples to "
            f"stratify into {n_splits} folds; got n_a0={n_a0}, n_a1={n_a1}."
        )

    splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=split_seed)
    splits = list(splitter.split(indices, a_labels))

    records: List[FoldRecord] = []
    for fold_id, (train_idx, eval_idx) in enumerate(splits, start=1):
        train_a = a_labels[train_idx]
        eval_a = a_labels[eval_idx]
        n_train_a0 = int((train_a < 0.5).sum())
        n_train_a1 = int((train_a > 0.5).sum())
        n_eval_a0 = int((eval_a < 0.5).sum())
        n_eval_a1 = int((eval_a > 0.5).sum())
        if n_train_a0 == 0 or n_train_a1 == 0:
            raise ValueError(
                f"Fold {fold_id}'s train split is missing a treatment group "
                f"(n_train_a0={n_train_a0}, n_train_a1={n_train_a1})."
            )
        if n_eval_a0 == 0 or n_eval_a1 == 0:
            raise ValueError(
                f"Fold {fold_id}'s eval split is missing a treatment group "
                f"(n_eval_a0={n_eval_a0}, n_eval_a1={n_eval_a1})."
            )
        records.append(FoldRecord(
            fold_id=fold_id,
            n_train=len(train_idx), n_eval=len(eval_idx),
            n_train_a0=n_train_a0, n_train_a1=n_train_a1,
            n_eval_a0=n_eval_a0, n_eval_a1=n_eval_a1,
            train_idx_hash=_hash_indices(train_idx), eval_idx_hash=_hash_indices(eval_idx),
        ))
    fold_plan_hash = hashlib.sha256(
        "|".join(r.train_idx_hash + r.eval_idx_hash for r in records).encode()
    ).hexdigest()
    return FoldPlan(n_splits=n_splits, split_seed=split_seed, splits=splits, records=records,
                     fold_plan_hash=fold_plan_hash)


# ---------------------------------------------------------------------------
# FrozenConfig loading (reuses hpo_protocol.FrozenConfig entirely -- never
# re-implements its field layout; mirrors src/experiment.py's
# load_frozen_config_for_standalone without importing from it, since this
# round must not modify or depend on src/experiment.py)
# ---------------------------------------------------------------------------

def load_frozen_config(path: Path, expected_method_id: str, expected_n_splits: int) -> Tuple[FrozenConfig, Dict[str, Any]]:
    """
    Load and validate one FrozenConfig for the formal SGD NMMR path: `confirm_status==
    "passed"`, method id matches what the caller expects, no leftover
    search space, and `n_splits` matches this protocol run's own n_splits.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Frozen config not found: {path}")
    frozen = FrozenConfig.load(path)
    validate_method_ids([frozen.method_id])
    if frozen.method_id != expected_method_id:
        raise ValueError(
            f"{path}: method_id={frozen.method_id!r} does not match the expected "
            f"{expected_method_id!r}."
        )
    if frozen.confirm_status != "passed":
        raise ValueError(
            f"{path} (method_id={frozen.method_id}): confirm_status={frozen.confirm_status!r}; "
            "only a confirm_status=='passed' frozen config may drive the formal SGD protocol."
        )
    if frozen.n_splits != expected_n_splits:
        raise ValueError(
            f"{path}: frozen config n_splits={frozen.n_splits} does not match this "
            f"protocol run's n_splits={expected_n_splits}."
        )
    model_kind = frozen.method_id.split("-")[0]
    train_params = frozen.to_train_params(model_kind)
    validate_frozen_config(train_params)
    return frozen, train_params


# ---------------------------------------------------------------------------
# Oracle: the scenario registry's own analytical true bridges, no fitting.
# ---------------------------------------------------------------------------

def run_oracle_method(
    train_dataset: Any,
    test_dataset: Any,
    scenario: ScenarioSpec,
) -> Dict[str, Any]:
    """
    No model, no cross-fitting loop, no frozen config: every prediction is
    just `scenario.true_h`/`scenario.true_q` evaluated at the actual
    (W/Z/X) of each sample, at whatever treatment level is asked for. The
    OOF arrays use each sample's own observed A (not estimated), since
    there is nothing to hold out -- the true bridge is the same function
    regardless of which fold a sample would have been in.
    """
    train_w = train_dataset.W.detach().cpu().numpy().reshape(-1)
    train_z = train_dataset.Z.detach().cpu().numpy().reshape(-1)
    train_x = train_dataset.X.detach().cpu().numpy()
    train_a = train_dataset.A.detach().cpu().numpy().reshape(-1)
    train_ones = np.ones_like(train_a)
    train_zeros = np.zeros_like(train_a)

    n_test = len(test_dataset)
    test_w = test_dataset.W.detach().cpu().numpy().reshape(-1)
    test_z = test_dataset.Z.detach().cpu().numpy().reshape(-1)
    test_x = test_dataset.X.detach().cpu().numpy()
    test_ones = np.ones(n_test)
    test_zeros = np.zeros(n_test)

    return {
        "h_observed_oof": scenario.true_h(train_w, train_a, train_x),
        "h0_oof": scenario.true_h(train_w, train_zeros, train_x),
        "h1_oof": scenario.true_h(train_w, train_ones, train_x),
        "q_observed_oof": scenario.true_q(train_z, train_a, train_x),
        "h0_test": scenario.true_h(test_w, test_zeros, test_x),
        "h1_test": scenario.true_h(test_w, test_ones, test_x),
        "q0_test": scenario.true_q(test_z, test_zeros, test_x),
        "q1_test": scenario.true_q(test_z, test_ones, test_x),
        "fold_diagnostics_h": [],
        "fold_diagnostics_q": [],
    }


# ---------------------------------------------------------------------------
# Correctly-specified parametric proximal model: correct functional FORM,
# parameters estimated per outer fold. Reuses
# src/models/LINEAR/linear_model.py's ProximalLinearModel entirely -- never
# re-implements its moment equations here.
# ---------------------------------------------------------------------------

def run_parametric_proximal_method(
    train_dataset: Any,
    test_dataset: Any,
    fold_plan: FoldPlan,
    model_kwargs: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    For each outer fold in `fold_plan` (the SAME plan NMMR uses): fit H/Q on
    that fold's train rows only, predict its eval rows (OOF) and the
    independent test set, then average the test-set predictions across
    folds with equal weight (same convention as NMMR's cross-fitting). A
    solver that does not converge is a method failure (raised here, caught
    by the caller) -- never silently accepted with a bad fit.

    `model_kwargs` is passed to ProximalLinearModel (column names, q_form);
    the default is the S1 layout. Column names are read from the fitted
    model, so the same code serves any data set with A/Y columns.
    """
    from src.models.LINEAR.linear_model import ProximalLinearModel
    model_kwargs = dict(model_kwargs or {})

    train_df = train_dataset.data
    test_df = test_dataset.data
    n_train = len(train_dataset)
    n_test = len(test_dataset)

    h_observed_oof = np.full(n_train, np.nan)
    h0_oof = np.full(n_train, np.nan)
    h1_oof = np.full(n_train, np.nan)
    q_observed_oof = np.full(n_train, np.nan)

    test_ones_a = np.ones(n_test)
    test_zeros_a = np.zeros(n_test)
    test_h0_per_fold: List[np.ndarray] = []
    test_h1_per_fold: List[np.ndarray] = []
    test_q0_per_fold: List[np.ndarray] = []
    test_q1_per_fold: List[np.ndarray] = []

    fold_diagnostics_h: List[Dict[str, Any]] = []
    fold_diagnostics_q: List[Dict[str, Any]] = []

    for fold_id, (train_idx, eval_idx) in enumerate(fold_plan.splits, start=1):
        fold_train_df = train_df.iloc[train_idx]
        fold_eval_df = train_df.iloc[eval_idx]
        model = ProximalLinearModel(fold_train_df, **model_kwargs)
        test_W, test_Z, test_X = model.arrays(test_df)

        h_start = time.monotonic()
        b_hat, used_lstsq = model.solve_h()
        h_seconds = time.monotonic() - h_start

        q_start = time.monotonic()
        t_hat, q_converged, q_message, q_residual_norm = model.solve_q()
        q_seconds = time.monotonic() - q_start
        if not q_converged:
            raise RuntimeError(
                f"Fold {fold_id}'s Q moment-equation solver did not converge: {q_message}"
            )

        eval_W, eval_Z, eval_X = model.arrays(fold_eval_df)
        eval_A = fold_eval_df['A'].values
        eval_ones_a = np.ones(len(eval_idx))
        eval_zeros_a = np.zeros(len(eval_idx))

        h_observed_oof[eval_idx] = model.h_func(b_hat, eval_W, eval_A, eval_X)
        h0_oof[eval_idx] = model.h_func(b_hat, eval_W, eval_zeros_a, eval_X)
        h1_oof[eval_idx] = model.h_func(b_hat, eval_W, eval_ones_a, eval_X)
        q_observed_oof[eval_idx] = model.q_func(t_hat, eval_Z, eval_A, eval_X)

        test_h0_per_fold.append(model.h_func(b_hat, test_W, test_zeros_a, test_X))
        test_h1_per_fold.append(model.h_func(b_hat, test_W, test_ones_a, test_X))
        test_q0_per_fold.append(model.q_func(t_hat, test_Z, test_zeros_a, test_X))
        test_q1_per_fold.append(model.q_func(t_hat, test_Z, test_ones_a, test_X))

        fold_diagnostics_h.append({
            "fold_id": fold_id,
            "solve_success": bool(np.all(np.isfinite(b_hat))),
            "train_seconds": h_seconds,
            "used_lstsq": bool(used_lstsq),
            "moment_residual_norm": None,
        })
        fold_diagnostics_q.append({
            "fold_id": fold_id,
            "solve_success": bool(q_converged and np.all(np.isfinite(t_hat))),
            "train_seconds": q_seconds,
            "used_lstsq": None,
            "moment_residual_norm": q_residual_norm,
        })

    return {
        "h_observed_oof": h_observed_oof,
        "h0_oof": h0_oof,
        "h1_oof": h1_oof,
        "q_observed_oof": q_observed_oof,
        "h0_test": np.mean(np.stack(test_h0_per_fold, axis=0), axis=0),
        "h1_test": np.mean(np.stack(test_h1_per_fold, axis=0), axis=0),
        "q0_test": np.mean(np.stack(test_q0_per_fold, axis=0), axis=0),
        "q1_test": np.mean(np.stack(test_q1_per_fold, axis=0), axis=0),
        "fold_diagnostics_h": fold_diagnostics_h,
        "fold_diagnostics_q": fold_diagnostics_q,
    }


# ---------------------------------------------------------------------------
# LS: naive OLS bridge baseline, two propensity variants. H-LS/Q-LS are plain linear
# regressions -- NEVER rewritten as ProximalLinearModel's moment equations,
# and Q's sign is never forced positive.
# ---------------------------------------------------------------------------

# Fixed cfP logistic regression settings, not tuned: unpenalized, lbfgs, a fixed max_iter. Never
# tuned on real data; never truncated.
_CFP_MAX_ITER = 1000


def _solve_ols(design: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, bool]:
    """Plain OLS via the normal equations, falling back to lstsq if the
    design is singular -- same solve/lstsq-fallback convention as
    ProximalLinearModel.solve_h, reported as a diagnostic only."""
    lhs = design.T @ design
    rhs = design.T @ y
    try:
        return np.linalg.solve(lhs, rhs), False
    except np.linalg.LinAlgError:
        return np.linalg.lstsq(lhs, rhs, rcond=None)[0], True


def _predict_ls_linear(b: np.ndarray, col2: np.ndarray, a: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Evaluates b0 + b1*col2 + b2*A + b3*X1 + b4*X2 -- the shared linear
    form for both H-LS (col2=W) and Q-LS (col2=Z) predictions."""
    design = np.column_stack([np.ones_like(a), col2, a, x[:, 0], x[:, 1]])
    return design @ b


def _fit_cf_propensity(w: np.ndarray, x: np.ndarray, a: np.ndarray) -> Tuple[np.ndarray, bool]:
    """
    cfP: a fixed, unpenalized
    logistic regression A ~ (1, W, X1, X2), fit fresh on these rows (this
    outer fold's OWN training rows, never eval/test). Returns (fitted
    probabilities on these SAME rows, converged). No probability
    truncation -- raw predict_proba output, whatever it is.
    """
    design = np.column_stack([w, x[:, 0], x[:, 1]])
    clf = LogisticRegression(penalty=None, solver="lbfgs", max_iter=_CFP_MAX_ITER)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        clf.fit(design, a)
    converged = not any(issubclass(w_.category, ConvergenceWarning) for w_ in caught)
    pi = clf.predict_proba(design)[:, 1]
    return pi, converged


def run_ls_method(
    train_dataset: Any,
    test_dataset: Any,
    fold_plan: FoldPlan,
    scenario: ScenarioSpec,
    variant: str,
) -> Dict[str, Any]:
    """
    H-LS regresses Y on (1,W,A,X1,X2); Q-LS first builds the propensity-
    reweighted pseudo-outcome R_i = {A_i*pi_i + (1-A_i)*(1-pi_i)}^-1 on this
    fold's OWN training rows, then regresses R on (1,Z,A,X1,X2) -- both
    plain OLS. `variant` picks which propensity feeds R:

    - "oracleP": `scenario.true_propensity` (the S1 analytical truth).
    - "cfP": `_fit_cf_propensity`, refit fresh per fold on that fold's train
      rows only.

    A fold whose cfP logistic regression does not converge raises here
    (caught by the caller as this method's failure) -- never silently
    accepted. Q's predicted sign is never forced positive.
    """
    if variant not in LS_VARIANTS:
        raise ValueError(f"Unknown ls variant {variant!r}; expected one of {LS_VARIANTS}.")

    train_df = train_dataset.data
    test_df = test_dataset.data
    n_train = len(train_dataset)
    n_test = len(test_dataset)

    h_observed_oof = np.full(n_train, np.nan)
    h0_oof = np.full(n_train, np.nan)
    h1_oof = np.full(n_train, np.nan)
    q_observed_oof = np.full(n_train, np.nan)

    test_W = test_df['W'].values
    test_Z = test_df['Z'].values
    test_X = test_df[['X1', 'X2']].values
    test_ones_a = np.ones(n_test)
    test_zeros_a = np.zeros(n_test)
    test_h0_per_fold: List[np.ndarray] = []
    test_h1_per_fold: List[np.ndarray] = []
    test_q0_per_fold: List[np.ndarray] = []
    test_q1_per_fold: List[np.ndarray] = []

    fold_diagnostics_h: List[Dict[str, Any]] = []
    fold_diagnostics_q: List[Dict[str, Any]] = []

    for fold_id, (train_idx, eval_idx) in enumerate(fold_plan.splits, start=1):
        fold_train = train_df.iloc[train_idx]
        fold_eval = train_df.iloc[eval_idx]

        train_W = fold_train['W'].values
        train_Z = fold_train['Z'].values
        train_X = fold_train[['X1', 'X2']].values
        train_A = fold_train['A'].values
        train_Y = fold_train['Y'].values

        # --- H-LS: plain OLS, no propensity involved at all ---
        h_start = time.monotonic()
        design_h = np.column_stack([np.ones(len(train_idx)), train_W, train_A, train_X[:, 0], train_X[:, 1]])
        b_hat, used_lstsq_h = _solve_ols(design_h, train_Y)
        h_seconds = time.monotonic() - h_start

        # --- Q phase: propensity (oracleP analytic lookup / cfP fit) + R
        # construction + Q-LS OLS, timed as ONE block so propensity time
        # is never miscounted into evaluation_seconds (it's part of Q-LS's
        # own fitting, not post-fit prediction). ---
        q_start = time.monotonic()
        if variant == "oracleP":
            pi_train = scenario.true_propensity(train_W, train_X)
        else:
            pi_train, propensity_converged = _fit_cf_propensity(train_W, train_X, train_A)
            if not propensity_converged:
                raise RuntimeError(f"Fold {fold_id}'s cfP logistic regression did not converge.")

        R_train = 1.0 / (train_A * pi_train + (1.0 - train_A) * (1.0 - pi_train))
        design_q = np.column_stack([np.ones(len(train_idx)), train_Z, train_A, train_X[:, 0], train_X[:, 1]])
        t_hat, used_lstsq_q = _solve_ols(design_q, R_train)
        q_seconds = time.monotonic() - q_start

        eval_W = fold_eval['W'].values
        eval_Z = fold_eval['Z'].values
        eval_X = fold_eval[['X1', 'X2']].values
        eval_A = fold_eval['A'].values
        eval_ones_a = np.ones(len(eval_idx))
        eval_zeros_a = np.zeros(len(eval_idx))

        h_observed_oof[eval_idx] = _predict_ls_linear(b_hat, eval_W, eval_A, eval_X)
        h0_oof[eval_idx] = _predict_ls_linear(b_hat, eval_W, eval_zeros_a, eval_X)
        h1_oof[eval_idx] = _predict_ls_linear(b_hat, eval_W, eval_ones_a, eval_X)
        q_observed_oof[eval_idx] = _predict_ls_linear(t_hat, eval_Z, eval_A, eval_X)

        test_h0_per_fold.append(_predict_ls_linear(b_hat, test_W, test_zeros_a, test_X))
        test_h1_per_fold.append(_predict_ls_linear(b_hat, test_W, test_ones_a, test_X))
        test_q0_per_fold.append(_predict_ls_linear(t_hat, test_Z, test_zeros_a, test_X))
        test_q1_per_fold.append(_predict_ls_linear(t_hat, test_Z, test_ones_a, test_X))

        fold_diagnostics_h.append({
            "fold_id": fold_id,
            "solve_success": bool(np.all(np.isfinite(b_hat))),
            "used_lstsq": bool(used_lstsq_h),
            "train_seconds": h_seconds,
            "propensity_min": None,
            "propensity_max": None,
        })
        fold_diagnostics_q.append({
            "fold_id": fold_id,
            "solve_success": bool(np.all(np.isfinite(t_hat))),
            "used_lstsq": bool(used_lstsq_q),
            "train_seconds": q_seconds,
            "propensity_min": float(np.min(pi_train)),
            "propensity_max": float(np.max(pi_train)),
        })

    return {
        "h_observed_oof": h_observed_oof,
        "h0_oof": h0_oof,
        "h1_oof": h1_oof,
        "q_observed_oof": q_observed_oof,
        "h0_test": np.mean(np.stack(test_h0_per_fold, axis=0), axis=0),
        "h1_test": np.mean(np.stack(test_h1_per_fold, axis=0), axis=0),
        "q0_test": np.mean(np.stack(test_q0_per_fold, axis=0), axis=0),
        "q1_test": np.mean(np.stack(test_q1_per_fold, axis=0), axis=0),
        "fold_diagnostics_h": fold_diagnostics_h,
        "fold_diagnostics_q": fold_diagnostics_q,
    }


# ---------------------------------------------------------------------------
# LS-QF: same propensity/OLS machinery as LS, but H/Q each regress on a
# fixed 14-column quadratic feature expansion instead of the 5-column
# linear one. H-LS-QF uses (W,A,X1,X2);
# Q-LS-QF uses (Z,A,X1,X2) on the SAME propensity-reweighted pseudo-outcome
# R as LS. Never A^2 (binary A has A^2==A); never a repeated interaction.
# ---------------------------------------------------------------------------

def ls_qf_feature_names(p_label: str) -> Tuple[str, ...]:
    """The fixed 14-column order for generic input (P,A,X1,X2), with `P`
    named "W" for H-LS-QF or "Z" for Q-LS-QF -- same order every caller
    (train/eval/test, forced A=0/1) must use."""
    return (
        "1", p_label, "A", "X1", "X2",
        f"{p_label}^2", "X1^2", "X2^2",
        f"{p_label}*A", f"{p_label}*X1", f"{p_label}*X2",
        "A*X1", "A*X2",
        "X1*X2",
    )


LS_QF_H_FEATURE_NAMES: Tuple[str, ...] = ls_qf_feature_names("W")
LS_QF_Q_FEATURE_NAMES: Tuple[str, ...] = ls_qf_feature_names("Z")


def _ls_qf_design(p: np.ndarray, a: np.ndarray, x1: np.ndarray, x2: np.ndarray) -> np.ndarray:
    """Builds the 14 columns in the exact order `ls_qf_feature_names`
    documents: 1, P, A, X1, X2, P^2, X1^2, X2^2, P*A, P*X1, P*X2, A*X1,
    A*X2, X1*X2. No standardization, feature selection, or regularization."""
    ones = np.ones_like(p)
    return np.column_stack([
        ones, p, a, x1, x2,
        p ** 2, x1 ** 2, x2 ** 2,
        p * a, p * x1, p * x2,
        a * x1, a * x2,
        x1 * x2,
    ])


def run_ls_qf_method(
    train_dataset: Any,
    test_dataset: Any,
    fold_plan: FoldPlan,
    scenario: ScenarioSpec,
    variant: str,
) -> Dict[str, Any]:
    """
    Same cross-fitting recipe, propensity, and OLS solver as `run_ls_method`
    -- H-LS-QF regresses Y on the fixed 14-column quadratic expansion of
    (W,A,X1,X2); Q-LS-QF builds the SAME propensity-reweighted pseudo-
    outcome R_i = {A_i*pi_i + (1-A_i)*(1-pi_i)}^-1 on this fold's own
    training rows, then regresses R on the 14-column expansion of
    (Z,A,X1,X2). `variant` picks which propensity feeds R, exactly as in
    `run_ls_method`:

    - "oracleP": `scenario.true_propensity` (the S1 analytical truth).
    - "cfP": `_fit_cf_propensity`, refit fresh per fold on that fold's train
      rows only.

    Reuses `_fit_cf_propensity`/`scenario.true_propensity`/`_solve_ols`
    unchanged -- never a second propensity or OLS implementation. A fold
    whose cfP logistic regression does not converge raises here (caught by
    the caller as this method's failure). Q's predicted sign is never
    forced positive.
    """
    if variant not in LS_VARIANTS:
        raise ValueError(f"Unknown ls_qf variant {variant!r}; expected one of {LS_VARIANTS}.")

    train_df = train_dataset.data
    test_df = test_dataset.data
    n_train = len(train_dataset)
    n_test = len(test_dataset)

    h_observed_oof = np.full(n_train, np.nan)
    h0_oof = np.full(n_train, np.nan)
    h1_oof = np.full(n_train, np.nan)
    q_observed_oof = np.full(n_train, np.nan)

    test_W = test_df['W'].values
    test_Z = test_df['Z'].values
    test_X1 = test_df['X1'].values
    test_X2 = test_df['X2'].values
    test_ones_a = np.ones(n_test)
    test_zeros_a = np.zeros(n_test)
    test_h0_per_fold: List[np.ndarray] = []
    test_h1_per_fold: List[np.ndarray] = []
    test_q0_per_fold: List[np.ndarray] = []
    test_q1_per_fold: List[np.ndarray] = []

    fold_diagnostics_h: List[Dict[str, Any]] = []
    fold_diagnostics_q: List[Dict[str, Any]] = []

    for fold_id, (train_idx, eval_idx) in enumerate(fold_plan.splits, start=1):
        fold_train = train_df.iloc[train_idx]
        fold_eval = train_df.iloc[eval_idx]

        train_W = fold_train['W'].values
        train_Z = fold_train['Z'].values
        train_X1 = fold_train['X1'].values
        train_X2 = fold_train['X2'].values
        train_A = fold_train['A'].values
        train_Y = fold_train['Y'].values
        train_X = fold_train[['X1', 'X2']].values

        # --- H-LS-QF: 14-column quadratic OLS, no propensity involved ---
        h_start = time.monotonic()
        design_h = _ls_qf_design(train_W, train_A, train_X1, train_X2)
        b_hat, used_lstsq_h = _solve_ols(design_h, train_Y)
        h_seconds = time.monotonic() - h_start

        # --- Q phase: propensity (oracleP analytic lookup / cfP fit) + R
        # construction + Q-LS-QF OLS, timed as ONE block, same convention as
        # run_ls_method so propensity time is never miscounted into
        # evaluation_seconds. ---
        q_start = time.monotonic()
        if variant == "oracleP":
            pi_train = scenario.true_propensity(train_W, train_X)
        else:
            pi_train, propensity_converged = _fit_cf_propensity(train_W, train_X, train_A)
            if not propensity_converged:
                raise RuntimeError(f"Fold {fold_id}'s cfP logistic regression did not converge.")

        R_train = 1.0 / (train_A * pi_train + (1.0 - train_A) * (1.0 - pi_train))
        design_q = _ls_qf_design(train_Z, train_A, train_X1, train_X2)
        t_hat, used_lstsq_q = _solve_ols(design_q, R_train)
        q_seconds = time.monotonic() - q_start

        eval_W = fold_eval['W'].values
        eval_Z = fold_eval['Z'].values
        eval_X1 = fold_eval['X1'].values
        eval_X2 = fold_eval['X2'].values
        eval_A = fold_eval['A'].values
        eval_ones_a = np.ones(len(eval_idx))
        eval_zeros_a = np.zeros(len(eval_idx))

        h_observed_oof[eval_idx] = _ls_qf_design(eval_W, eval_A, eval_X1, eval_X2) @ b_hat
        h0_oof[eval_idx] = _ls_qf_design(eval_W, eval_zeros_a, eval_X1, eval_X2) @ b_hat
        h1_oof[eval_idx] = _ls_qf_design(eval_W, eval_ones_a, eval_X1, eval_X2) @ b_hat
        q_observed_oof[eval_idx] = _ls_qf_design(eval_Z, eval_A, eval_X1, eval_X2) @ t_hat

        test_h0_per_fold.append(_ls_qf_design(test_W, test_zeros_a, test_X1, test_X2) @ b_hat)
        test_h1_per_fold.append(_ls_qf_design(test_W, test_ones_a, test_X1, test_X2) @ b_hat)
        test_q0_per_fold.append(_ls_qf_design(test_Z, test_zeros_a, test_X1, test_X2) @ t_hat)
        test_q1_per_fold.append(_ls_qf_design(test_Z, test_ones_a, test_X1, test_X2) @ t_hat)

        fold_diagnostics_h.append({
            "fold_id": fold_id,
            "solve_success": bool(np.all(np.isfinite(b_hat))),
            "used_lstsq": bool(used_lstsq_h),
            "train_seconds": h_seconds,
            "propensity_min": None,
            "propensity_max": None,
        })
        fold_diagnostics_q.append({
            "fold_id": fold_id,
            "solve_success": bool(np.all(np.isfinite(t_hat))),
            "used_lstsq": bool(used_lstsq_q),
            "train_seconds": q_seconds,
            "propensity_min": float(np.min(pi_train)),
            "propensity_max": float(np.max(pi_train)),
        })

    return {
        "h_observed_oof": h_observed_oof,
        "h0_oof": h0_oof,
        "h1_oof": h1_oof,
        "q_observed_oof": q_observed_oof,
        "h0_test": np.mean(np.stack(test_h0_per_fold, axis=0), axis=0),
        "h1_test": np.mean(np.stack(test_h1_per_fold, axis=0), axis=0),
        "q0_test": np.mean(np.stack(test_q0_per_fold, axis=0), axis=0),
        "q1_test": np.mean(np.stack(test_q1_per_fold, axis=0), axis=0),
        "fold_diagnostics_h": fold_diagnostics_h,
        "fold_diagnostics_q": fold_diagnostics_q,
    }


# ---------------------------------------------------------------------------
# 2SLS: two-stage least squares, reusing LS/LS-QF's propensity and OLS
# machinery. H-2SLS instruments endogenous W with Z;
# Q-2SLS instruments endogenous Z (on the same propensity-reweighted R as
# LS/LS-QF) with W. Both share exogenous (A,X1,X2). eval/test bridge
# predictions always plug in the ACTUAL W/Z -- never a first-stage fitted
# value, which is used ONLY to build that fold's own second-stage design.
# ---------------------------------------------------------------------------

def _solve_2sls(
    y: np.ndarray, endog: np.ndarray, instrument: np.ndarray, a: np.ndarray, x1: np.ndarray, x2: np.ndarray,
) -> Tuple[np.ndarray, bool, float]:
    """
    First stage: `endog ~ (1, instrument, A, X1, X2)` via `_solve_ols`,
    giving this fold's own endog_hat. Second stage: `y ~ (1, endog_hat, A,
    X1, X2)`, also via `_solve_ols`. Returns (second-stage coefficients --
    usable with `_predict_ls_linear` plugging in the ACTUAL endogenous
    variable at predict time, `used_lstsq` true if EITHER stage fell back
    to lstsq, first-stage R^2 -- diagnostic only, never a weak-instrument
    gate).
    """
    n = len(endog)
    design_stage1 = np.column_stack([np.ones(n), instrument, a, x1, x2])
    stage1_coef, used_lstsq_1 = _solve_ols(design_stage1, endog)
    endog_hat = design_stage1 @ stage1_coef

    ss_res = float(np.sum((endog - endog_hat) ** 2))
    ss_tot = float(np.sum((endog - np.mean(endog)) ** 2))
    first_stage_r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")

    design_stage2 = np.column_stack([np.ones(n), endog_hat, a, x1, x2])
    stage2_coef, used_lstsq_2 = _solve_ols(design_stage2, y)
    return stage2_coef, bool(used_lstsq_1 or used_lstsq_2), first_stage_r2


def run_2sls_method(
    train_dataset: Any,
    test_dataset: Any,
    fold_plan: FoldPlan,
    scenario: ScenarioSpec,
    variant: str,
) -> Dict[str, Any]:
    """
    H-2SLS: on this fold's own training rows, first stage `W ~
    (1,Z,A,X1,X2)` then second stage `Y ~ (1,W_hat,A,X1,X2)`. Q-2SLS builds
    the SAME propensity-reweighted R as `run_ls_method`
    (`R_i={A_i*pi_i+(1-A_i)*(1-pi_i)}^-1`), then first stage `Z ~
    (1,W,A,X1,X2)` and second stage `R ~ (1,Z_hat,A,X1,X2)`. Both bridges'
    eval/test predictions plug in the ACTUAL W/Z via the already-shared
    `_predict_ls_linear` -- never the first-stage fitted value, which is
    used only inside that fold's own second-stage fit. `variant` picks
    which propensity feeds R, exactly as in `run_ls_method`:

    - "oracleP": `scenario.true_propensity` (the S1 analytical truth).
    - "cfP": `_fit_cf_propensity`, refit fresh per fold on that fold's train
      rows only.

    A fold whose cfP logistic regression does not converge raises here
    (caught by the caller as this method's failure). Q's predicted sign is
    never forced positive.
    """
    if variant not in LS_VARIANTS:
        raise ValueError(f"Unknown 2sls variant {variant!r}; expected one of {LS_VARIANTS}.")

    train_df = train_dataset.data
    test_df = test_dataset.data
    n_train = len(train_dataset)
    n_test = len(test_dataset)

    h_observed_oof = np.full(n_train, np.nan)
    h0_oof = np.full(n_train, np.nan)
    h1_oof = np.full(n_train, np.nan)
    q_observed_oof = np.full(n_train, np.nan)

    test_W = test_df['W'].values
    test_Z = test_df['Z'].values
    test_X = test_df[['X1', 'X2']].values
    test_ones_a = np.ones(n_test)
    test_zeros_a = np.zeros(n_test)
    test_h0_per_fold: List[np.ndarray] = []
    test_h1_per_fold: List[np.ndarray] = []
    test_q0_per_fold: List[np.ndarray] = []
    test_q1_per_fold: List[np.ndarray] = []

    fold_diagnostics_h: List[Dict[str, Any]] = []
    fold_diagnostics_q: List[Dict[str, Any]] = []

    for fold_id, (train_idx, eval_idx) in enumerate(fold_plan.splits, start=1):
        fold_train = train_df.iloc[train_idx]
        fold_eval = train_df.iloc[eval_idx]

        train_W = fold_train['W'].values
        train_Z = fold_train['Z'].values
        train_X = fold_train[['X1', 'X2']].values
        train_A = fold_train['A'].values
        train_Y = fold_train['Y'].values

        # --- H-2SLS: endogenous W instrumented by Z, both stages timed as
        # one block. ---
        h_start = time.monotonic()
        b_hat, used_lstsq_h, h_first_stage_r2 = _solve_2sls(
            train_Y, train_W, train_Z, train_A, train_X[:, 0], train_X[:, 1],
        )
        h_seconds = time.monotonic() - h_start

        # --- Q phase: propensity (oracleP analytic lookup / cfP fit) + R
        # construction + Q's two 2SLS stages, timed as ONE block, same
        # convention as run_ls_method so propensity time is never
        # miscounted into evaluation_seconds. ---
        q_start = time.monotonic()
        if variant == "oracleP":
            pi_train = scenario.true_propensity(train_W, train_X)
        else:
            pi_train, propensity_converged = _fit_cf_propensity(train_W, train_X, train_A)
            if not propensity_converged:
                raise RuntimeError(f"Fold {fold_id}'s cfP logistic regression did not converge.")

        R_train = 1.0 / (train_A * pi_train + (1.0 - train_A) * (1.0 - pi_train))
        t_hat, used_lstsq_q, q_first_stage_r2 = _solve_2sls(
            R_train, train_Z, train_W, train_A, train_X[:, 0], train_X[:, 1],
        )
        q_seconds = time.monotonic() - q_start

        eval_W = fold_eval['W'].values
        eval_Z = fold_eval['Z'].values
        eval_X = fold_eval[['X1', 'X2']].values
        eval_A = fold_eval['A'].values
        eval_ones_a = np.ones(len(eval_idx))
        eval_zeros_a = np.zeros(len(eval_idx))

        # Predictions always plug in the ACTUAL W/Z, never a first-stage
        # fitted value.
        h_observed_oof[eval_idx] = _predict_ls_linear(b_hat, eval_W, eval_A, eval_X)
        h0_oof[eval_idx] = _predict_ls_linear(b_hat, eval_W, eval_zeros_a, eval_X)
        h1_oof[eval_idx] = _predict_ls_linear(b_hat, eval_W, eval_ones_a, eval_X)
        q_observed_oof[eval_idx] = _predict_ls_linear(t_hat, eval_Z, eval_A, eval_X)

        test_h0_per_fold.append(_predict_ls_linear(b_hat, test_W, test_zeros_a, test_X))
        test_h1_per_fold.append(_predict_ls_linear(b_hat, test_W, test_ones_a, test_X))
        test_q0_per_fold.append(_predict_ls_linear(t_hat, test_Z, test_zeros_a, test_X))
        test_q1_per_fold.append(_predict_ls_linear(t_hat, test_Z, test_ones_a, test_X))

        fold_diagnostics_h.append({
            "fold_id": fold_id,
            "solve_success": bool(np.all(np.isfinite(b_hat))),
            "used_lstsq": bool(used_lstsq_h),
            "train_seconds": h_seconds,
            "propensity_min": None,
            "propensity_max": None,
            "first_stage_r2": h_first_stage_r2,
        })
        fold_diagnostics_q.append({
            "fold_id": fold_id,
            "solve_success": bool(np.all(np.isfinite(t_hat))),
            "used_lstsq": bool(used_lstsq_q),
            "train_seconds": q_seconds,
            "propensity_min": float(np.min(pi_train)),
            "propensity_max": float(np.max(pi_train)),
            "first_stage_r2": q_first_stage_r2,
        })

    return {
        "h_observed_oof": h_observed_oof,
        "h0_oof": h0_oof,
        "h1_oof": h1_oof,
        "q_observed_oof": q_observed_oof,
        "h0_test": np.mean(np.stack(test_h0_per_fold, axis=0), axis=0),
        "h1_test": np.mean(np.stack(test_h1_per_fold, axis=0), axis=0),
        "q0_test": np.mean(np.stack(test_q0_per_fold, axis=0), axis=0),
        "q1_test": np.mean(np.stack(test_q1_per_fold, axis=0), axis=0),
        "fold_diagnostics_h": fold_diagnostics_h,
        "fold_diagnostics_q": fold_diagnostics_q,
    }


# ---------------------------------------------------------------------------
# NMMR-U/V dispatch
# ---------------------------------------------------------------------------

def nmmr_method_param_overrides(method: str, n: int) -> Dict[str, Any]:
    """
    Per-method train_params overrides applied on top of the frozen config
    n is the repetition's training sample size,
    which sets the clipping levels via output_clip_levels(n). Returns the same
    overrides for H and Q (each network only reads its own clip key).
    """
    if method not in NMMR_METHODS:
        raise ValueError(f"Unknown NMMR method {method!r}; expected one of {NMMR_METHODS}.")
    overrides: Dict[str, Any] = {}
    if method in CLIPPED_METHODS:
        b_q, b_h = output_clip_levels(n)
        overrides.update(q_output_clip=b_q, h_output_clip=b_h)
    if method in ("nmmr_c", "nmmr_c_noclip", "nmmr_c_tuned", "nmmr_c_rec", "nmmr_c_reshuffle"):
        overrides.update(diag_weight_rule="corrected", use_u_statistic=False, loss_name="diag_corrected")
    if method == "nmmr_c_rec":
        overrides.update(record_train_objective=True)
    if method == "nmmr_c_reshuffle":
        overrides.update(reshuffle_offset=1)
    if method in FULL_BATCH_METHOD_PARAMS:
        overrides.update(diag_weight_rule=None, use_u_statistic=False, loss_name="V_full_batch",
                         **FULL_BATCH_METHOD_PARAMS[method])
    if method == "nmmr_vfull":
        overrides.update(full_pairing=True, diag_weight_rule=None, use_u_statistic=False,
                         loss_name="V_full_pairing")
    return overrides


def run_nmmr_method(
    method: str,
    train_dataset: Any,
    test_dataset: Any,
    fold_plan: FoldPlan,
    rep_seeds: RepetitionSeeds,
    h_train_params: Dict[str, Any],
    q_train_params: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Fit H and Q (NMMR-U or NMMR-V, picked by which train_params are passed
    in) on the SAME externally-built `fold_plan`, and return the unified
    prediction set.
    """
    from src.models.NMMRh.nmmr_h_experiments import _run_cross_fitting as run_cf_h
    from src.models.NMMRq.nmmr_q_experiments import _run_cross_fitting as run_cf_q

    q_init_seed = _derive_bridge_init_seed(rep_seeds.init_seed, method, "Q")
    h_init_seed = _derive_bridge_init_seed(rep_seeds.init_seed, method, "H")
    overrides = nmmr_method_param_overrides(method, len(train_dataset))
    q_train_params = {**q_train_params, **overrides}
    h_train_params = {**h_train_params, **overrides}

    _, _, q_oof, q_fold_diag, q_test = run_cf_q(
        data_name="sgd", dataset=train_dataset, n_splits=fold_plan.n_splits,
        train_params=q_train_params, data_configs={}, random_seed=rep_seeds.split_seed,
        log_folder=None, tag=f"{method}_q", fold_plan=fold_plan.splits,
        init_seed=q_init_seed, test_dataset=test_dataset,
    )
    _, _, h_oof, h_fold_diag, h_test = run_cf_h(
        data_name="sgd", dataset=train_dataset, n_splits=fold_plan.n_splits,
        train_params=h_train_params, data_configs={}, random_seed=rep_seeds.split_seed,
        log_folder=None, tag=f"{method}_h", fold_plan=fold_plan.splits,
        init_seed=h_init_seed, test_dataset=test_dataset,
    )
    return {
        "q_observed_oof": q_oof.reshape(-1),
        "h_observed_oof": h_oof["h_fact"].reshape(-1),
        "h0_oof": h_oof["h_0"].reshape(-1),
        "h1_oof": h_oof["h_1"].reshape(-1),
        "q0_test": q_test["q0_test"],
        "q1_test": q_test["q1_test"],
        "h0_test": h_test["h0_test"],
        "h1_test": h_test["h1_test"],
        "fold_diagnostics_h": h_fold_diag,
        "fold_diagnostics_q": q_fold_diag,
    }


class NonFiniteResultError(RuntimeError):
    """Raised when one of a method's REQUIRED results (OOF/test bridge
    predictions, POR/PIPW/PDR, bridge MSE, held-out moment risk) contains
    NaN/Inf. Only finiteness is checked here -- never a
    distance-from-truth threshold, a runtime budget, or whether training
    used every available epoch."""


def _require_finite(name: str, values: Any) -> None:
    arr = np.asarray(values, dtype=float)
    if not np.all(np.isfinite(arr)):
        raise NonFiniteResultError(f"{name} contains NaN/Inf.")


# Union schema for common/fold_diagnostics.csv: NMMR rows and
# parametric_proximal rows report different diagnostics (training-loop vs.
# solver), and oracle reports none at all -- every row still carries every
# column (unused ones left as None/empty) so appending rows from different
# methods into the SAME csv never misaligns columns.
_FOLD_DIAG_COLUMNS: Tuple[str, ...] = (
    "method_id", "bridge_type", "fold_id",
    "best_epoch", "stop_reason", "held_out_moment_risk", "train_seconds", "best_state_restored",
    "solve_success", "used_lstsq", "moment_residual_norm",
    "propensity_min", "propensity_max",
    "first_stage_r2",
)


def _make_fold_diag_row(method_id: str, bridge_type: str, fold_id: int, **kwargs: Any) -> Dict[str, Any]:
    unknown = set(kwargs) - set(_FOLD_DIAG_COLUMNS)
    if unknown:
        raise KeyError(f"Unknown fold diagnostic column(s): {sorted(unknown)}.")
    row = {col: None for col in _FOLD_DIAG_COLUMNS}
    row.update(method_id=method_id, bridge_type=bridge_type, fold_id=fold_id, **kwargs)
    return row


def compute_clip_diagnostics(method: str, n: int, preds: Dict[str, Any]) -> Dict[str, Any]:
    """
    Share of predictions at or beyond the planned clipping levels
    output_clip_levels(n), over the OOF and test
    predictions of both bridges. For a clipped method this is the fraction of
    clipped predictions; for any other method it is the fraction that WOULD
    have been clipped, so the premise that clipping is inactive can be
    checked for every method. A relative tolerance of 1e-6 counts values
    sitting exactly on the clip level.
    """
    b_q, b_h = output_clip_levels(n)
    q_all = np.concatenate([np.asarray(preds[k], dtype=float).reshape(-1)
                            for k in ("q_observed_oof", "q0_test", "q1_test")])
    h_all = np.concatenate([np.asarray(preds[k], dtype=float).reshape(-1)
                            for k in ("h0_oof", "h1_oof", "h0_test", "h1_test")])
    tol = 1.0 - 1e-6
    return {
        "clipping_applied": method in CLIPPED_METHODS,
        "q_clip_level": b_q,
        "h_clip_level": b_h,
        "q_clip_frac": float(np.mean(q_all >= b_q * tol)),
        "h_clip_frac": float(np.mean(np.abs(h_all) >= b_h * tol)),
    }


def compute_method_results(
    method: str,
    variant: str,
    train_dataset: Any,
    test_dataset: Any,
    fold_plan: FoldPlan,
    rep_seeds: RepetitionSeeds,
    h_train_params: Dict[str, Any],
    q_train_params: Dict[str, Any],
    scenario: ScenarioSpec,
) -> Tuple[Dict[str, Any], Dict[str, Any], List[Dict[str, Any]], Dict[str, np.ndarray]]:
    """
    One (method, variant)'s bridge-error row (E1), effect row (E2),
    per-fold training-diagnostic rows, and the raw OOF/test prediction
    arrays (for the caller to persist as that repetition's prediction
    payload; this function and the run_*_method functions never write a
    result file themselves) for one repetition, computed from a single H/Q
    fit that serves both E1 and E2.
    `h_train_params`/`q_train_params` are only used (and only required) for
    "nmmr_u"/"nmmr_v"; every other method ignores them (no frozen config
    involved at all). `variant` is only meaningful for "ls"/"ls_qf"/"2sls"
    ("oracleP"/"cfP"); every other method ignores it.

    Raises `NonFiniteResultError` if any required result
    -- OOF/test predictions, POR/PIPW/PDR, bridge MSE, (NMMR only) held-out
    moment risk -- is not finite; the caller records that as a failure
    instead of writing a row. A parametric_proximal fold whose Q solver
    does not converge, or an ls/ls_qf/2sls cfP fold whose propensity
    logistic regression does not converge, raises in its own run_*_method
    function, caught the same way. h_train_seconds/q_train_seconds (summed from each
    bridge's own fold_diagnostics -- 0 for oracle, which has none) and
    evaluation_seconds (everything else) are purely diagnostic and never
    gate success.
    """
    t_start = time.monotonic()
    if method == "oracle":
        preds = run_oracle_method(train_dataset, test_dataset, scenario)
    elif method == "parametric_proximal":
        preds = run_parametric_proximal_method(train_dataset, test_dataset, fold_plan)
    elif method == "ls":
        preds = run_ls_method(train_dataset, test_dataset, fold_plan, scenario, variant)
    elif method == "ls_qf":
        preds = run_ls_qf_method(train_dataset, test_dataset, fold_plan, scenario, variant)
    elif method == "2sls":
        preds = run_2sls_method(train_dataset, test_dataset, fold_plan, scenario, variant)
    elif method in NMMR_METHODS:
        preds = run_nmmr_method(
            method, train_dataset, test_dataset, fold_plan, rep_seeds, h_train_params, q_train_params,
        )
    else:
        raise ValueError(f"Unknown method {method!r}; expected one of {ALLOWED_METHODS}.")

    _require_finite("q_observed_oof", preds["q_observed_oof"])
    _require_finite("h_observed_oof", preds["h_observed_oof"])
    _require_finite("h0_oof", preds["h0_oof"])
    _require_finite("h1_oof", preds["h1_oof"])
    _require_finite("h0_test", preds["h0_test"])
    _require_finite("h1_test", preds["h1_test"])
    _require_finite("q0_test", preds["q0_test"])
    _require_finite("q1_test", preds["q1_test"])
    if method in NMMR_METHODS:
        # held-out moment risk is a training diagnostic specific to NMMR's
        # own fold_diagnostics shape; parametric_proximal/oracle don't have it.
        for d in preds["fold_diagnostics_h"] + preds["fold_diagnostics_q"]:
            _require_finite(f"held_out_moment_risk (fold {d['fold']})", d["moment_risk"])

    y = train_dataset.Y.detach().cpu().numpy().reshape(-1)
    a = train_dataset.A.detach().cpu().numpy().reshape(-1)
    effect = compute_effect_scores(
        y=y, a=a, q_observed=preds["q_observed_oof"], h_observed=preds["h_observed_oof"],
        h1=preds["h1_oof"], h0=preds["h0_oof"],
    )
    _require_finite("tau_por", effect["tau_por"])
    _require_finite("tau_pipw", effect["tau_pipw"])
    _require_finite("tau_pdr", effect["tau_pdr"])

    n_test = len(test_dataset)
    test_y = test_dataset.Y.detach().cpu().numpy().reshape(-1)
    test_a = test_dataset.A.detach().cpu().numpy().reshape(-1)
    test_w = test_dataset.W.detach().cpu().numpy().reshape(-1)
    test_z = test_dataset.Z.detach().cpu().numpy().reshape(-1)
    test_x = test_dataset.X.detach().cpu().numpy()
    zeros = np.zeros(n_test)
    ones = np.ones(n_test)
    true_h0 = scenario.true_h(test_w, zeros, test_x)
    true_h1 = scenario.true_h(test_w, ones, test_x)
    true_q0 = scenario.true_q(test_z, zeros, test_x)
    true_q1 = scenario.true_q(test_z, ones, test_x)

    h_mse_a0 = compute_bridge_mse(preds["h0_test"], true_h0)
    h_mse_a1 = compute_bridge_mse(preds["h1_test"], true_h1)
    q_mse_a0 = compute_bridge_mse(preds["q0_test"], true_q0)
    q_mse_a1 = compute_bridge_mse(preds["q1_test"], true_q1)
    _require_finite("h_mse", [h_mse_a0, h_mse_a1])
    _require_finite("q_mse", [q_mse_a0, q_mse_a1])

    h_mae_a0 = compute_bridge_mae(preds["h0_test"], true_h0)
    h_mae_a1 = compute_bridge_mae(preds["h1_test"], true_h1)
    q_mae_a0 = compute_bridge_mae(preds["q0_test"], true_q0)
    q_mae_a1 = compute_bridge_mae(preds["q1_test"], true_q1)

    q_diag = compute_q_distribution_diagnostics(np.concatenate([preds["q0_test"], preds["q1_test"]]))
    clip_diag = compute_clip_diagnostics(method, len(train_dataset), preds)

    # Fixed, finite-dimensional independent-test-set moments: diagnostic only, never a
    # failure gate (no threshold is applied to them below).
    h_moments = compute_h_test_moments(
        y=test_y, a=test_a, z=test_z, x1=test_x[:, 0], x2=test_x[:, 1],
        h0=preds["h0_test"], h1=preds["h1_test"],
    )
    q_moments = compute_q_test_moments(
        a=test_a, w=test_w, x1=test_x[:, 0], x2=test_x[:, 1],
        q0=preds["q0_test"], q1=preds["q1_test"],
    )
    t_eval_done = time.monotonic()

    h_train_seconds = float(sum(d["train_seconds"] for d in preds["fold_diagnostics_h"]))
    q_train_seconds = float(sum(d["train_seconds"] for d in preds["fold_diagnostics_q"]))
    total_seconds = t_eval_done - t_start
    # Everything NOT spent inside the fold loop's own fit step (OOF/test
    # prediction, plus the effect/bridge-error combination here) -- neither
    # _run_cross_fitting nor run_parametric_proximal_method separately times
    # its post-fit prediction step, so this is a simple diagnostic
    # approximation, not a precise breakdown. h_train_seconds/q_train_seconds
    # are always 0 for oracle (no fit at all, see run_oracle_method), but
    # oracle still spends nonzero time evaluating true_h/true_q and the
    # effect/bridge-error formulas, so evaluation_seconds/total_seconds are
    # NOT 0 for it.
    evaluation_seconds = max(0.0, total_seconds - h_train_seconds - q_train_seconds)

    bridge_row = {
        "h_mse_a0": h_mse_a0, "h_mse_a1": h_mse_a1, "h_mse": (h_mse_a0 + h_mse_a1) / 2.0,
        "h_mae_a0": h_mae_a0, "h_mae_a1": h_mae_a1, "h_mae": (h_mae_a0 + h_mae_a1) / 2.0,
        "q_mse_a0": q_mse_a0, "q_mse_a1": q_mse_a1, "q_mse": (q_mse_a0 + q_mse_a1) / 2.0,
        "q_mae_a0": q_mae_a0, "q_mae_a1": q_mae_a1, "q_mae": (q_mae_a0 + q_mae_a1) / 2.0,
        **h_moments, **q_moments,
        **q_diag,
        **clip_diag,
    }
    effect_row = {
        "tau_por": effect["tau_por"], "tau_pipw": effect["tau_pipw"], "tau_pdr": effect["tau_pdr"],
        "se_pdr": effect["se_pdr"], "ci_lower_pdr": effect["ci_lower_pdr"], "ci_upper_pdr": effect["ci_upper_pdr"],
        "h_train_seconds": h_train_seconds, "q_train_seconds": q_train_seconds,
        "evaluation_seconds": evaluation_seconds, "total_seconds": total_seconds,
    }

    fold_diag_rows: List[Dict[str, Any]] = []
    if method in NMMR_METHODS:
        for bridge_type, diags in (("H", preds["fold_diagnostics_h"]), ("Q", preds["fold_diagnostics_q"])):
            for d in diags:
                fold_diag_rows.append(_make_fold_diag_row(
                    method_id=method, bridge_type=bridge_type, fold_id=d["fold"],
                    best_epoch=d["best_epoch"], stop_reason=d["stop_reason"],
                    held_out_moment_risk=d["moment_risk"], train_seconds=d["train_seconds"],
                    best_state_restored=d["best_state_restored"],
                ))
    elif method == "parametric_proximal":
        for bridge_type, diags in (("H", preds["fold_diagnostics_h"]), ("Q", preds["fold_diagnostics_q"])):
            for d in diags:
                fold_diag_rows.append(_make_fold_diag_row(
                    method_id=method, bridge_type=bridge_type, fold_id=d["fold_id"],
                    solve_success=d["solve_success"], train_seconds=d["train_seconds"],
                    used_lstsq=d["used_lstsq"], moment_residual_norm=d["moment_residual_norm"],
                ))
    elif method in ("ls", "ls_qf"):
        for bridge_type, diags in (("H", preds["fold_diagnostics_h"]), ("Q", preds["fold_diagnostics_q"])):
            for d in diags:
                fold_diag_rows.append(_make_fold_diag_row(
                    method_id=method, bridge_type=bridge_type, fold_id=d["fold_id"],
                    solve_success=d["solve_success"], train_seconds=d["train_seconds"],
                    used_lstsq=d["used_lstsq"],
                    propensity_min=d["propensity_min"], propensity_max=d["propensity_max"],
                ))
    elif method == "2sls":
        for bridge_type, diags in (("H", preds["fold_diagnostics_h"]), ("Q", preds["fold_diagnostics_q"])):
            for d in diags:
                fold_diag_rows.append(_make_fold_diag_row(
                    method_id=method, bridge_type=bridge_type, fold_id=d["fold_id"],
                    solve_success=d["solve_success"], train_seconds=d["train_seconds"],
                    used_lstsq=d["used_lstsq"],
                    propensity_min=d["propensity_min"], propensity_max=d["propensity_max"],
                    first_stage_r2=d["first_stage_r2"],
                ))
    # oracle: no fold diagnostics (no fake best_epoch/stop_reason/training records).

    # The 8 arrays persisted per (scenario,n,repetition,method,variant) -- plain numpy
    # arrays from THIS already-completed fit, never retrained to produce
    # them, and never model weights/epoch logs.
    prediction_payload: Dict[str, np.ndarray] = {
        "h_observed_oof": np.asarray(preds["h_observed_oof"], dtype=float),
        "h0_oof": np.asarray(preds["h0_oof"], dtype=float),
        "h1_oof": np.asarray(preds["h1_oof"], dtype=float),
        "q_observed_oof": np.asarray(preds["q_observed_oof"], dtype=float),
        "h0_test": np.asarray(preds["h0_test"], dtype=float),
        "h1_test": np.asarray(preds["h1_test"], dtype=float),
        "q0_test": np.asarray(preds["q0_test"], dtype=float),
        "q1_test": np.asarray(preds["q1_test"], dtype=float),
    }
    # abs-U training diagnostics of the treatment bridge, one value per fold, kept
    # with the predictions (not in fold_diagnostics.csv, whose columns are fixed).
    if method in NMMR_METHODS:
        q_folds = preds["fold_diagnostics_q"]
        if q_folds and "abs_u_neg_batch_share" in q_folds[0]:
            for key in ABS_U_DIAGNOSTIC_KEYS:
                prediction_payload[f"q_{key}"] = np.array(
                    [np.nan if d.get(key) is None else d[key] for d in q_folds], dtype=float)
        # Full-batch V and training-objective diagnostics, one value per fold and bridge.
        for prefix, folds in (("h", preds["fold_diagnostics_h"]), ("q", q_folds)):
            for key in EXTRA_DIAGNOSTIC_KEYS:
                if folds and key in folds[0]:
                    prediction_payload[f"{prefix}_{key}"] = np.array(
                        [np.nan if d.get(key) is None else d[key] for d in folds], dtype=float)

    return bridge_row, effect_row, fold_diag_rows, prediction_payload


# ---------------------------------------------------------------------------
# Result files: run_config.json + the five CSVs, append-only. No resume
# support (see run_sgd_protocol's docstring) -- every real run starts from
# a brand-new, empty output_dir.
# ---------------------------------------------------------------------------

# Prediction-persistence path templates, recorded into run_config.json as documentation.
_PREDICTION_INPUTS_PATH_TEMPLATE = "common/prediction_inputs/{scenario}_n{n}_rep{repetition:04d}.npz"
_PREDICTIONS_PATH_TEMPLATE_NO_VARIANT = "predictions/{scenario}/n{n}/rep{repetition:04d}/{method}.npz"
_PREDICTIONS_PATH_TEMPLATE_WITH_VARIANT = "predictions/{scenario}/n{n}/rep{repetition:04d}/{method}__{variant}.npz"


def _prediction_inputs_path(output_dir: Path, scenario_id: str, n: int, repetition: int) -> Path:
    return Path(output_dir) / _PREDICTION_INPUTS_PATH_TEMPLATE.format(
        scenario=scenario_id, n=n, repetition=repetition,
    )


def _predictions_path(output_dir: Path, scenario_id: str, n: int, repetition: int, method: str, variant: str) -> Path:
    if variant:
        template = _PREDICTIONS_PATH_TEMPLATE_WITH_VARIANT
    else:
        template = _PREDICTIONS_PATH_TEMPLATE_NO_VARIANT
    return Path(output_dir) / template.format(scenario=scenario_id, n=n, repetition=repetition, method=method, variant=variant)


def build_run_config(
    run_stage: str,
    scenario_ids: Sequence[str],
    methods: Sequence[str],
    sample_sizes: Sequence[int],
    repetitions: int,
    test_size: int,
    n_splits: int,
    base_seed: int,
    frozen_config_hashes: Dict[str, str],
    repetition_start: int = 1,
) -> Dict[str, Any]:
    config: Dict[str, Any] = {
        "run_stage": run_stage,
        "scenarios": list(scenario_ids),
        "methods": list(methods),
        "sample_sizes": list(sample_sizes),
        "repetitions": repetitions,
        "test_size": test_size,
        "n_splits": n_splits,
        "base_seed": base_seed,
        "frozen_config_hashes": dict(sorted(frozen_config_hashes.items())),
        **({"repetition_start": repetition_start} if repetition_start != 1 else {}),
        "software_version": _get_git_commit(),
        # Recomputability record: every (scenario,n,repetition) saves one common
        # train/test input npz, every successful (scenario,n,repetition,
        # method,variant) saves one OOF/test prediction npz, and the test
        # moments below use these fixed feature orders -- never a tunable
        # knob, never model weights/epoch logs.
        "prediction_persistence": {
            "format": "numpy.savez_compressed",
            "common_inputs_path_template": _PREDICTION_INPUTS_PATH_TEMPLATE,
            "predictions_path_template_no_variant": _PREDICTIONS_PATH_TEMPLATE_NO_VARIANT,
            "predictions_path_template_with_variant": _PREDICTIONS_PATH_TEMPLATE_WITH_VARIANT,
            "h_moment_features": list(H_MOMENT_FEATURE_NAMES),
            "q_moment_features_per_treatment_level": list(Q_MOMENT_FEATURE_NAMES),
        },
    }
    nmmr_in_run = [m for m in methods if m in NMMR_METHODS]
    if nmmr_in_run:
        # Reproducibility record of the neural-method settings; the values
        # live in code, not in a CLI flag.
        config["nmmr_settings"] = {
            "checkpoint_criterion": "u_statistic (trainer default; see resolve_checkpoint_criterion)",
            "frozen_config_ids": {m: list(METHOD_FROZEN_IDS[m]) for m in nmmr_in_run},
            "clipped_methods": [m for m in nmmr_in_run if m in CLIPPED_METHODS],
            "output_clip_rule": "B_q = 10*log(n)/log(500), B_h = 20*sqrt(log(n)/log(500)), n = repetition training size",
            "nmmr_c_overrides": "diag_weight_rule=corrected (tau = 1/(n_train-1)), loss_name=diag_corrected, plus output clipping",
        }
        if any(m in FULL_BATCH_METHOD_PARAMS for m in nmmr_in_run):
            config["nmmr_settings"]["full_batch_overrides"] = {
                m: FULL_BATCH_METHOD_PARAMS[m] for m in nmmr_in_run if m in FULL_BATCH_METHOD_PARAMS}
            config["nmmr_settings"]["full_batch_note"] = (
                "loss c * R_V (c = n_tr/(n_tr-1)), nmmr_c's configs and clipping; see check_full_batch_config")
        if "nmmr_vfull" in nmmr_in_run:
            config["nmmr_settings"]["nmmr_vfull_overrides"] = (
                "full_pairing=True (each batch row paired with all gradient-training rows; expected gradient = "
                "grad of full-sample V), loss_name=V_full_pairing, plus output clipping; H-V/Q-V configs")
    if "ls" in methods:
        # Fixed cfP settings, recorded for reproducibility (not tuned, not a CLI flag).
        config["ls_settings"] = {
            "variants": list(LS_VARIANTS),
            "cfP_solver": "lbfgs",
            "cfP_penalty": None,
            "cfP_max_iter": _CFP_MAX_ITER,
            "propensity_clipping": None,
        }
    if "ls_qf" in methods:
        # Same fixed-ahead-of-time cfP settings as "ls", plus the fixed
        # 14-column quadratic feature order for H/Q -- reproducibility only, not a CLI flag.
        config["ls_qf_settings"] = {
            "variants": list(LS_VARIANTS),
            "h_feature_names": list(LS_QF_H_FEATURE_NAMES),
            "q_feature_names": list(LS_QF_Q_FEATURE_NAMES),
            "cfP_solver": "lbfgs",
            "cfP_penalty": None,
            "cfP_max_iter": _CFP_MAX_ITER,
            "propensity_clipping": None,
        }
    if "2sls" in methods:
        # Same fixed-ahead-of-time cfP settings as "ls"/"ls_qf", plus the
        # fixed endogenous/instrument/exogenous roles for H/Q
        # -- reproducibility only, not a CLI flag or a tuning knob.
        config["2sls_settings"] = {
            "variants": list(LS_VARIANTS),
            "h_endogenous": "W", "h_instrument": "Z", "h_exogenous": ["A", "X1", "X2"],
            "q_endogenous": "Z", "q_instrument": "W", "q_exogenous": ["A", "X1", "X2"],
            "cfP_solver": "lbfgs",
            "cfP_penalty": None,
            "cfP_max_iter": _CFP_MAX_ITER,
            "propensity_clipping": None,
        }
    return config


def ensure_run_config(output_dir: Path, run_config: Dict[str, Any]) -> None:
    """
    Writes run_config.json -- and REFUSES to run at all if `output_dir`
    already has one (no resume/checkpoint support, see this module's
    docstring: every real run must use a brand-new --output_dir; delete an
    incomplete one and start over rather than pointing a new run at it).
    """
    path = Path(output_dir) / "run_config.json"
    if path.exists():
        raise FileExistsError(
            f"{path} already exists. Each run must use a brand-new --output_dir; if a "
            "previous run into this directory was interrupted or failed, delete the whole "
            "directory and run again from scratch instead of pointing another run at it."
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(run_config, indent=2, sort_keys=True, default=str))


def _append_rows(csv_path: Path, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        return
    csv_path = Path(csv_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    write_header = not csv_path.exists()
    df.to_csv(csv_path, mode="a", header=write_header, index=False)


# ---------------------------------------------------------------------------
# Top-level orchestration
# ---------------------------------------------------------------------------

def run_sgd_protocol(
    run_stage: str,
    scenario_ids: Sequence[str],
    methods: Sequence[str],
    sample_sizes: Sequence[int],
    repetitions: int,
    test_size: int,
    n_splits: int,
    base_seed: int,
    frozen_config_paths: Dict[str, Path],
    output_dir: Path,
    repetition_start: int = 1,
) -> Dict[str, int]:
    """
    Run P0/E1/E2's shared SGD protocol for every (scenario, n, repetition,
    method) combination, writing the minimal result structure under
    `output_dir`.

    Repetitions repetition_start..repetitions are run (default 1..repetitions).
    Each repetition's seeds depend only on (base_seed, scenario, n, repetition),
    so splitting 1..R into several runs with different repetition_start gives the
    same per-repetition results as one run over 1..R. One method's failure is recorded in common/failures.csv
    and does not stop the rest of that repetition or any other repetition.
    Requesting a disabled scenario, or a method outside
    `ALLOWED_METHODS`, fails immediately and loudly instead.

    No resume support: `ensure_run_config` requires a brand-new
    `output_dir` (see this module's docstring) -- every (scenario, n,
    repetition, method) combination requested is always run, and every row
    is always freshly appended.
    """
    if not isinstance(repetition_start, int) or not 1 <= repetition_start <= repetitions:
        raise ValueError(f"repetition_start must be an integer in [1, repetitions={repetitions}], got {repetition_start!r}.")
    unknown_methods = [m for m in methods if m not in ALLOWED_METHODS]
    if unknown_methods:
        raise ValueError(
            f"Supported methods are {ALLOWED_METHODS}; got unsupported "
            f"{unknown_methods}. RKHS is not implemented yet."
        )
    # "ls"/"ls_qf" each always expand into BOTH their pre-defined propensity
    # variants as separate (method, variant) run specs -- never one merged
    # row, never just one variant.
    # Every other method keeps variant="".
    run_specs: List[Tuple[str, str]] = []
    for method in methods:
        if method in _VARIANT_EXPANDED_METHODS:
            run_specs.extend((method, variant) for variant in LS_VARIANTS)
        else:
            run_specs.append((method, ""))

    # Resolve every requested scenario up front (raises immediately for an
    # unknown/disabled one -- never buried as a per-repetition failure row).
    scenarios: Dict[str, ScenarioSpec] = {sid: get_scenario(sid) for sid in scenario_ids}

    output_dir = Path(output_dir)
    frozen_configs: Dict[str, Tuple[FrozenConfig, Dict[str, Any]]] = {}
    frozen_config_hashes: Dict[str, str] = {}
    for method in methods:
        if method not in METHODS_REQUIRING_FROZEN_CONFIG:
            continue  # oracle/parametric_proximal: no frozen config at all.
        for method_id in METHOD_FROZEN_IDS[method]:
            if method_id in frozen_configs:
                continue
            if method_id not in frozen_config_paths:
                raise KeyError(f"Missing frozen_config_paths entry for {method_id!r} (required by --methods {method}).")
            frozen, train_params = load_frozen_config(frozen_config_paths[method_id], method_id, n_splits)
            frozen_configs[method_id] = (frozen, train_params)
            frozen_config_hashes[method_id] = frozen.config_hash()

    run_config = build_run_config(
        run_stage, scenario_ids, methods, sample_sizes, repetitions, test_size, n_splits, base_seed,
        frozen_config_hashes, repetition_start=repetition_start,
    )
    ensure_run_config(output_dir, run_config)

    repetitions_csv = output_dir / "common" / "repetitions.csv"
    folds_csv = output_dir / "common" / "folds.csv"
    failures_csv = output_dir / "common" / "failures.csv"
    fold_diagnostics_csv = output_dir / "common" / "fold_diagnostics.csv"
    bridge_csv = output_dir / "e1" / "bridge_results.csv"
    effect_csv = output_dir / "e2" / "effect_results.csv"

    summary = {"attempted": 0, "succeeded": 0, "failed": 0}
    device = get_device()

    for scenario_id in scenario_ids:
        scenario = scenarios[scenario_id]
        for n in sample_sizes:
            for repetition in range(repetition_start, repetitions + 1):
                rep_seeds = derive_repetition_seeds(base_seed, scenario_id, n, repetition)
                train_df = scenario.generate_train(n, rep_seeds.data_seed)
                test_df = scenario.generate_test(test_size, rep_seeds.test_seed)
                train_dataset = SGDDataset(csv_path='', df=train_df, device=device)
                test_dataset = SGDDataset(csv_path='', df=test_df, device=device)

                try:
                    fold_plan = build_fold_plan(train_dataset, n_splits, rep_seeds.split_seed)
                except ValueError as exc:
                    summary["attempted"] += len(run_specs)
                    summary["failed"] += len(run_specs)
                    _append_rows(failures_csv, [{
                        "run_stage": run_stage, "scenario": scenario_id, "n": n, "repetition": repetition,
                        "method": method, "variant": variant, "failure_stage": "fold_plan",
                        "failure_reason": f"{type(exc).__name__}: {exc}",
                    } for method, variant in run_specs])
                    continue

                _append_rows(repetitions_csv, [{
                    "run_stage": run_stage, "scenario": scenario_id, "n": n, "repetition": repetition,
                    "data_seed": rep_seeds.data_seed, "test_seed": rep_seeds.test_seed,
                    "split_seed": rep_seeds.split_seed, "init_seed": rep_seeds.init_seed,
                    "data_hash": _dataframe_sha256(train_df), "test_hash": _dataframe_sha256(test_df),
                    "fold_plan_hash": fold_plan.fold_plan_hash,
                }])
                _append_rows(folds_csv, [
                    {"run_stage": run_stage, "scenario": scenario_id, "n": n, "repetition": repetition, **asdict(r)}
                    for r in fold_plan.records
                ])

                # Common train/test input arrays, saved ONCE per
                # (scenario,n,repetition), shared by every method's
                # predictions; only after the fold plan succeeds. Never the
                # DataFrame object, model weights, U, epoch logs, or
                # GPU/CPU info.
                inputs_path = _prediction_inputs_path(output_dir, scenario_id, n, repetition)
                inputs_path.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(
                    inputs_path,
                    train_y=train_df['Y'].values, train_a=train_df['A'].values,
                    train_z=train_df['Z'].values, train_w=train_df['W'].values,
                    train_x1=train_df['X1'].values, train_x2=train_df['X2'].values,
                    test_y=test_df['Y'].values, test_a=test_df['A'].values,
                    test_z=test_df['Z'].values, test_w=test_df['W'].values,
                    test_x1=test_df['X1'].values, test_x2=test_df['X2'].values,
                )

                for method, variant in run_specs:
                    summary["attempted"] += 1
                    h_train_params = q_train_params = None
                    if method in METHODS_REQUIRING_FROZEN_CONFIG:
                        h_id, q_id = METHOD_FROZEN_IDS[method]
                        _, h_train_params = frozen_configs[h_id]
                        _, q_train_params = frozen_configs[q_id]
                    key_row = {
                        "run_stage": run_stage, "scenario": scenario_id, "n": n,
                        "repetition": repetition, "method": method, "variant": variant,
                    }
                    try:
                        bridge_row, effect_row, fold_diag_rows, prediction_payload = compute_method_results(
                            method, variant, train_dataset, test_dataset, fold_plan, rep_seeds,
                            h_train_params, q_train_params, scenario,
                        )
                    except Exception as exc:  # noqa: BLE001 -- deliberate: one method's failure must not stop the rest.
                        summary["failed"] += 1
                        _append_rows(failures_csv, [{
                            **key_row, "failure_stage": "fit_or_predict",
                            "failure_reason": f"{type(exc).__name__}: {exc}",
                        }])
                        continue
                    summary["succeeded"] += 1
                    _append_rows(bridge_csv, [{**key_row, **bridge_row}])
                    _append_rows(effect_csv, [{**key_row, **effect_row}])
                    _append_rows(fold_diagnostics_csv, [
                        {
                            "scenario_id": scenario_id, "repetition": repetition, "sample_size": n,
                            "variant": variant,
                            **row,
                        }
                        for row in fold_diag_rows
                    ])
                    # Persist this already-completed fit's OOF/test
                    # predictions; a failed method above never reaches this
                    # point, so it never gets a predictions file.
                    predictions_path = _predictions_path(output_dir, scenario_id, n, repetition, method, variant)
                    predictions_path.parent.mkdir(parents=True, exist_ok=True)
                    np.savez_compressed(predictions_path, **prediction_payload)

    return summary
