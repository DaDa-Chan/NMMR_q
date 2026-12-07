"""
SGD scenario registry.

S1 is the basic linear-Gaussian design (src/data/ate/sgd_pv.py, scenario=1).

S2-S4 are registered as placeholders with `enabled=False` (transformed W
and/or Z), so requesting them raises a clear error. They are unrelated to the
`scenario=2/3/4` absolute-value transforms in src/data/ate/sgd_pv.py, which use
an older numbering and must not be reused here. Their transforms, true bridges
and true ATE are not yet fixed.

NL1-NL6 keep S1's (X, A, Z, W, U) exactly and change only the outcome model, to
the nonlinear outcome functions of Zhang, Shen & Cui (2025, Table 1, their
S1-S6, in that order; their (X0, X1) are our (X1, X2)):

    Y = b0 + b1(X) A + b2(X) X + {b_w + b_a A + b3(X) A - omega} E[W|U,X] + omega W + eps,

with b0 = 2, omega = 1 and the same noise eps ~ N(0, 0.25^2) as S1. Their proxy
parameters are NOT used: S1's satisfy E[W|U,A,X] = E[W|U,X] and Z _||_ W | U,A,X,
so E[W - E[W|U,X] | A,Z,X] = 0 and the outcome bridge has the closed form

    h0(a, w, x) = b0 + b1(x) a + b2(x) x + {b_w + b_a a + b3(x) a} w.

The treatment bridge and P(A=1|W,X) depend only on the law of (A, Z, W, U | X)
and are S1's. The true ATE is E[b1(X)] + E[{b_a + b3(X)} E[W|X]] with
E[W|X] = 0.25 + 0.125 P(A=1|X) + 0.25 (X1 + X2), integrated numerically over X
(design and checks: plan/论文补充/01_非线性模拟方案.md).

NL1-NL6 never call generate_data with scenario != 1.
"""
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Optional

import numpy as np
import pandas as pd
from scipy.special import expit

from src.data.ate.sgd_pv import generate_data
from src.models.hpo_protocol import _true_h0_scenario1, _true_q0_scenario1

# The true ATE of the basic DGP is 2, independent of sample size or seed.
S1_TRUE_ATE = 2.0


@dataclass(frozen=True)
class ScenarioSpec:
    """
    Minimal, uniform scenario interface: `generate_train`/`generate_test`
    take (n, seed) and return a pandas DataFrame with the SGDDataset
    columns (X1, X2, A, Z, W, U, Y) --
    wrapping it into an SGDDataset/hashing it is the caller's job, not this
    registry's, so this module stays free of a torch/device dependency.
    `true_h(w, a, x)`/`true_q(z, a, x)` take numpy arrays (any constant `a`
    level broadcastable against `w`/`z`) and return the analytical bridge
    value. `true_propensity(w, x)` (used by the `oracleP` LS variant)
    returns the analytical P(A=1|W,X).
    All three are `None` for a disabled scenario.
    `true_regression(w, a, x)` returns the regression function
    m*(a, w, x) = E[Y | A=a, W=w, X=x], the target the diagonal term of
    in-batch V training pulls the outcome bridge towards (mechanism analysis);
    `None` where it is not available.
    """
    scenario_id: str
    enabled: bool
    generate_train: Optional[Callable[[int, int], pd.DataFrame]]
    generate_test: Optional[Callable[[int, int], pd.DataFrame]]
    true_h: Optional[Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray]]
    true_q: Optional[Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray]]
    true_propensity: Optional[Callable[[np.ndarray, np.ndarray], np.ndarray]]
    true_ate: Optional[float]
    representation_metadata: Dict[str, Any] = field(default_factory=dict)
    true_regression: Optional[Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray]] = None


def _s1_generate(n: int, seed: int) -> pd.DataFrame:
    """S1 = the unmodified basic DGP (src/data/ate/sgd_pv.py's scenario=1,
    which is itself a no-op passthrough of the base mechanism)."""
    return generate_data(n_samples=n, scenario=1, seed=seed)


def _s1_true_h(w: np.ndarray, a: np.ndarray, x: np.ndarray) -> np.ndarray:
    return _true_h0_scenario1(w, a, x)


def _s1_true_q(z: np.ndarray, a: np.ndarray, x: np.ndarray) -> np.ndarray:
    # hpo_protocol's helper takes (z, x, a); the registry's own convention
    # (matching true_h's (w, a, x)) puts the treatment level second.
    return _true_q0_scenario1(z, x, a)


def _s1_true_propensity(w: np.ndarray, x: np.ndarray) -> np.ndarray:
    """pi_0(w,x) = expit(-0.0390625 + 0.125*w - 0.15625*x1 - 0.15625*x2)
    (used by the `oracleP` LS variant)."""
    return expit(-0.0390625 + 0.125 * w - 0.15625 * x[:, 0] - 0.15625 * x[:, 1])


# --- NL1-NL6: nonlinear outcome functions on S1's (X, A, Z, W, U) ---

_NL_B0 = 2.0
_NL_OMEGA = 1.0


@dataclass(frozen=True)
class _NonlinearOutcome:
    """Outcome coefficients of one NL scenario; functions take x of shape (n, 2)."""
    b1: Callable[[np.ndarray], np.ndarray]
    b2x: Callable[[np.ndarray], np.ndarray]  # b2(X) X, a scalar per row
    b3: Callable[[np.ndarray], np.ndarray]
    b_a: float
    b_w: float
    zhang_id: str
    # E[b1(X)] + E[{b_a + b3(X)} E[W|X]] by trapezoid integration on a 8001^2
    # grid (NL6's cube roots by adaptive quadrature with a break point at 0);
    # accurate to about 1e-8.
    true_ate: float


def _sq(x: np.ndarray) -> np.ndarray:
    return x[:, 0] ** 2 + x[:, 1] ** 2


def _lin(x: np.ndarray) -> np.ndarray:
    return 0.25 * (x[:, 0] + x[:, 1])


_NONLINEAR_OUTCOMES: Dict[str, _NonlinearOutcome] = {
    "NL1": _NonlinearOutcome(
        b1=lambda x: 4 + np.abs(x[:, 0] - 1) - np.abs(x[:, 1] + 1), b2x=_sq,
        b3=lambda x: np.sin(x[:, 0]) - np.cos(x[:, 1]), b_a=-1.5, b_w=2.0,
        zhang_id="S1", true_ate=2.56041782),
    "NL2": _NonlinearOutcome(
        b1=lambda x: 4 - 4 * x[:, 0] * x[:, 1], b2x=_sq,
        b3=lambda x: x[:, 0], b_a=-3.0, b_w=2.0,
        zhang_id="S2", true_ate=2.56762295),
    "NL3": _NonlinearOutcome(
        b1=lambda x: 4 - 2 * x[:, 0] + x[:, 1], b2x=_lin,
        b3=lambda x: x[:, 1], b_a=-3.0, b_w=2.0,
        zhang_id="S3", true_ate=2.56762295),  # equals NL2's by the X1 <-> X2 symmetry of X
    "NL4": _NonlinearOutcome(
        b1=lambda x: 2 + np.cos(x[:, 0]) - np.sin(x[:, 1]), b2x=_lin,
        b3=lambda x: 3 * np.exp(x[:, 1]) - np.exp(x[:, 0]), b_a=-3.0, b_w=1.0,
        zhang_id="S4", true_ate=2.58743421),
    "NL5": _NonlinearOutcome(
        b1=lambda x: 4 + np.exp(x[:, 0]) - np.exp(2 * x[:, 1]), b2x=_lin,
        b3=lambda x: 2 * np.abs(x[:, 1] + 1) - 3 * np.abs(x[:, 0] - 1), b_a=-2.5, b_w=1.0,
        zhang_id="S5", true_ate=2.55308660),
    "NL6": _NonlinearOutcome(
        b1=lambda x: 4 + np.cbrt(x[:, 0]) - 3 * np.cbrt(x[:, 1]), b2x=_sq,
        b3=lambda x: x[:, 1] ** 2, b_a=-1.5, b_w=1.0,
        zhang_id="S6", true_ate=2.46437254),
}


def _s1_e_w_given_u_x(x: np.ndarray, u: np.ndarray) -> np.ndarray:
    """E[W|U,X] under S1's proxy parameters (it does not depend on A)."""
    return 0.25 + 0.25 * (x[:, 0] + x[:, 1]) + 0.5 * (u - 0.25 - 0.25 * (x[:, 0] + x[:, 1]))


def _s1_e_ewux_given_awx(w: np.ndarray, a: np.ndarray, x: np.ndarray) -> np.ndarray:
    """E{E[W|U,X] | A, W, X} under S1's proxy parameters.

    Given (A, X), (W, U) is bivariate normal with unit variances and covariance
    0.5, so E[U|A,W,X] = mean_U + 0.5 (W - mean_W); E[W|U,X] is linear in U."""
    s = x[:, 0] + x[:, 1]
    e_u = 0.25 + 0.25 * a + 0.25 * s + 0.5 * (w - 0.25 - 0.125 * a - 0.25 * s)
    return 0.25 + 0.25 * s + 0.5 * (e_u - 0.25 - 0.25 * s)


def _s1_true_regression(w: np.ndarray, a: np.ndarray, x: np.ndarray) -> np.ndarray:
    """m*(a,w,x) = E[Y|A,W,X] of S1 (its slope in W is 2.5, against 4 for h0)."""
    return 2 + 2 * a + 0.25 * (x[:, 0] + x[:, 1]) + 2 * _s1_e_ewux_given_awx(w, a, x) + 2 * w


def _s1_outcome_mean(df: pd.DataFrame) -> np.ndarray:
    """E[Y|A,U,W,X] of S1, as in sgd_pv.generate_data."""
    x = df[["X1", "X2"]].to_numpy()
    a, w = df["A"].to_numpy(), df["W"].to_numpy()
    return 2 + 2 * a + 0.25 * (x[:, 0] + x[:, 1]) + 2 * _s1_e_w_given_u_x(x, df["U"].to_numpy()) + 2 * w


def _nonlinear_generate(spec: _NonlinearOutcome) -> Callable[[int, int], pd.DataFrame]:
    def generate(n: int, seed: int) -> pd.DataFrame:
        # Draw S1 with the same seed and keep its (X, A, Z, W, U) and its noise
        # eps = Y - E[Y|A,U,W,X]; only the outcome mean changes.
        df = generate_data(n_samples=n, scenario=1, seed=seed)
        eps = df["Y"].to_numpy() - _s1_outcome_mean(df)
        x = df[["X1", "X2"]].to_numpy()
        a, w = df["A"].to_numpy(), df["W"].to_numpy()
        coef = spec.b_w + spec.b_a * a + spec.b3(x) * a - _NL_OMEGA
        mean = (_NL_B0 + spec.b1(x) * a + spec.b2x(x)
                + coef * _s1_e_w_given_u_x(x, df["U"].to_numpy()) + _NL_OMEGA * w)
        out = df.copy()
        out["Y"] = mean + eps
        return out
    return generate


def _nonlinear_true_h(spec: _NonlinearOutcome) -> Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray]:
    def true_h(w: np.ndarray, a: np.ndarray, x: np.ndarray) -> np.ndarray:
        return _NL_B0 + spec.b1(x) * a + spec.b2x(x) + (spec.b_w + spec.b_a * a + spec.b3(x) * a) * w
    return true_h


def _nonlinear_true_regression(spec: _NonlinearOutcome) -> Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray]:
    def true_regression(w: np.ndarray, a: np.ndarray, x: np.ndarray) -> np.ndarray:
        coef = spec.b_w + spec.b_a * a + spec.b3(x) * a - _NL_OMEGA
        return (_NL_B0 + spec.b1(x) * a + spec.b2x(x)
                + coef * _s1_e_ewux_given_awx(w, a, x) + _NL_OMEGA * w)
    return true_regression


def _nonlinear_scenario(scenario_id: str) -> ScenarioSpec:
    spec = _NONLINEAR_OUTCOMES[scenario_id]
    generate = _nonlinear_generate(spec)
    return ScenarioSpec(
        scenario_id=scenario_id, enabled=True,
        generate_train=generate, generate_test=generate,
        true_h=_nonlinear_true_h(spec), true_q=_s1_true_q, true_propensity=_s1_true_propensity,
        true_ate=spec.true_ate,
        representation_metadata={
            "w_transform": "identity", "z_transform": "identity",
            "outcome": f"nonlinear_in_x (Zhang et al. 2025 {spec.zhang_id}) on S1 proxies",
        },
        true_regression=_nonlinear_true_regression(spec),
    )


def _make_disabled_scenario_error(scenario_id: str) -> Callable[..., Any]:
    def _raise(*_args: Any, **_kwargs: Any) -> Any:
        raise NotImplementedError(
            f"Scenario {scenario_id} is registered but not enabled "
            "(its transform, true bridges and true ATE are not fixed yet). It is "
            f"unrelated to the old scenario={scenario_id[-1]} generator in src/data/ate/sgd_pv.py."
        )
    return _raise


def _disabled_scenario(scenario_id: str, representation_metadata: Dict[str, Any]) -> ScenarioSpec:
    raiser = _make_disabled_scenario_error(scenario_id)
    return ScenarioSpec(
        scenario_id=scenario_id, enabled=False,
        generate_train=raiser, generate_test=raiser, true_h=raiser, true_q=raiser,
        true_propensity=raiser,
        true_ate=None, representation_metadata=representation_metadata,
    )


SCENARIOS: Dict[str, ScenarioSpec] = {
    "S1": ScenarioSpec(
        scenario_id="S1", enabled=True,
        generate_train=_s1_generate, generate_test=_s1_generate,
        true_h=_s1_true_h, true_q=_s1_true_q, true_propensity=_s1_true_propensity,
        true_ate=S1_TRUE_ATE,
        representation_metadata={"w_transform": "identity", "z_transform": "identity"},
        true_regression=_s1_true_regression,
    ),
    "S2": _disabled_scenario("S2", {"w_transform": "invertible_nonlinear(frozen pending)", "z_transform": "identity"}),
    "S3": _disabled_scenario("S3", {"w_transform": "identity", "z_transform": "invertible_nonlinear(frozen pending)"}),
    "S4": _disabled_scenario("S4", {"w_transform": "invertible_nonlinear(frozen pending)", "z_transform": "invertible_nonlinear(frozen pending)"}),
    **{sid: _nonlinear_scenario(sid) for sid in _NONLINEAR_OUTCOMES},
}


def get_scenario(scenario_id: str) -> ScenarioSpec:
    """
    Look up a scenario by id, raising a clear error for both an unknown id
    and a known-but-disabled one (never silently substituting S1 or an old
    sgd_pv.py scenario number).
    """
    if scenario_id not in SCENARIOS:
        raise ValueError(f"Unknown scenario_id {scenario_id!r}; known ids: {sorted(SCENARIOS)}.")
    spec = SCENARIOS[scenario_id]
    if not spec.enabled:
        raise ValueError(
            f"Scenario {scenario_id!r} is registered but enabled=False -- "
            "its transform, true bridges and true ATE must be fixed before it can be requested."
        )
    return spec
