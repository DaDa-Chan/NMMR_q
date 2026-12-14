"""
Causal Chamber Light Tunnel proximal data (lt_proximal_v1, Light Tunnel Mk2).

Roles (Muller et al. 2026, Appendix E; Causal Chamber dataset description):

* X = red (red LED drive, observed covariate);
* Z = led_2_uv (UV LED 2 drive, treatment-inducing proxy);
* W = pol_1 (angle of the first polariser, outcome-inducing proxy);
* A = 1(led_3_uv > 0) (binary treatment; one "on" intensity per file);
* Y = ir_3 (infrared reading under the assigned treatment; the only outcome used for fitting).

Evaluation-only columns, never passed to a fitted method: U = green (hidden
light-source drive), R0 = Y0 and R1 = Y1 (paired re-measurements with the
treatment forced off and on in the same state), pA (true assignment
probability).

Each CSV is one condition of 1,000 rows and is fitted and evaluated on its
own. Sample-dependent transforms (standardization of X, Z, W and Y) are
fitted on a training part only; fitted outcome-bridge values are mapped back
to sensor counts with that part's mean and standard deviation of Y.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from src.data.ate.rhc_protocol_data import RHCFrameDataset

LT_DATA_DIR = Path(__file__).resolve().parents[3] / "data" / "lt_proximal_v1"

# Pre-meeting scenarios: intensity 500, high proxy information, the 2 x 2 of
# confounding strength and control-function family.
LT_SCENARIOS: Dict[str, str] = {
    "LT1": "weak_confounding_linear_proxy_high_a500",
    "LT2": "weak_confounding_non_linear_proxy_high_a500",
    "LT3": "strong_confounding_linear_proxy_high_a500",
    "LT4": "strong_confounding_non_linear_proxy_high_a500",
}

FIT_COLUMNS = ["A", "Y", "Z", "W", "X"]
EVAL_COLUMNS = ["U", "R0", "R1", "pA"]
SCALED_COLUMNS = ["X", "Z", "W", "Y"]


def load_lt_frames(scenario: str, data_dir: Optional[Path] = None) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Return (fit_frame, eval_frame) for one scenario id (LT1..LT4) or file stem.
    Both keep the original row order; the row number is the join key.
    """
    stem = LT_SCENARIOS.get(scenario, scenario)
    path = Path(data_dir or LT_DATA_DIR) / f"{stem}.csv"
    raw = pd.read_csv(path)
    a = (raw["led_3_uv"] > 0).astype(float)
    if a.nunique() != 2:
        raise ValueError(f"{path}: the treatment must take both values.")
    if raw.loc[raw["led_3_uv"] > 0, "led_3_uv"].nunique() != 1:
        raise ValueError(f"{path}: expected one 'on' intensity per file.")
    fit = pd.DataFrame({"A": a, "Y": raw["ir_3"].astype(float), "Z": raw["led_2_uv"].astype(float),
                        "W": raw["pol_1"].astype(float), "X": raw["red"].astype(float)})
    ev = pd.DataFrame({"U": raw["green"].astype(float), "R0": raw["Y0"].astype(float),
                       "R1": raw["Y1"].astype(float), "pA": raw["pA"].astype(float)})
    if fit.isna().any().any() or ev.isna().any().any():
        raise ValueError(f"{path}: missing values.")
    return fit, ev


@dataclass(frozen=True)
class LtTransform:
    means: Dict[str, float]
    stds: Dict[str, float]

    def apply(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        for col in SCALED_COLUMNS:
            out[col] = (out[col].to_numpy(float) - self.means[col]) / self.stds[col]
        return out

    def outcome_to_counts(self, values) -> np.ndarray:
        """Map standardized outcome-bridge values back to sensor counts."""
        return self.means["Y"] + self.stds["Y"] * np.asarray(values, dtype=float)


def fit_lt_transform(train_df: pd.DataFrame) -> LtTransform:
    means, stds = {}, {}
    for col in SCALED_COLUMNS:
        v = train_df[col].to_numpy(float)
        sd = float(np.std(v, ddof=1))
        if not np.isfinite(sd) or sd <= 0:
            raise ValueError(f"Column {col} has zero or non-finite spread in the training part.")
        means[col], stds[col] = float(v.mean()), sd
    return LtTransform(means, stds)


def lt_dataset(frame: pd.DataFrame, fit_rows: Optional[Sequence[int]] = None, device="cpu"):
    """
    Fit the transform on ``frame.iloc[fit_rows]`` (all rows when None) and return
    (dataset over the WHOLE frame with that transform applied, transform). Rows
    outside ``fit_rows`` never influence the transform.
    """
    rows = range(len(frame)) if fit_rows is None else list(fit_rows)
    transform = fit_lt_transform(frame.iloc[list(rows)])
    ds = RHCFrameDataset(transform.apply(frame[FIT_COLUMNS]), device=device,
                         z_cols=["Z"], w_cols=["W"], x_cols=["X"])
    return ds, transform


def intervention_reference(ev: pd.DataFrame) -> Dict[str, float]:
    """Empirical intervention reference over all rows, with the standard error of the ATE reference."""
    d = ev["R1"].to_numpy(float) - ev["R0"].to_numpy(float)
    return {"mu0_ref": float(ev["R0"].mean()), "mu1_ref": float(ev["R1"].mean()),
            "ate_ref": float(d.mean()), "ate_ref_se": float(d.std(ddof=1) / np.sqrt(len(d)))}
