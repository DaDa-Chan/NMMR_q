# External baseline: Kompa et al. (2022) NMMR with a corrected diagonal weight

This folder runs the NMMR code of Kompa, Bellamy, Kolokotrones, Robins & Beam (2022), *Deep Learning Methods for
Proximal Inference via Maximum Moment Restriction* (NeurIPS), on their Demand and dSprites
benchmarks, with one change: an extra loss, `diag_corrected`, that sets the weight of the
diagonal kernel term to `1/(n_train - 1)` instead of the in-batch V statistic's `1/(b - 1)`.
Everything else (data generation, seeds, networks, epochs, learning rates, batch sizes) is the
upstream code and configuration.

## Contents

| Path | What it is |
|---|---|
| `diag_corrected.patch` | The only change to the upstream code (`git diff` against commit `f5ecac7`) |
| `configs/*.json` | One config per arm, copied from the upstream figure 2 / figure 3 configs; each file's `_note` says what differs |
| `upstream/` | Local clone of the upstream repository with the patch applied (gitignored) |

## Setup

```bash
git clone https://github.com/beamlab-hsph/Neural-Moment-Matching-Regression external/kompa_nmmr/upstream
```

```bash
git -C external/kompa_nmmr/upstream checkout f5ecac7
```

```bash
git -C external/kompa_nmmr/upstream apply ../diag_corrected.patch
```

The upstream data files (Demand is simulated; dSprites reads `data/*.npz` and `data/dsprite_mat.npy`)
are tracked in the upstream repository, so the clone needs no extra download.

Both repositories have a top-level package called `src`. Code that imports the upstream modules
must run in its own process with `external/kompa_nmmr/upstream` first on `sys.path`, and must not
import this repository's `src`.

## What the patch changes

1. `NMMR_loss.py`: a `diag_corrected` branch,
   `r^T K_off r / (b(b-1)) + tau * sum_i r_i^2 K_ii / b` with `tau = 1/(n_train - 1)` and `b` the
   rows in the batch. It is the same formula as this repository's
   `src/models/kernel_utils.py::diag_weighted_loss`. The U and V branches are unchanged.
   `NMMR_loss_batched` (used only by dSprites `log_metrics`) now raises on any other loss name
   instead of failing with a `NameError`.
2. `NMMR_trainers.py` (Demand and dSprites trainers; the RHC trainer is untouched):
   - pass `n_train = n_sample` to the loss (ignored by U and V);
   - record the per-epoch mean of the batch losses already computed for the update;
   - if the config sets `snapshot_fracs`, keep CPU copies of the weights at those fractions of
     `n_epochs`.
   None of these touches a random number generator or the update itself.
3. `NMMR_experiments.py`: after the reported prediction, write `<seed>.diagnostics.npz` with the
   epoch losses, the test-grid prediction at each snapshot, the final prediction and the true curve.

## Deviations from the upstream runs

- dSprites `log_metrics` is `False` (upstream: `True`). It only computes full-data losses for
  TensorBoard under `no_grad`, does not use any random number generator, and would cost more than
  the training itself.
- Snapshots: every 10% of epochs on Demand, at 50/75/90/100% on dSprites (each dSprites snapshot
  needs a 588 x 1000 image-pair prediction).
- Each job runs one (arm, n, seed) instead of upstream `main.py`'s sequential loop over seeds; the
  seed argument is still the repeat index 0-19, so the data and initialisation match upstream.
- The PyTorch version is whatever the `nmmr_q` environment provides, not upstream's 2.4.1+cu118, so
  individual numbers will not match the paper's exactly; only the distributions are compared.
- The upstream naive-network baselines report `mean((pred - truth)^2)` with `pred` of shape [10, 1] and
  `truth` of shape [10], which broadcasts to the mean over all 10 x 10 pairs. This affects only the naive
  networks, not NMMR. `scripts/summarize_kompa_external.py` recomputes the c-MSE of every run from
  `<seed>.pred.txt` and never uses the upstream value.

## Arms

| Config | Change from the upstream config |
|---|---|
| `demand_v`, `dsprite_v` | none (upstream NMMR-V) |
| `demand_vc`, `dsprite_vc` | `loss_name = diag_corrected` |
| `demand_u`, `dsprite_u` | none (upstream NMMR-U; Demand uses depth 4) |
| `demand_u_d3` | NMMR-U with depth 3, the NMMR-V architecture |
| `demand_naive_awy` | none (upstream naive network A, W -> Y), used as the reference curve |

The `v_rerun` arm reuses the `v` configs on seeds 0-4 to measure run-to-run GPU noise.
