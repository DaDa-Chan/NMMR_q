import os.path as op
from typing import Optional, Dict, Any, Tuple
from pathlib import Path
import copy
import datetime
import math
import time

import torch
from torch.utils.tensorboard import SummaryWriter
from torch.utils.data import DataLoader, Subset
import torch.optim as optim
import torch.nn as nn
from tqdm import tqdm
from torch.cuda.amp import GradScaler, autocast


from src.models.NMMRq.nmmr_q_loss import NMMR_Q_Loss
from src.models.NMMRq.nmmr_q_model import NMMR_Q_common, NMMR_Q_DualModel
from src.models.kernel_utils import (
    fit_sigma, G_kernel, calculate_kernel_matrix_batched,
    resolve_kernel_form, fit_block_kernel, block_kernel_matrix, resolve_x_kernel_scale,
    gaussian_cross_kernel, block_cross_kernel, full_pairing_loss,
)

# Kernel blocks of q: (W), (X); no block is matched exactly.
_Q_EXACT_BLOCKS = (False, False)
from src.models.experiment_common import (
    to_bool, check_loss_name_matches_u_statistic, check_diag_weight_config, resolve_diag_tau,
    resolve_checkpoint_criterion, TrainResult, read_grad_clip_norm, resolve_output_clip_rule,
    check_full_pairing_config, check_full_batch_config, run_full_batch, l2_value, reshuffle_global_rng,
)
from src.utils import get_device


def _resolve_dataset(dataset):
    """
    DataLoader 在 K-Fold 下会传入 Subset，这里统一解包。
    返回底层数据集以及可选的索引列表。
    """
    if isinstance(dataset, Subset):
        return dataset.dataset, dataset.indices
    return dataset, None

def _select_rows(tensor, indices):
    """
    根据给定索引切片张量；如果 indices 为空则直接返回原张量。
    """
    if indices is None:
        return tensor
    return tensor[indices]

class EarlyStopping:
    """
    Tracks the best validation score seen so far (and the corresponding
    model checkpoints), and flags when `patience` epochs have passed
    without improvement. Callers decide whether to act on `early_stop`;
    the best checkpoint is tracked unconditionally whenever this is called
    on a finite score, independent of whether early stopping is enabled.
    """
    def __init__(self, patience=10, min_delta=0.0):
        """
        Args:
            patience (int): epochs to wait after the last improvement before flagging early_stop.
            min_delta (float): minimum change to count as an improvement.
        """
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = None
        self.early_stop = False
        self.best_model0_state = None
        self.best_model1_state = None
        self.best_epoch = None

    def __call__(self, val_loss, model0, model1, epoch):
        if self.best_loss is None or val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.best_epoch = epoch
            self.save_checkpoint(model0, model1)
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True

    def save_checkpoint(self, model0, model1):
        """Save the current best model parameters in memory."""
        self.best_model0_state = copy.deepcopy(model0.state_dict())
        self.best_model1_state = copy.deepcopy(model1.state_dict())

class NMMR_Q_Trainer:
    def __init__(self, data_configs: Dict[str, Any], train_params: Dict[str, Any], random_seed: int,
                 dump_folder: Optional[Path] = None):
        self.data_config = data_configs
        self.train_params = train_params
        self.random_seed = random_seed
        self.n_epochs = train_params['n_epochs']
        self.batch_size = train_params['batch_size']
        self.device = get_device()
        self.use_amp = self.device.type == 'cuda'
        self.l2_penalty = train_params['l2_penalty']
        self.learning_rate = train_params['learning_rate']
        self.loss_name = train_params['loss_name']
        # PyTorch 2.2 exposes GradScaler under torch.cuda.amp; the
        # torch.amp.GradScaler entry point was added in a later release.
        self.scaler = GradScaler() if self.use_amp else None
        # Multiplier applied to the fitted median-heuristic bandwidth; defaults to 1.0
        # (i.e. use the fitted bandwidth as-is) so existing configs are unaffected.
        self.kernel_bandwidth_multiplier = float(train_params.get('kernel_bandwidth_multiplier', 1.0))
        self._frozen_sigma: Optional[float] = None
        # Fixed scoring bandwidth: median heuristic x 1, independent of the candidate's
        # kernel_bandwidth_multiplier, so held-out scores are comparable across candidates.
        self._reference_sigma: Optional[float] = None
        # Kernel form (default "joint" = the original single Gaussian kernel on
        # (W, X)); other forms keep their own block bandwidths here.
        self.kernel_form = resolve_kernel_form(train_params)
        self._block_sigmas = None
        self._x_scale = resolve_x_kernel_scale(train_params, self.kernel_form, self.device)

        check_loss_name_matches_u_statistic(train_params)
        # Optional diagonal-weight rule; validated here,
        # resolved to a numeric tau in train() once the training-set size is known.
        check_diag_weight_config(train_params)
        # Validation score for early stopping / scheduler / best checkpoint.
        # diag_tau=0 is the U-statistic without mutating the kernel matrix.
        self.checkpoint_criterion = resolve_checkpoint_criterion(train_params)
        self.q_val_loss = NMMR_Q_Loss(diag_tau=0.0) if self.checkpoint_criterion == "u_statistic" else None
        # Absolute value of the batch U-statistic (the released DeepMMR code of
        # Zhang et al.). With checkpoint_criterion="training_loss" the validation
        # score is then |validation U| as well.
        self.abs_u = to_bool(train_params.get('abs_u', False))
        self.q_loss = NMMR_Q_Loss(
            use_u_statistic=to_bool(self.train_params.get('use_u_statistic', False)),
            abs_u=self.abs_u,
        )
        # Full-pairing V: each batch row is paired with all gradient-training rows
        # (expected batch gradient = gradient of the full-sample V-statistic).
        self.full_pairing = check_full_pairing_config(train_params)
        # Full-batch V (exact gradient of c * R_V; see check_full_batch_config); None: mini-batch loop.
        self.full_batch_rule = check_full_batch_config(train_params)
        # Record R_V, R_U and J of the returned networks on their gradient-training rows (evaluation only).
        self.record_train_objective = to_bool(train_params.get('record_train_objective', False))
        # Reseed the batch order only (same initialization and inner split); None keeps the default.
        self.reshuffle_offset = train_params.get('reshuffle_offset')
        # Signed validation U, recorded every epoch for an abs-U fit only.
        self._signed_val_loss = NMMR_Q_Loss(diag_tau=0.0) if self.abs_u else None

        # These four switches are independent: logging must never change what
        # training actually does. A caller with no val_loader (e.g. a final
        # refit with no held-out data) should set all three validation-driven
        # switches to False explicitly, rather than relying on log_metrics.
        self.use_validation = to_bool(train_params.get('use_validation', True))
        self.use_early_stopping = to_bool(train_params.get('use_early_stopping', True))
        self.use_scheduler = to_bool(train_params.get('use_scheduler', True))
        self.log_metrics = to_bool(train_params.get('log_metrics', False))
        # Optional gradient-norm clipping (None: off, training unchanged).
        self.grad_clip_norm = read_grad_clip_norm(train_params)
        # Whether to evaluate the loss on the whole gradient-training set every
        # epoch (for the non-finite check and logging). Its kernel matrix is
        # built as a [d, n, n] tensor (several GB at n = 3670 with 67 covariates).
        # When False, the non-finite check uses the mini-batch losses instead;
        # training and checkpoint selection are unchanged.
        self.full_train_loss = to_bool(train_params.get('full_train_loss', True)) or self.log_metrics

        if (self.use_early_stopping or self.use_scheduler) and not self.use_validation:
            raise ValueError(
                "use_early_stopping/use_scheduler require use_validation=True "
                "(both need a validation score to act on)."
            )

        self.writer = None
        if self.log_metrics and dump_folder is not None:
            self.writer = SummaryWriter(log_dir=op.join(dump_folder, f"tensorboard_log_{random_seed}"))
            self.causal_train_losses = []
            self.causal_val_losses = []

    def _scale_x(self, x):
        return x if self._x_scale is None else x * self._x_scale.to(x.device)

    def _compute_kernel_matrix(self, w, x):
        """
        Compute the full-batch kernel matrix.
        Inputs: w [N, w_dim], x [N, x_dim]. Output: K [N, N].
        Uses the bandwidth frozen once per fold by `_freeze_kernel_bandwidth`
        (set at the start of `train`) instead of refitting it on whatever
        batch or split happens to be passed in, which would let the
        validation/eval split leak into the kernel and make the effective
        kernel vary from batch to batch.
        """
        N = w.shape[0]
        wx_group = torch.cat([w, x], dim=1)  # [N, D]
        if self._frozen_sigma is None:
            raise RuntimeError(
                "Kernel bandwidth has not been frozen yet; call _freeze_kernel_bandwidth "
                "on the training subset before computing any kernel matrix."
            )
        if self.kernel_form != "joint":
            return block_kernel_matrix([w, self._scale_x(x)], self.kernel_form, self._block_sigmas,
                                       self.kernel_bandwidth_multiplier, _Q_EXACT_BLOCKS)
        k_matrix = calculate_kernel_matrix_batched(
            dataset=wx_group,
            batch_indices=(0, N),
            kernel=G_kernel,
            sigma=self._frozen_sigma,
            gamma=None,
        )
        return k_matrix

    def _compute_cross_kernel(self, w_rows, x_rows, w_cols, x_cols):
        """
        Training kernel [m, n] between two row sets on (W, X), with the frozen
        training bandwidth; the rectangular form of _compute_kernel_matrix.
        """
        if self._frozen_sigma is None:
            raise RuntimeError("Kernel bandwidth has not been frozen yet; call _freeze_kernel_bandwidth first.")
        if self.kernel_form != "joint":
            return block_cross_kernel([w_rows, self._scale_x(x_rows)], [w_cols, self._scale_x(x_cols)],
                                      self.kernel_form, self._block_sigmas, self.kernel_bandwidth_multiplier,
                                      _Q_EXACT_BLOCKS)
        return gaussian_cross_kernel(torch.cat([w_rows, x_rows], dim=1), torch.cat([w_cols, x_cols], dim=1),
                                     self._frozen_sigma)

    @staticmethod
    def _arm_residuals(model, mask, Z, X):
        """Residuals 1{A = a} q_a(Z, X) - 1 of one arm's bridge on all given rows ([N, 1])."""
        r = torch.full((Z.shape[0], 1), -1.0, device=Z.device, dtype=Z.dtype)
        if mask.sum() > 0:
            r[mask] = model(torch.cat((Z[mask], X[mask]), dim=1)).to(r.dtype) - 1.0
        return r

    def _full_pairing_arm_loss(self, model, mask_b, batch_Z, batch_X, k_cross, train_mask, train_Z, train_X):
        """Full-pairing V loss of one arm; returns (loss, batch predictions of that arm)."""
        r_b = self._arm_residuals(model, mask_b, batch_Z, batch_X)
        r_all = self._arm_residuals(model, train_mask, train_Z, train_X)
        return full_pairing_loss(r_b, k_cross, r_all).squeeze(), r_b[mask_b] + 1.0

    def _compute_reference_kernel_matrix(self, w, x):
        """
        Scoring kernel on the same (W, X) inputs, but with the fixed reference
        bandwidth (median heuristic x 1) instead of the candidate's training
        bandwidth. Used by every held-out moment-risk score.
        """
        if self._reference_sigma is None:
            raise RuntimeError(
                "Reference bandwidth has not been set yet; call _freeze_kernel_bandwidth "
                "on the training subset before computing any scoring kernel."
            )
        if self.kernel_form != "joint":
            return block_kernel_matrix([w, self._scale_x(x)], self.kernel_form, self._block_sigmas, 1.0, _Q_EXACT_BLOCKS)
        wx_group = torch.cat([w, x], dim=1)
        return calculate_kernel_matrix_batched(
            dataset=wx_group, batch_indices=(0, w.shape[0]), kernel=G_kernel,
            sigma=self._reference_sigma, gamma=None,
        )

    def _freeze_kernel_bandwidth(self, w, x) -> float:
        """
        Fit the median-heuristic bandwidth once from the given (training-only)
        subset. The training kernel (`_frozen_sigma` = median x the candidate's
        multiplier) is frozen for this fold's training and early-stopping
        validation; the scoring kernel (`_reference_sigma` = median x 1) is
        frozen for held-out scoring. Must be called with training data only.
        """
        wx_group = torch.cat([w, x], dim=1)
        base_sigma = fit_sigma(wx_group)
        if self.kernel_form != "joint":
            self._block_sigmas = fit_block_kernel([w, x], self.kernel_form, _Q_EXACT_BLOCKS)
        self._reference_sigma = base_sigma
        self._frozen_sigma = base_sigma * self.kernel_bandwidth_multiplier
        return self._frozen_sigma
    
    def _q_loss_on_split(self, model0, model1, A, W, Z, X, kernel_matrix, loss_fn=None):
        """Compute the combined q-loss for one split, given a pre-built kernel matrix.
        loss_fn defaults to the training loss (self.q_loss)."""
        loss_fn = self.q_loss if loss_fn is None else loss_fn
        mask0 = (A < 0.5).squeeze()
        if mask0.sum() > 0:
            input0 = torch.cat((Z[mask0], X[mask0]), dim=1)
            p0 = model0(input0)
            loss0 = loss_fn(p0, mask0, kernel_matrix)
        else:
            loss0 = torch.zeros((), device=self.device)

        mask1 = (A > 0.5).squeeze()
        if mask1.sum() > 0:
            input1 = torch.cat((Z[mask1], X[mask1]), dim=1)
            p1 = model1(input1)
            loss1 = loss_fn(p1, mask1, kernel_matrix)
        else:
            loss1 = torch.zeros((), device=self.device)

        return loss0 + loss1

    def train(self, train_loader: DataLoader, val_loader: Optional[DataLoader] = None,
              verbose: int = 0) -> Tuple[NMMR_Q_DualModel, TrainResult]:
        """
        Train the NMMR_Q model: q0(Z, X) & q1(Z, X).

        `use_validation`/`use_early_stopping`/`use_scheduler`/`log_metrics` are
        independent switches (see __init__): disabling logging never changes
        training behavior, and validation/early-stopping/scheduling run
        whenever their switch is on, regardless of whether a dump_folder was
        given for TensorBoard output.
        """
        start_time = time.monotonic()

        train_dataset, train_indices = _resolve_dataset(train_loader.dataset)
        if self.use_validation:
            if val_loader is None:
                raise ValueError("use_validation=True but no val_loader was provided.")
            val_dataset, val_indices = _resolve_dataset(val_loader.dataset)

        Z_dim = train_dataset.Z.shape[1]
        X_dim = train_dataset.X.shape[1]
        input_size = Z_dim + X_dim

        # An output_clip_rule (HPO of the clipped methods) is resolved against the
        # size of the dataset being cross-fitted; without the key this is a no-op.
        model_params = resolve_output_clip_rule(self.train_params, len(train_dataset))
        model0 = NMMR_Q_common(input_dim=input_size, train_params=model_params)
        model1 = NMMR_Q_common(input_dim=input_size, train_params=model_params)

        model0.to(self.device)
        model1.to(self.device)

        optimizer0 = optim.Adam(list(model0.parameters()), lr=self.learning_rate, weight_decay=self.l2_penalty)
        optimizer1 = optim.Adam(list(model1.parameters()), lr=self.learning_rate, weight_decay=self.l2_penalty)

        # Freeze the kernel bandwidth once, from the training subset only, so it
        # cannot drift batch-to-batch and cannot be fit on validation data.
        train_W_all = _select_rows(train_dataset.W, train_indices).to(self.device)
        train_X_all = _select_rows(train_dataset.X, train_indices).to(self.device)
        self._freeze_kernel_bandwidth(train_W_all, train_X_all)
        # Resolve the diagonal weight from the gradient-training size (None keeps legacy U/V).
        self.q_loss.diag_tau = resolve_diag_tau(self.train_params, len(train_indices) if train_indices is not None else len(train_dataset))
        if self.full_pairing:
            fp_A = _select_rows(train_dataset.A, train_indices).to(self.device)
            fp_Z = _select_rows(train_dataset.Z, train_indices).to(self.device)
            fp_mask0 = (fp_A < 0.5).reshape(-1)
            fp_mask1 = (fp_A > 0.5).reshape(-1)

        if self.full_batch_rule is not None or self.record_train_objective:
            tr_A = _select_rows(train_dataset.A, train_indices).to(self.device)
            tr_Z = _select_rows(train_dataset.Z, train_indices).to(self.device)
        if self.full_batch_rule is not None:
            if not self.use_validation:
                raise ValueError("full_batch_rule requires use_validation=True.")
            return self._train_full_batch(model0, model1, optimizer0, optimizer1,
                                          (tr_A, train_W_all, tr_Z, train_X_all), val_dataset, val_indices, start_time)
        reshuffle_global_rng(self.reshuffle_offset)

        scheduler0 = scheduler1 = None
        if self.use_scheduler:
            sched_patience = self.train_params.get('scheduler_patience', 5)
            sched_factor = self.train_params.get('scheduler_factor', 0.5)
            sched_min_lr = self.train_params.get('scheduler_min_lr', 1e-6)
            scheduler0 = optim.lr_scheduler.ReduceLROnPlateau(
                optimizer0, mode='min', factor=sched_factor, patience=sched_patience, min_lr=sched_min_lr
            )
            scheduler1 = optim.lr_scheduler.ReduceLROnPlateau(
                optimizer1, mode='min', factor=sched_factor, patience=sched_patience, min_lr=sched_min_lr
            )

        early_stopping = None
        if self.use_validation:
            patience = self.train_params.get('patience', 20)
            min_delta = self.train_params.get('early_stopping_min_delta', 5e-5)
            early_stopping = EarlyStopping(patience=patience, min_delta=min_delta)

        n_nonfinite_train = 0
        n_nonfinite_val = 0
        n_lr_reductions = 0
        n_steps0 = n_steps1 = 0
        val_curve = []
        stop_reason = "max_epochs"
        stopped_early = False
        last_epoch = -1
        # abs-U diagnostics: per-epoch counts of negative / all batch losses (both
        # arms), the largest q prediction seen in training, signed validation U.
        abs_neg_by_epoch: list = []
        abs_n_by_epoch: list = []
        abs_signed_val_curve: list = []
        abs_max_q_train = torch.zeros((), device=self.device)

        for epoch in tqdm(range(self.n_epochs), desc="Epochs", disable=not verbose):
            last_epoch = epoch
            model0.train()
            model1.train()
            batch_nonfinite = torch.zeros((), dtype=torch.bool, device=self.device)
            epoch_neg = torch.zeros((), dtype=torch.long, device=self.device)
            epoch_n = 0

            for batch_data in train_loader:
                batch_A = batch_data['A'].to(self.device)
                batch_W = batch_data['W'].to(self.device)
                batch_Z = batch_data['Z'].to(self.device)
                batch_X = batch_data['X'].to(self.device)

                with torch.no_grad():
                    if self.full_pairing:
                        kernel_matrix = self._compute_cross_kernel(batch_W, batch_X, train_W_all, train_X_all)
                    else:
                        kernel_matrix = self._compute_kernel_matrix(batch_W, batch_X)

                mask0 = (batch_A < 0.5).squeeze()
                if mask0.sum() > 1:
                    optimizer0.zero_grad()
                    inputs0 = torch.cat((batch_Z[mask0], batch_X[mask0]), dim=1)
                    with torch.amp.autocast(device_type='cuda', enabled=self.use_amp):
                        if self.full_pairing:
                            loss0, pred0 = self._full_pairing_arm_loss(
                                model0, mask0, batch_Z, batch_X, kernel_matrix, fp_mask0, fp_Z, train_X_all)
                        else:
                            pred0 = model0(inputs0)
                            loss0 = self.q_loss(
                                q_pred_sub=pred0,
                                mask_sub=mask0,
                                kernel_matrix=kernel_matrix
                            )
                    if self.scaler:
                        self.scaler.scale(loss0).backward()
                        if self.grad_clip_norm is not None:
                            self.scaler.unscale_(optimizer0)
                            nn.utils.clip_grad_norm_(model0.parameters(), self.grad_clip_norm)
                        self.scaler.step(optimizer0)
                        self.scaler.update()
                    else:
                        loss0.backward()
                        if self.grad_clip_norm is not None:
                            nn.utils.clip_grad_norm_(model0.parameters(), self.grad_clip_norm)
                        optimizer0.step()
                    n_steps0 += 1
                    if not self.full_train_loss:
                        batch_nonfinite |= ~torch.isfinite(loss0.detach()).all()
                    if self.abs_u:
                        epoch_neg += (self.q_loss.last_signed_value < 0).sum()
                        epoch_n += 1
                        abs_max_q_train = torch.maximum(abs_max_q_train, pred0.detach().max().float())

                mask1 = (batch_A > 0.5).squeeze()
                if mask1.sum() > 1:
                    optimizer1.zero_grad()
                    inputs1 = torch.cat((batch_Z[mask1], batch_X[mask1]), dim=1)
                    with torch.amp.autocast(device_type='cuda', enabled=self.use_amp):
                        if self.full_pairing:
                            loss1, pred1 = self._full_pairing_arm_loss(
                                model1, mask1, batch_Z, batch_X, kernel_matrix, fp_mask1, fp_Z, train_X_all)
                        else:
                            pred1 = model1(inputs1)
                            loss1 = self.q_loss(
                                q_pred_sub=pred1,
                                mask_sub=mask1,
                                kernel_matrix=kernel_matrix
                            )
                    if self.scaler:
                        self.scaler.scale(loss1).backward()
                        if self.grad_clip_norm is not None:
                            self.scaler.unscale_(optimizer1)
                            nn.utils.clip_grad_norm_(model1.parameters(), self.grad_clip_norm)
                        self.scaler.step(optimizer1)
                        self.scaler.update()
                    else:
                        loss1.backward()
                        if self.grad_clip_norm is not None:
                            nn.utils.clip_grad_norm_(model1.parameters(), self.grad_clip_norm)
                        optimizer1.step()
                    n_steps1 += 1
                    if not self.full_train_loss:
                        batch_nonfinite |= ~torch.isfinite(loss1.detach()).all()
                    if self.abs_u:
                        epoch_neg += (self.q_loss.last_signed_value < 0).sum()
                        epoch_n += 1
                        abs_max_q_train = torch.maximum(abs_max_q_train, pred1.detach().max().float())

            if self.abs_u:
                abs_neg_by_epoch.append(int(epoch_neg.item()))
                abs_n_by_epoch.append(epoch_n)

            if not self.use_validation:
                continue

            # --- Validation (independent of whether we log it) ---
            model0.eval()
            model1.eval()
            with torch.no_grad():
                train_A = _select_rows(train_dataset.A, train_indices).to(self.device)
                train_Z = _select_rows(train_dataset.Z, train_indices).to(self.device)
                if self.full_train_loss:
                    k_train = self._compute_kernel_matrix(train_W_all, train_X_all)
                    total_train_loss = self._q_loss_on_split(
                        model0, model1, train_A, train_W_all, train_Z, train_X_all, k_train
                    )
                    if not math.isfinite(total_train_loss.item()):
                        n_nonfinite_train += 1
                elif bool(batch_nonfinite.item()):
                    n_nonfinite_train += 1

                val_A = _select_rows(val_dataset.A, val_indices).to(self.device)
                val_W = _select_rows(val_dataset.W, val_indices).to(self.device)
                val_Z = _select_rows(val_dataset.Z, val_indices).to(self.device)
                val_X = _select_rows(val_dataset.X, val_indices).to(self.device)
                k_val = self._compute_kernel_matrix(val_W, val_X)
                if self.abs_u:
                    # Before the training loss below, which zeroes k_val's diagonal in place.
                    abs_signed_val_curve.append(self._q_loss_on_split(
                        model0, model1, val_A, val_W, val_Z, val_X, k_val, loss_fn=self._signed_val_loss
                    ).item())
                causal_loss_val_full = self._q_loss_on_split(
                    model0, model1, val_A, val_W, val_Z, val_X, k_val, loss_fn=self.q_val_loss
                )

            val_score = causal_loss_val_full.item()
            val_curve.append(val_score)
            val_is_finite = math.isfinite(val_score)
            if not val_is_finite:
                n_nonfinite_val += 1

            if self.log_metrics and self.writer is not None:
                self.writer.add_scalar(f'{self.loss_name}/train', total_train_loss, epoch)
                self.writer.add_scalar(f'val/{self.checkpoint_criterion}', causal_loss_val_full, epoch)
                self.causal_train_losses.append(total_train_loss.item())
                self.causal_val_losses.append(val_score)

            if val_is_finite and self.use_scheduler:
                lr_before = optimizer0.param_groups[0]['lr']
                scheduler0.step(val_score)
                scheduler1.step(val_score)
                if optimizer0.param_groups[0]['lr'] < lr_before:
                    n_lr_reductions += 1

            if val_is_finite:
                # Best-checkpoint tracking always runs on a finite score, whether
                # or not we act on `early_stop` below.
                early_stopping(val_score, model0, model1, epoch)

            if self.use_early_stopping and early_stopping.early_stop:
                stop_reason = "early_stopping"
                stopped_early = True
                if verbose:
                    print(f"\n[Early Stopping] stopped at epoch {epoch}.")
                    print(f"Best validation loss: {early_stopping.best_loss:.6f}")
                break

        train_seconds = time.monotonic() - start_time
        best_state_restored = False
        best_epoch = 0
        best_val_score = None

        if self.use_validation:
            if early_stopping.best_loss is not None:
                # Unconditionally restore the best checkpoint, whether we exited via
                # early stopping or simply ran out of epochs.
                model0.load_state_dict(early_stopping.best_model0_state)
                model1.load_state_dict(early_stopping.best_model1_state)
                best_state_restored = True
                best_epoch = early_stopping.best_epoch
                best_val_score = early_stopping.best_loss
            else:
                stop_reason = "no_valid_checkpoint"
                print("[Warning] validation never produced a finite score for this fold; "
                      "returning last-epoch weights instead of a selected-best checkpoint.")

        abs_u_diagnostics = None
        if self.abs_u:
            n_batches = sum(abs_n_by_epoch)
            first_neg = next((e for e, k in enumerate(abs_neg_by_epoch) if k > 0), None)
            best_known = best_state_restored and best_epoch < len(abs_neg_by_epoch)
            abs_u_diagnostics = {
                "abs_u_neg_batch_share": (sum(abs_neg_by_epoch) / n_batches) if n_batches else None,
                "abs_u_neg_batch_share_best_epoch": (
                    abs_neg_by_epoch[best_epoch] / abs_n_by_epoch[best_epoch]
                    if best_known and abs_n_by_epoch[best_epoch] else None),
                "abs_u_first_neg_epoch": first_neg,
                "abs_u_best_val_signed_u": (
                    abs_signed_val_curve[best_epoch]
                    if best_state_restored and best_epoch < len(abs_signed_val_curve) else None),
                "abs_u_max_q_train": float(abs_max_q_train.item()),
            }

        result = TrainResult(
            abs_u_diagnostics=abs_u_diagnostics,
            best_epoch=best_epoch,
            best_val_score=best_val_score,
            last_epoch=last_epoch,
            stopped_early=stopped_early,
            stop_reason=stop_reason,
            n_lr_reductions=n_lr_reductions,
            final_learning_rate=optimizer0.param_groups[0]['lr'],
            train_seconds=train_seconds,
            best_state_restored=best_state_restored,
            n_nonfinite_train=n_nonfinite_train,
            n_nonfinite_val=n_nonfinite_val,
            kernel_bandwidth=self._frozen_sigma,
            n_steps=n_steps0 + n_steps1,
            n_steps_arm0=n_steps0,
            n_steps_arm1=n_steps1,
            val_curve=val_curve,
            seed=self.random_seed,
        )
        if self.record_train_objective:
            result.extra_diagnostics = self._train_objective(model0, model1, tr_A, train_W_all, tr_Z, train_X_all)
        return NMMR_Q_DualModel(model0, model1), result

    def _train_objective(self, model0, model1, A, W, Z, X) -> Dict[str, float]:
        """
        R_V, R_U (summed over the two arms) and J = c * R_V + (lambda / 2) * ||theta||^2
        (c = n / (n - 1)) of the two arm networks on the given gradient-training rows,
        in float32 with the training kernel.
        """
        n = A.shape[0]
        with torch.no_grad():
            k = self._compute_cross_kernel(W, X, W, X).float()
            kd = torch.diagonal(k)
            rv = ru = 0.0
            for net, mask in ((model0, (A < 0.5).reshape(-1)), (model1, (A > 0.5).reshape(-1))):
                r = self._arm_residuals(net, mask, Z, X).float()
                quad = float((r.T @ k @ r).item())
                rv += quad / n ** 2
                ru += (quad - float((r.squeeze(-1) ** 2 * kd).sum().item())) / (n * (n - 1))
            j = n / (n - 1) * rv + self.l2_penalty * float(l2_value([model0, model1]).item())
        return {"train_rv": rv, "train_ru": ru, "train_j": j}

    def _train_full_batch(self, model0, model1, optimizer0, optimizer1, train_rows, val_dataset, val_indices,
                          start_time):
        """Full-batch V training (run_full_batch) of both arms on precomputed training and validation kernels."""
        A, W, Z, X = train_rows
        n = A.shape[0]
        if n < 2:
            raise ValueError("full_batch_rule needs at least 2 gradient-training rows.")
        c = n / (n - 1)
        mask0 = (A < 0.5).reshape(-1)
        mask1 = (A > 0.5).reshape(-1)
        v_A = _select_rows(val_dataset.A, val_indices).to(self.device)
        v_W = _select_rows(val_dataset.W, val_indices).to(self.device)
        v_Z = _select_rows(val_dataset.Z, val_indices).to(self.device)
        v_X = _select_rows(val_dataset.X, val_indices).to(self.device)
        with torch.no_grad():
            k_train = self._compute_cross_kernel(W, X, W, X)
            k_val = self._compute_kernel_matrix(v_W, v_X)

        def objective():
            r0 = self._arm_residuals(model0, mask0, Z, X)
            r1 = self._arm_residuals(model1, mask1, Z, X)
            return c * (full_pairing_loss(r0, k_train, r0) + full_pairing_loss(r1, k_train, r1)).squeeze()

        def val_score():
            return self._q_loss_on_split(model0, model1, v_A, v_W, v_Z, v_X, k_val, loss_fn=self.q_val_loss).item()

        rule = self.full_batch_rule
        use_amp = self.use_amp and rule == "rw_aligned"
        info = run_full_batch(
            [model0, model1], [optimizer0, optimizer1], objective, val_score, rule=rule,
            steps_per_epoch=math.ceil(n / self.batch_size), train_params=self.train_params,
            l2=self.l2_penalty, use_amp=use_amp, scaler=self.scaler if use_amp else None,
            grad_clip_norm=self.grad_clip_norm,
            min_delta=self.train_params.get('early_stopping_min_delta', 5e-5),
        )
        extra = {"fb_steps": info["n_steps"], "fb_rel_decrease": info["fb_rel_decrease"],
                 "fb_grad_ratio": info["fb_grad_ratio"], "fb_final_lr": info["final_lr"],
                 "fb_lr_multiplier": float(self.train_params.get('fb_lr_multiplier', 1.0)) if rule == "converge" else 1.0,
                 **self._train_objective(model0, model1, A, W, Z, X)}
        result = TrainResult(
            best_epoch=info["best_index"], best_val_score=info["best_val_score"], last_epoch=info["last_index"],
            stopped_early=info["stopped_early"], stop_reason=info["stop_reason"],
            n_lr_reductions=info["n_lr_reductions"], final_learning_rate=info["final_lr"],
            train_seconds=time.monotonic() - start_time, best_state_restored=info["best_state_restored"],
            n_nonfinite_train=info["n_nonfinite_train"], n_nonfinite_val=info["n_nonfinite_val"],
            kernel_bandwidth=self._frozen_sigma, seed=self.random_seed, n_steps=info["n_steps"],
            n_steps_arm0=info["n_steps"], n_steps_arm1=info["n_steps"],
            val_curve=info["val_curve"], extra_diagnostics=extra,
        )
        return NMMR_Q_DualModel(model0, model1), result

    @staticmethod
    def predict(model: NMMR_Q_DualModel, dataset_view):
        """
        按照 φ̂_U(V) = (1/n) ∑ (-1)^{1-a_i} q̂_U(V)(a_i, x_i, z_i) y_i 的形式
        对给定数据集计算估计值。
        """
        model.eval()

        model_device = next(model.parameters()).device
        A_samples = dataset_view.A.to(model_device)
        Z_samples = dataset_view.Z.to(model_device)
        X_samples = dataset_view.X.to(model_device)
        Y_samples = dataset_view.Y.to(model_device)

        
        with torch.no_grad():

            q_hat = model(Z_samples, X_samples, A_samples)

        signs = torch.where(A_samples > 0.5, torch.ones_like(A_samples), -torch.ones_like(A_samples))
        
        # --- DEBUG: 检查 q 值和 Y 值分布（取消注释以启用）---
        mask1 = (A_samples > 0.5).squeeze()
        mask0 = ~mask1
        # print(f"  [Predict] n={A_samples.shape[0]}, n1={mask1.sum().item()}, n0={mask0.sum().item()}")
        # print(f"  [Predict] Y: mean={Y_samples.mean():.4f}, min={Y_samples.min():.4f}, max={Y_samples.max():.4f}")
        # print(f"  [Predict] q(A=1): mean={q_hat[mask1].mean():.4f}, std={q_hat[mask1].std():.4f}, min={q_hat[mask1].min():.4f}, max={q_hat[mask1].max():.4f}")
        # print(f"  [Predict] q(A=0): mean={q_hat[mask0].mean():.4f}, std={q_hat[mask0].std():.4f}, min={q_hat[mask0].min():.4f}, max={q_hat[mask0].max():.4f}")
        # print(f"  [Predict] sign*q*Y: pos_sum={( signs * q_hat * Y_samples)[mask1].sum():.4f}, neg_sum={(signs * q_hat * Y_samples)[mask0].sum():.4f}")
        
        phi_hat = (signs * q_hat * Y_samples).mean()

        return phi_hat.cpu()
    
    
    
class NMMR_Q_Trainer_SGD(NMMR_Q_Trainer):
    pass
        
