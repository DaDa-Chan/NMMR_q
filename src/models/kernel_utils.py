import math

import numpy as np
import torch

def fit_sigma(data: torch.Tensor, scale: float = 1.0) -> float:
    """
    Args:
        data: 用于拟合的数据集 (e.g., 训练数据)
              (形状: [n_samples, n_features])
        scale: 缩放因子

    Returns:
        计算得到的 sigma。
    """
    # 计算所有样本间的两两欧几里得距离
    #    使用 torch.pdist 获取一个包含 N*(N-1)/2 个距离的向量，
    #    MPS 后端不支持 pdist(aten::_pdist_forward 未实现)，固定放 CPU 算：
    #    数据量只有 batch 大小，不是性能瓶颈，不影响主训练循环留在 MPS 上跑。
    dists = torch.pdist(data.detach().cpu(), p=2.0)

    # 找到距离的中位数
    #    + 1e-5 防止中位数为0导致除零错误
    median_dist = torch.median(dists) + 1e-5

    # 计算 sigma
    sigma = 2.0 * (median_dist ** 2) * scale

    return sigma.item()

def G_kernel(
    x: torch.Tensor,
    y: torch.Tensor,
    sigma: float,
    gamma: float | None = None,
):
    """
    Gaussian(RBF) kernel. 提供 length_scale 或 gamma(=1/(2l^2)) 以复用同一实现。
    """
    squared_distance = torch.sum((x - y) ** 2, dim=0)
    if gamma is not None:
        return torch.exp(-gamma * squared_distance)
    denom = sigma
    return torch.exp(-squared_distance / denom)

def calculate_kernel_matrix(dataset, kernel=G_kernel, **kargs):
    tensor = dataset.permute(1, 0)
    tensor1 = tensor.unsqueeze(dim=2)
    tensor2 = tensor.unsqueeze(dim=1)

    return kernel(tensor1, tensor2, **kargs)

def calculate_kernel_matrix_batched(dataset, batch_indices:tuple, kernel=G_kernel, **kwargs):
    tensor = dataset.permute(1,0)
    tensor1 = tensor.unsqueeze(dim=2)
    tensor1 = tensor1[:, batch_indices[0]:batch_indices[1], :]
    tensor2 = tensor.unsqueeze(dim=1)

    return kernel(tensor1, tensor2, **kwargs)


def diag_weighted_loss(residuals, kernel_matrix, diag_tau):
    """
    Diagonal-weighted NMMR loss for a residual column vector r (shape [N, 1]):
        r^T K_off r / (N (N-1)) + tau * sum_i r_i^2 K_ii / N.
    tau = 0 reproduces the U-statistic. The input kernel matrix is not modified.
    Returns a [1, 1] tensor, matching the legacy U/V branches.
    """
    N = kernel_matrix.shape[0]
    k_diag = torch.diagonal(kernel_matrix)
    k_off = kernel_matrix.clone()
    k_off.fill_diagonal_(0)
    if N > 1:
        off_term = (residuals.T @ k_off @ residuals) / (N * (N - 1))
    else:
        off_term = torch.zeros((1, 1), device=kernel_matrix.device, dtype=kernel_matrix.dtype)
    diag_term = (residuals.squeeze(-1) ** 2 * k_diag).sum() / N
    return off_term + diag_tau * diag_term


# ---------------------------------------------------------------------------
# Kernel forms over blocks of kernel inputs (e.g. (A), (Z), (X) for h; (W), (X) for q)
# ---------------------------------------------------------------------------
#
#   "joint"        : one Gaussian kernel on the concatenated inputs with one
#                    median bandwidth. The trainers keep their original code
#                    path for this form, so existing results are unchanged.
#   "block_scaled" : each block is divided by sqrt(its dimension) before the
#                    concatenation, then one Gaussian kernel with one median
#                    bandwidth. The rescaling is fixed (it depends only on the
#                    block dimensions), so this is still a single-bandwidth
#                    Gaussian kernel on a fixed linear transform of the inputs.
#                    It keeps a high-dimensional block (many covariates) from
#                    swamping low-dimensional blocks (treatment, proxies).
#   "product"      : product over blocks: exact matching 1{a = a'} on blocks
#                    flagged exact (the binary treatment), and a Gaussian kernel
#                    with its own median bandwidth on every other block.

KERNEL_FORMS = ("joint", "block_scaled", "product")


def resolve_kernel_form(train_params) -> str:
    form = train_params.get("kernel_form", "joint")
    if form not in KERNEL_FORMS:
        raise ValueError(f"Unknown kernel_form {form!r}; expected one of {KERNEL_FORMS}.")
    return form


def resolve_x_kernel_scale(train_params, form: str, device):
    """
    Optional per-covariate scale of the X block, train_params["x_kernel_scale"]
    (one non-negative value per column of X, at least one positive; 0 drops a
    column). The kernel then uses X * scale while the block bandwidth is still
    fitted on the unscaled X. Only for the "product" form. None (the default)
    leaves the kernel unchanged.
    """
    scale = train_params.get("x_kernel_scale")
    if scale is None:
        return None
    if form != "product":
        raise ValueError("x_kernel_scale requires kernel_form='product'.")
    t = torch.as_tensor(scale, dtype=torch.float32, device=device).reshape(1, -1)
    if not bool(torch.all(torch.isfinite(t))) or bool(torch.any(t < 0)) or not bool(torch.any(t > 0)):
        raise ValueError("x_kernel_scale must be finite, non-negative and not all zero.")
    return t


def _scaled_concat(blocks):
    return torch.cat([b / math.sqrt(b.shape[1]) for b in blocks], dim=1)


def fit_block_kernel(blocks, form: str, exact):
    """
    Bandwidths for a non-joint form, fitted once on training rows: one value
    for "block_scaled", one per non-exact block (None for exact blocks) for
    "product". Each is on the same scale as `fit_sigma` (the Gaussian
    denominator 2 * median^2).
    """
    if form == "block_scaled":
        return [fit_sigma(_scaled_concat(blocks))]
    if form == "product":
        return [None if ex else fit_sigma(b) for b, ex in zip(blocks, exact)]
    raise ValueError(f"fit_block_kernel does not handle kernel_form={form!r}.")


def block_kernel_matrix(blocks, form: str, sigmas, multiplier: float, exact):
    """Kernel matrix [N, N] of a non-joint form; `multiplier` scales every bandwidth."""
    n = blocks[0].shape[0]
    if form == "block_scaled":
        x = _scaled_concat(blocks)
        return calculate_kernel_matrix_batched(dataset=x, batch_indices=(0, n), kernel=G_kernel,
                                               sigma=sigmas[0] * multiplier, gamma=None)
    if form == "product":
        k = None
        for b, s, ex in zip(blocks, sigmas, exact):
            if ex:
                part = (b.reshape(-1, 1) == b.reshape(1, -1)).to(b.dtype)
            else:
                part = calculate_kernel_matrix_batched(dataset=b, batch_indices=(0, n), kernel=G_kernel,
                                                       sigma=s * multiplier, gamma=None)
            k = part if k is None else k * part
        return k
    raise ValueError(f"block_kernel_matrix does not handle kernel_form={form!r}.")


# ---------------------------------------------------------------------------
# Rectangular kernels and the full-pairing V loss
# ---------------------------------------------------------------------------

def gaussian_cross_kernel(rows: torch.Tensor, cols: torch.Tensor, sigma: float, col_chunk: int = 2048) -> torch.Tensor:
    """
    Gaussian kernel matrix [m, n] between rows [m, d] and cols [n, d], with the
    same formula as G_kernel (exp(-sum_d (x_d - y_d)^2 / sigma)), so that
    gaussian_cross_kernel(x, x, s) equals the square matrix the trainers build.
    The [d, m, n] broadcast is formed over column chunks to bound memory.
    """
    t1 = rows.T.unsqueeze(2)
    # Keep the [d, m, chunk] broadcast below about 4e7 elements (whole-training-set kernels).
    col_chunk = max(1, min(col_chunk, int(4e7 // max(1, rows.shape[0] * rows.shape[1]))))
    parts = []
    for s in range(0, cols.shape[0], col_chunk):
        t2 = cols[s:s + col_chunk].T.unsqueeze(1)
        parts.append(G_kernel(t1, t2, sigma=sigma, gamma=None))
    return torch.cat(parts, dim=1)


def block_cross_kernel(row_blocks, col_blocks, form: str, sigmas, multiplier: float, exact) -> torch.Tensor:
    """Rectangular counterpart of block_kernel_matrix: kernel [m, n] between two row sets."""
    if form == "block_scaled":
        return gaussian_cross_kernel(_scaled_concat(row_blocks), _scaled_concat(col_blocks), sigmas[0] * multiplier)
    if form == "product":
        k = None
        for br, bc, s, ex in zip(row_blocks, col_blocks, sigmas, exact):
            if ex:
                part = (br.reshape(-1, 1) == bc.reshape(1, -1)).to(br.dtype)
            else:
                part = gaussian_cross_kernel(br, bc, s * multiplier)
            k = part if k is None else k * part
        return k
    raise ValueError(f"block_cross_kernel does not handle kernel_form={form!r}.")


def full_pairing_loss(r_batch: torch.Tensor, cross_kernel: torch.Tensor, r_all: torch.Tensor) -> torch.Tensor:
    """
    Full-pairing V loss r_B^T K[B, :] r / (b n) for a batch B of b training rows
    paired with all n training rows (r_batch [b, 1], cross_kernel [b, n], r_all [n, 1]).
    When r_batch and r_all both carry gradients, its value and its gradient have
    expectation R_V = r^T K r / n^2 and grad R_V over a uniformly drawn batch:
    the gradient of the full-sample V-statistic, without the in-batch diagonal term.
    Returns a [1, 1] tensor.
    """
    return (r_batch.T @ cross_kernel @ r_all) / (r_batch.shape[0] * r_all.shape[0])
