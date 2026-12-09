"""
Cost of one training step of the outcome bridge under four batch losses:

  inbatch   : in-batch loss L_alpha with alpha = (b-1)/(n-1) (NMMR-RW); the kernel
              is formed among the b batch points only.
  full_grad : every batch row paired with all n training points; the network is
              evaluated on all n points with gradients (expected gradient = grad R_V).
  stop_grad : as full_grad, but the residuals of the n paired points are computed
              under no_grad with the current parameters; only the b batch rows are
              differentiated (expected gradient = grad R_V / 2).
  cached    : as stop_grad, but the n residuals are refreshed once per epoch, so
              they are stale within an epoch (biased gradient).

The inputs are synthetic with the dimensions of the RHC outcome bridge: network
input (A, W, X) of size 1 + 2 + 67, kernel blocks A (exact), Z (2) and X (67),
the H-V architecture (depth 2, width 128) and Adam. Every variant uses the same
cdist-based product kernel, so the comparison does not depend on how the
production code builds its kernel matrix.

For each n the script reports the median time of one step (forward, loss,
backward, optimizer step), the time of one epoch (ceil(n/b) steps, plus the
per-epoch refresh for `cached`) and, on CUDA, the peak memory during the timed
steps (`peak_mib`), the resident memory before them (`base_mib`: data, model,
optimizer state) and their difference (`step_extra_mib`). Each row also records
the torch version, the GPU name and the GPU utilization at the start of the cell
(`torch.cuda.utilization`, NaN without pynvml); a high value means another
process shared the GPU and the timing of that cell is not reliable.

  CUDA_VISIBLE_DEVICES=1 python scripts/bench_full_pairing.py --device cuda \
      --n 2000 5000 10000 50000 100000 --b 64 256 --out results/bench_full_pairing/cuda.csv
  python scripts/bench_full_pairing.py --check_grad      # exact gradient identities
"""
import argparse
import math
import statistics
import time
from pathlib import Path

import pandas as pd
import torch
import torch.nn as nn

D_A, D_Z, D_W, D_X = 1, 2, 2, 67


def make_net(width=128, depth=2):
    layers, d = [], D_A + D_W + D_X
    for _ in range(depth):
        layers += [nn.Linear(d, width), nn.ReLU()]
        d = width
    layers.append(nn.Linear(d, 1))
    return nn.Sequential(*layers)


def make_data(n, device, seed=0):
    g = torch.Generator().manual_seed(seed)
    a = torch.randint(0, 2, (n, 1), generator=g).float()
    z = torch.randn(n, D_Z, generator=g)
    w = torch.randn(n, D_W, generator=g)
    x = torch.randn(n, D_X, generator=g)
    y = torch.randn(n, 1, generator=g)
    return {k: v.to(device) for k, v in dict(a=a, z=z, w=w, x=x, y=y).items()}


def median_sigma(t, m=2000):
    s = t[:m]
    d2 = torch.cdist(s, s).pow(2)
    return 2.0 * d2[d2 > 0].median().item()


def kernel(rows, cols, sig):
    """Product kernel 1{a=a'} k_Z k_X between two index sets."""
    k = (rows["a"] == cols["a"].T).float()
    for key in ("z", "x"):
        k = k * torch.exp(-torch.cdist(rows[key], cols[key]).pow(2) / sig[key])
    return k


def take(data, idx):
    return {k: v[idx] for k, v in data.items()}


def residual(net, d):
    return d["y"] - net(torch.cat([d["a"], d["w"], d["x"]], dim=1))


def loss_inbatch(net, data, idx, sig, n, cache=None):
    d = take(data, idx)
    r = residual(net, d)
    b = r.shape[0]
    k = kernel(d, d, sig)
    alpha = (b - 1) / (n - 1)
    off = r.T @ (k - torch.diag(torch.diagonal(k))) @ r
    return ((off + alpha * (r.pow(2).squeeze(1) * torch.diagonal(k)).sum()) / (b * (b - 1))).squeeze()


def loss_full_grad(net, data, idx, sig, n, cache=None):
    d = take(data, idx)
    r_all = residual(net, data)
    k = kernel(d, data, sig)
    return (r_all[idx].T @ k @ r_all / (idx.numel() * n)).squeeze()


def loss_stop_grad(net, data, idx, sig, n, cache=None):
    d = take(data, idx)
    with torch.no_grad():
        r_all = residual(net, data)
    r_b = residual(net, d)
    k = kernel(d, data, sig)
    return (r_b.T @ k @ r_all / (idx.numel() * n)).squeeze()


def loss_cached(net, data, idx, sig, n, cache=None):
    d = take(data, idx)
    r_b = residual(net, d)
    k = kernel(d, data, sig)
    return (r_b.T @ k @ cache / (idx.numel() * n)).squeeze()


LOSSES = dict(inbatch=loss_inbatch, full_grad=loss_full_grad, stop_grad=loss_stop_grad, cached=loss_cached)


def sync(device):
    if device == "cuda":
        torch.cuda.synchronize()
    elif device == "mps":
        torch.mps.synchronize()


def time_variant(name, n, b, device, reps, warmup):
    torch.manual_seed(0)
    data = make_data(n, device)
    sig = {k: median_sigma(data[k]) for k in ("z", "x")}
    net = make_net().to(device)
    opt = torch.optim.Adam(net.parameters(), lr=1e-4)
    with torch.no_grad():
        cache = residual(net, data)

    def step():
        idx = torch.randint(0, n, (b,), device=device)
        opt.zero_grad(set_to_none=True)
        LOSSES[name](net, data, idx, sig, n, cache).backward()
        opt.step()

    for _ in range(warmup):
        step()
    sync(device)
    base = float("nan")
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated() / 2**20  # resident data, model, optimizer state
    times = []
    for _ in range(reps):
        sync(device)
        t0 = time.perf_counter()
        step()
        sync(device)
        times.append(time.perf_counter() - t0)
    peak = torch.cuda.max_memory_allocated() / 2**20 if device == "cuda" else float("nan")
    refresh = 0.0
    if name == "cached":
        rt = []
        for _ in range(max(3, reps // 5)):
            sync(device)
            t0 = time.perf_counter()
            with torch.no_grad():
                cache = residual(net, data)
            sync(device)
            rt.append(time.perf_counter() - t0)
        refresh = statistics.median(rt)
    step_s = statistics.median(times)
    steps = math.ceil(n / b)
    return dict(variant=name, n=n, b=b, device=device, step_ms=1e3 * step_s,
                steps_per_epoch=steps, epoch_s=steps * step_s + refresh, peak_mib=peak,
                base_mib=base, step_extra_mib=peak - base)


def environment(device):
    """Hardware and software of the run; utilization is a snapshot at the start of each cell."""
    env = dict(torch_version=torch.__version__, gpu_name="", gpu_util_start=float("nan"))
    if device == "cuda":
        env["gpu_name"] = torch.cuda.get_device_name()
        torch.cuda.synchronize()
        time.sleep(1.0)  # NVML averages over a short past window; let the previous cell's own work drop out
        try:
            env["gpu_util_start"] = torch.cuda.utilization()  # percent, needs pynvml
        except Exception:  # pynvml missing or NVML unavailable
            pass
    elif device == "mps":
        env["gpu_name"] = "Apple MPS"
    return env


def check_grad(device="cpu", n=240, b=24, seed=1):
    """Average each variant's gradient over one partition of the n points into batches.

    Every point is a batch row exactly once, so the average over the partition equals
    the expectation over a uniformly drawn batch for the full-pairing losses.
    """
    torch.manual_seed(seed)
    data = make_data(n, device, seed)
    sig = {k: median_sigma(data[k]) for k in ("z", "x")}
    net = make_net(width=16).to(device).double()
    data = {k: v.double() for k, v in data.items()}

    def flat_grad(loss):
        net.zero_grad()
        loss.backward()
        return torch.cat([p.grad.flatten() for p in net.parameters()]).clone()

    r = residual(net, data)
    g_full = flat_grad((r.T @ kernel(data, data, sig) @ r).squeeze() / n**2)  # grad of R_V
    perm = torch.randperm(n)
    out = {}
    for name in ("full_grad", "stop_grad"):
        acc = torch.zeros_like(g_full)
        for s in range(0, n, b):
            idx = perm[s:s + b]
            acc += flat_grad(LOSSES[name](net, data, idx, sig, n)) * idx.numel() / n
        ratio = (acc @ g_full) / (g_full @ g_full)
        cos = (acc @ g_full) / (acc.norm() * g_full.norm())
        out[name] = (ratio.item(), cos.item())
        print(f"{name}: <E grad, grad R_V>/|grad R_V|^2 = {ratio.item():.6f}, cosine = {cos.item():.9f}")
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    p.add_argument("--n", type=int, nargs="+", default=[2000, 5000, 10000, 50000, 100000])
    p.add_argument("--b", type=int, nargs="+", default=[64])
    p.add_argument("--variants", nargs="+", default=list(LOSSES))
    p.add_argument("--reps", type=int, default=50)
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--out", type=Path)
    p.add_argument("--check_grad", action="store_true")
    args = p.parse_args()
    if args.check_grad:
        check_grad()
        return
    rows = []
    for n in args.n:
        for b in args.b:
            for v in args.variants:
                env = environment(args.device)
                try:
                    r = time_variant(v, n, b, args.device, args.reps, args.warmup)
                except RuntimeError as exc:  # e.g. out of memory at large n
                    r = dict(variant=v, n=n, b=b, device=args.device, error=str(exc).splitlines()[0])
                    if args.device == "cuda":
                        torch.cuda.empty_cache()
                rows.append({**r, **env})
                print(r, flush=True)
    df = pd.DataFrame(rows)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(args.out, index=False)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
