"""
Run the external Kompa et al. (2022) NMMR baseline, one (arm, n, seed) per process.

Spec: plan/计划与流程/外部基线_Kompa复现.md (local), external/kompa_nmmr/README.md.

This script imports the *upstream* package `src` from external/kompa_nmmr/upstream. Both
repositories call their top-level package `src`, so it must never import this repository's `src`.

    # list the jobs (one command per line) for xargs
    python scripts/run_kompa_external.py jobs --arms demand_v demand_vc --python "$CONDA_PREFIX/bin/python"

    # on the server (GNU xargs), one GPU per xargs group
    CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=2 xargs -P 6 -I{} bash -c '{}' < demand_jobs.txt

    # run one job
    python scripts/run_kompa_external.py run --arm demand_vc --n 5000 --seed 3

Each job writes results/kompa_external/<arm>/n<n>/seed<k>/ with the upstream outputs
(<k>.pred.txt, <k>.diagnostics.npz) and result.json. A job whose result.json exists is skipped.
"""
import argparse
import hashlib
import json
import os
import platform
import shlex
import socket
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXTERNAL = PROJECT_ROOT / "external" / "kompa_nmmr"
DEFAULT_UPSTREAM = EXTERNAL / "upstream"
DEFAULT_OUT = PROJECT_ROOT / "results" / "kompa_external"

SEEDS_MAIN = list(range(20))
SEEDS_RERUN = list(range(5))

# arm -> (config file in external/kompa_nmmr/configs, seeds)
ARMS = {
    "demand_v": ("demand_v", SEEDS_MAIN),
    "demand_vc": ("demand_vc", SEEDS_MAIN),
    "demand_u": ("demand_u", SEEDS_MAIN),
    "demand_u_d3": ("demand_u_d3", SEEDS_MAIN),
    "demand_naive_awy": ("demand_naive_awy", SEEDS_MAIN),
    "demand_v_rerun": ("demand_v", SEEDS_RERUN),
    # convergence sub-experiment (plan section 14.3): n=5000, 12000 epochs; *_long8 = 24000 epochs
    "demand_v_long": ("demand_v_long", SEEDS_MAIN),
    "demand_vc_long": ("demand_vc_long", SEEDS_MAIN),
    "demand_u_d3_long": ("demand_u_d3_long", SEEDS_MAIN),
    "demand_v_long8": ("demand_v_long8", SEEDS_MAIN),
    "demand_vc_long8": ("demand_vc_long8", SEEDS_MAIN),
    "demand_u_d3_long8": ("demand_u_d3_long8", SEEDS_MAIN),
    "dsprite_v": ("dsprite_v", SEEDS_MAIN),
    "dsprite_vc": ("dsprite_vc", SEEDS_MAIN),
    "dsprite_u": ("dsprite_u", SEEDS_MAIN),
    "dsprite_v_rerun": ("dsprite_v", SEEDS_RERUN),
}


def load_config(arm):
    cfg_name, _ = ARMS[arm]
    with open(EXTERNAL / "configs" / f"{cfg_name}.json") as f:
        return cfg_name, json.load(f)


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def job_dir(out_root: Path, arm: str, n: int, seed: int) -> Path:
    return out_root / arm / f"n{n}" / f"seed{seed}"


def cmd_jobs(args):
    out_root = Path(args.out)
    lines = []
    for arm in args.arms:
        if arm not in ARMS:
            raise SystemExit(f"unknown arm {arm!r}; choose from {sorted(ARMS)}")
        _, cfg = load_config(arm)
        n_list = args.n or cfg["data"]["n_sample"]
        seeds = args.seeds if args.seeds is not None else ARMS[arm][1]
        for n in n_list:
            if n not in cfg["data"]["n_sample"]:
                raise SystemExit(f"n={n} is not one of the upstream sample sizes {cfg['data']['n_sample']} for {arm}")
            for seed in seeds:
                if (job_dir(out_root, arm, n, seed) / "result.json").exists() and not args.include_done:
                    continue
                cmd = [args.python, str(Path(__file__).resolve()), "run", "--arm", arm, "--n", str(n),
                       "--seed", str(seed), "--out", str(out_root), "--upstream", args.upstream]
                lines.append(" ".join(shlex.quote(c) for c in cmd))
    # largest n first, so the long jobs do not end up alone at the tail
    lines.sort(key=lambda s: -int(s.split("--n ")[1].split()[0]))
    print("\n".join(lines))
    print(f"# {len(lines)} jobs", file=sys.stderr)


def cmd_run(args):
    upstream = Path(args.upstream).resolve()
    loss_file = upstream / "src" / "models" / "NMMR" / "NMMR_loss.py"
    if "diag_corrected" not in loss_file.read_text():
        raise SystemExit(f"{upstream} is not patched; see external/kompa_nmmr/README.md")

    cfg_name, cfg = load_config(args.arm)
    if args.n not in cfg["data"]["n_sample"]:
        raise SystemExit(f"n={args.n} is not one of {cfg['data']['n_sample']}")
    out = job_dir(Path(args.out), args.arm, args.n, args.seed)
    if (out / "result.json").exists() and not args.force:
        print(f"skip: {out}/result.json exists")
        return
    out.mkdir(parents=True, exist_ok=True)

    data_config = dict(cfg["data"], n_sample=args.n)
    model_config = dict(cfg["model"])
    if args.n_epochs is not None:  # smoke tests only; never set for the reported runs
        model_config["n_epochs"] = args.n_epochs

    sys.path.insert(0, str(upstream))
    import torch  # noqa: E402
    import numpy as np  # noqa: E402
    if model_config["name"] == "nmmr":
        from src.models.NMMR.NMMR_experiments import NMMR_experiment as run_func
    elif model_config["name"] in ("naive_neural_net_AWY", "naive_neural_net_AY", "naive_neural_net_AWZY"):
        from src.models.naive_neural_net.naive_nn_experiments import naive_nn_experiment as run_func
    else:
        raise SystemExit(f"model {model_config['name']} is not used in this experiment")
    loaded_from = Path(sys.modules[run_func.__module__].__file__).resolve()
    assert upstream in loaded_from.parents, f"imported {loaded_from}, expected a module under {upstream}"

    t0 = time.time()
    ret = run_func(data_config, model_config, out, random_seed=args.seed)
    elapsed = time.time() - t0
    upstream_oos = ret[0] if isinstance(ret, tuple) else ret

    result = {
        "arm": args.arm, "config": cfg_name, "dataset": data_config["name"], "n": args.n, "seed": args.seed,
        "loss_name": model_config.get("loss_name"), "n_epochs": model_config["n_epochs"],
        "smoke_n_epochs_override": args.n_epochs,
        "upstream_oos_loss": None if upstream_oos is None else float(np.asarray(upstream_oos)),
        "pred_file": f"{args.seed}.pred.txt",
        "diagnostics_file": f"{args.seed}.diagnostics.npz" if (out / f"{args.seed}.diagnostics.npz").exists() else None,
        "seconds": elapsed,
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "torch": torch.__version__, "python": platform.python_version(), "host": socket.gethostname(),
        "patch_sha256": file_sha256(EXTERNAL / "diag_corrected.patch"),
        "config_sha256": file_sha256(EXTERNAL / "configs" / f"{cfg_name}.json"),
        "model_config": model_config, "data_config": data_config,
    }
    tmp = out / "result.json.tmp"
    tmp.write_text(json.dumps(result, indent=2))
    tmp.replace(out / "result.json")
    print(f"done: {args.arm} n={args.n} seed={args.seed} oos={result['upstream_oos_loss']} {elapsed:.1f}s")


def parse_seeds(text):
    seeds = []
    for part in text.split(","):
        if "-" in part:
            a, b = part.split("-")
            seeds.extend(range(int(a), int(b) + 1))
        else:
            seeds.append(int(part))
    return seeds


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    pj = sub.add_parser("jobs", help="print one command per pending job")
    pj.add_argument("--arms", nargs="+", required=True)
    pj.add_argument("--n", type=int, nargs="+", help="subset of the upstream sample sizes")
    pj.add_argument("--seeds", type=parse_seeds, help="e.g. 0-4 or 0,3,7 (default: the arm's seeds)")
    pj.add_argument("--python", default=sys.executable)
    pj.add_argument("--out", default=str(DEFAULT_OUT))
    pj.add_argument("--upstream", default=str(DEFAULT_UPSTREAM))
    pj.add_argument("--include-done", action="store_true")
    pj.set_defaults(func=cmd_jobs)

    pr = sub.add_parser("run", help="run one job")
    pr.add_argument("--arm", required=True, choices=sorted(ARMS))
    pr.add_argument("--n", type=int, required=True)
    pr.add_argument("--seed", type=int, required=True)
    pr.add_argument("--out", default=str(DEFAULT_OUT))
    pr.add_argument("--upstream", default=str(DEFAULT_UPSTREAM))
    pr.add_argument("--force", action="store_true")
    pr.add_argument("--n-epochs", type=int, help="smoke tests only: override n_epochs")
    pr.set_defaults(func=cmd_run)

    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
