"""
Runs of the systematic RHC design (plan/计划与流程/RHC系统实验设计.md).

Step 0, learning rates (seed 20261126, repetition 0, c = 1):
    python scripts/rhc_design.py lr-jobs --root results/rhc_design > lr_jobs.txt
    python scripts/rhc_design.py run-lr --root results/rhc_design --batch 64 --method nmmr_v --lr 1e-4
    python scripts/rhc_design.py select-lr --root results/rhc_design

Stage A1 / A2 (seed 20261127), with the selected learning rates:
    python scripts/rhc_design.py cell-jobs --root results/rhc_design --stage A1 --batch 64,256,1024 --c 1 --reps 0-4 > a1_jobs.txt
    python scripts/rhc_design.py run-cell --root results/rhc_design --stage A1 --batch 64 --c 1 --method nmmr_v --reps 0-4

Each *-jobs command prints one shell line per run (the run-* command, logging to
run.log in the run's directory), to be run in parallel, e.g.
    xargs -P 12 -I{} bash -c '{}' < lr_jobs.txt Every run writes to its own directory, so runs can resume and
can be distributed over machines.
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.ate.rhc_protocol_data import build_rhc_frame  # noqa: E402
from src.experiments import rhc_design as Dz  # noqa: E402
from src.experiments import rhc_protocol as P  # noqa: E402

SCRIPT = "scripts/rhc_design.py"


def _list(text, cast):
    return [cast(s) for s in str(text).split(",") if s.strip()]


def _reps(text):
    out = []
    for part in str(text).split(","):
        if "-" in part:
            lo, hi = part.split("-")
            out.extend(range(int(lo), int(hi) + 1))
        elif part.strip():
            out.append(int(part))
    return out


def _run(out_dir: Path, selected: Path, method: str, seed: int, reps):
    P.run_rhc_protocol(build_rhc_frame(), out_dir, seed, reps, [method], selected_dir=selected)
    P.combine_results(pd.read_csv(out_dir / "results.csv")).to_csv(out_dir / "combined.csv", index=False)


def cmd_run_lr(a):
    out = Dz.lr_run_dir(a.root, a.batch, a.method, a.lr, a.c)
    sel = Dz.write_configs(out / "selected", a.batch, a.c, a.lr, a.lr, a.grad_clip)
    _run(out, sel, a.method, Dz.TUNING_SEED, [0])
    for r in Dz.check_run(out, a.method, a.batch):
        print(r)


def cmd_lr_jobs(a):
    py = a.python
    for b in _list(a.batch, int):
        for m in _list(a.methods, str):
            for lr in _list(a.grid, float):
                d = Dz.lr_run_dir(a.root, b, m, lr, a.c)
                cmd = (f"{py} -u {SCRIPT} run-lr --root {a.root} --batch {b} --method {m} --lr {lr:g} --c {a.c:g}"
                       + (f" --grad_clip {a.grad_clip:g}" if a.grad_clip else ""))
                print(f"mkdir -p {d} && {cmd} >> {d}/run.log 2>&1")


def cmd_select_lr(a):
    t = Dz.select_learning_rates(a.root, _list(a.batch, int), _list(a.methods, str), _list(a.grid, float), a.c)
    if t.empty:
        print("no finished learning-rate runs under", a.root)
        return
    pd.set_option("display.width", 200)
    print(t.to_string(index=False))
    rerun = t[t.needs_rerun & ~t.passes]
    if len(rerun):
        print("\nruns with a fold at the cap, to rerun with the doubled budget if needed:")
        print(rerun[["batch_size", "method", "lr", "bridge"]].to_string(index=False))
    # check of the jitter threshold (plan, section 4): should fall as the learning rate falls
    print(f"\nlargest jitter ratio over folds (threshold {Dz.JITTER_RATIO}, reference after {Dz.REF_UPDATES} updates):")
    print(t[t.budget == Dz.UPDATE_BUDGET].pivot_table(index=["bridge", "batch_size", "method"], columns="lr", values="max_jitter").round(3).to_string())
    s = Dz.selected_lr_table(t)
    print("\nselected:\n" + s.to_string(index=False))
    t.to_csv(Path(a.root) / "lr_checks.csv", index=False)
    s.to_csv(Path(a.root) / "lr_selected.csv", index=False)
    missing = {(b, m) for b in _list(a.batch, int) for m in _list(a.methods, str)} - \
              {(r.batch_size, r.method) for r in s.dropna().itertuples()}
    if missing:
        print("\nno learning rate passed for:", sorted(missing))


def _selected_lr(root: Path, batch: int, method: str):
    """(lr_h, lr_q, budget_h, budget_q) chosen by select-lr."""
    s = pd.read_csv(Path(root) / "lr_selected.csv")
    row = s[(s.batch_size == batch) & (s.method == method)]
    cols = ["lr_h", "lr_q", "budget_h", "budget_q"]
    if row.empty or row[cols].isna().any(axis=None):
        raise SystemExit(f"no selected learning rate for b={batch}, {method}; run select-lr first")
    r = row.iloc[0]
    return float(r.lr_h), float(r.lr_q), int(r.budget_h), int(r.budget_q)


def cmd_run_cell(a):
    if a.lr_h is not None and a.lr_q is not None:
        lr_h, lr_q, budget_h, budget_q = a.lr_h, a.lr_q, a.budget_h, a.budget_q
    else:
        lr_h, lr_q, budget_h, budget_q = _selected_lr(a.root, a.batch, a.method)
    base = Dz.cell_run_dir(a.root, a.stage, a.batch, a.c, a.method, a.tag)
    for r in _reps(a.reps):  # one directory per repetition, so parallel jobs never share files
        out = base / f"rep{r:03d}"
        sel = Dz.write_configs(out / "selected", a.batch, a.c, lr_h, lr_q, a.grad_clip, budget_h, budget_q)
        _run(out, sel, a.method, Dz.ESTIMATION_SEED, [r])


def cmd_cell_jobs(a):
    py = a.python
    for b in _list(a.batch, int):
        for c in _list(a.c, float):
            for m in _list(a.methods, str):
                for r in _reps(a.reps):  # one job per repetition: parallel and resumable
                    d = Dz.cell_run_dir(a.root, a.stage, b, c, m, a.tag) / f"rep{r:03d}"
                    cmd = (f"{py} -u {SCRIPT} run-cell --root {a.root} --stage {a.stage} --batch {b} --c {c:g} "
                           f"--method {m} --reps {r}" + (f" --tag {a.tag}" if a.tag else ""))
                    print(f"mkdir -p {d} && {cmd} >> {d}/run.log 2>&1")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    common = dict(root=dict(type=Path, default=Path("results/rhc_design")))

    s = sub.add_parser("run-lr", help="one learning-rate run (repetition 0, tuning seed)")
    s.add_argument("--root", **common["root"]); s.add_argument("--batch", type=int, required=True)
    s.add_argument("--method", choices=Dz.METHODS, required=True); s.add_argument("--lr", type=float, required=True)
    s.add_argument("--c", type=float, default=1.0); s.add_argument("--grad_clip", type=float, default=None)
    s.set_defaults(fn=cmd_run_lr)

    s = sub.add_parser("lr-jobs", help="print the run-lr commands of the learning-rate grid")
    s.add_argument("--root", **common["root"]); s.add_argument("--batch", default="64,256,1024")
    s.add_argument("--methods", default=",".join(Dz.METHODS)); s.add_argument("--grid", default=",".join(f"{x:g}" for x in Dz.LR_GRID))
    s.add_argument("--c", type=float, default=1.0); s.add_argument("--grad_clip", type=float, default=None)
    s.add_argument("--python", default="python")
    s.set_defaults(fn=cmd_lr_jobs)

    s = sub.add_parser("select-lr", help="apply the learning-rate rule; writes lr_checks.csv and lr_selected.csv")
    s.add_argument("--root", **common["root"]); s.add_argument("--batch", default="64,256,1024")
    s.add_argument("--methods", default=",".join(Dz.METHODS)); s.add_argument("--grid", default=",".join(f"{x:g}" for x in Dz.LR_GRID))
    s.add_argument("--c", type=float, default=1.0)
    s.set_defaults(fn=cmd_select_lr)

    s = sub.add_parser("run-cell", help="estimation run of one cell and method")
    s.add_argument("--root", **common["root"]); s.add_argument("--stage", required=True)
    s.add_argument("--batch", type=int, required=True); s.add_argument("--c", type=float, default=1.0)
    s.add_argument("--method", choices=Dz.METHODS, required=True); s.add_argument("--reps", default="0-4")
    s.add_argument("--lr_h", type=float); s.add_argument("--lr_q", type=float)
    s.add_argument("--budget_h", type=int, default=Dz.UPDATE_BUDGET); s.add_argument("--budget_q", type=int, default=Dz.UPDATE_BUDGET)
    s.add_argument("--tag", default=""); s.add_argument("--grad_clip", type=float, default=None)
    s.set_defaults(fn=cmd_run_cell)

    s = sub.add_parser("cell-jobs", help="print the run-cell commands of a stage, one per repetition")
    s.add_argument("--root", **common["root"]); s.add_argument("--stage", required=True)
    s.add_argument("--batch", default="64,256,1024"); s.add_argument("--c", default="1")
    s.add_argument("--methods", default=",".join(Dz.METHODS)); s.add_argument("--reps", default="0-4")
    s.add_argument("--tag", default=""); s.add_argument("--python", default="python")
    s.set_defaults(fn=cmd_cell_jobs)

    a = p.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
