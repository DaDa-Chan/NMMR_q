"""
Copy stage-0 selected configurations with a new batch size, scaling the epoch
budget and both patience counters by new_batch / old_batch so that the number
of gradient updates (and the patience measured in updates) stays as in the
original configuration.

Example:
    python scripts/rhc_scale_batch_configs.py --src results/rhc_tuning_v2 \
        --dst results/rhc_pilot_batch/b1024_long/selected --batch 1024
"""
import argparse
import json
from pathlib import Path

SCALED = ("n_epochs", "patience", "scheduler_patience")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--src", type=Path, required=True, help="stage-0 directory with <task>/selected.json")
    p.add_argument("--dst", type=Path, required=True)
    p.add_argument("--batch", type=int, required=True)
    p.add_argument("--no_scale", action="store_true", help="change the batch size only")
    args = p.parse_args()
    for task_dir in sorted(d for d in args.src.iterdir() if (d / "selected.json").exists()):
        sel = json.loads((task_dir / "selected.json").read_text())
        tp = sel["train_params"]
        factor = 1 if args.no_scale else args.batch / tp["batch_size"]
        for key in SCALED:
            tp[key] = int(round(tp[key] * factor))
        tp["batch_size"] = args.batch
        out = args.dst / task_dir.name
        out.mkdir(parents=True, exist_ok=True)
        (out / "selected.json").write_text(json.dumps(sel, indent=2))
        print(task_dir.name, {k: tp[k] for k in ("batch_size",) + SCALED})


if __name__ == "__main__":
    main()
