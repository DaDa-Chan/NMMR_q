"""
Light Tunnel analysis (src/experiments/lt_protocol.py): NMMR-V, NMMR-V+clip and
NMMR-RW with S1's frozen V configurations, plus Naive, OLS-X and Backdoor-U,
evaluated against the paired intervention measurements.

  # training-length pilot (LT3, LT4; two seeds; patience 30 vs 120)
  python scripts/run_lt_protocol.py --scenarios LT3,LT4 --repetitions 0-1 \
      --methods nmmr_v_clip,nmmr_c --record_trace --out_dir results/lt_pilot_pat30
  python scripts/run_lt_protocol.py --scenarios LT3,LT4 --repetitions 0-1 \
      --methods nmmr_v_clip,nmmr_c --record_trace --patience 120 --scheduler_patience 40 \
      --out_dir results/lt_pilot_pat120

  # main run
  python scripts/run_lt_protocol.py --scenarios LT1,LT2,LT3,LT4 --repetitions 0-9 \
      --out_dir results/lt_main

Writes results.csv (one row per scenario, repetition, method), summary.csv and
paired_rw_vclip.csv; out-of-fold predictions under predictions/.
"""
import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.experiments.lt_protocol import (  # noqa: E402
    ALL_METHODS, DEFAULT_BASE_SEED, NMMR_METHODS, paired_comparison, run_lt_protocol, summarize, training_override,
)


def parse_range(text: str):
    out = []
    for part in text.split(","):
        if "-" in part:
            a, b = part.split("-")
            out += list(range(int(a), int(b) + 1))
        elif part.strip():
            out.append(int(part))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scenarios", default="LT1,LT2,LT3,LT4")
    parser.add_argument("--repetitions", default="0-9")
    parser.add_argument("--methods", default=",".join(ALL_METHODS))
    parser.add_argument("--base_seed", type=int, default=DEFAULT_BASE_SEED)
    parser.add_argument("--patience", type=int, default=None)
    parser.add_argument("--scheduler_patience", type=int, default=None)
    parser.add_argument("--n_epochs", type=int, default=None)
    parser.add_argument("--record_trace", action="store_true", help="store validation curves and step counts")
    parser.add_argument("--device", default=None, help="cpu, cuda or mps (default: auto)")
    parser.add_argument("--out_dir", required=True)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    results = run_lt_protocol(
        scenarios=[s.strip() for s in args.scenarios.split(",") if s.strip()], out_dir=out_dir,
        repetitions=parse_range(args.repetitions), methods=methods, base_seed=args.base_seed,
        train_override=training_override(args.patience, args.scheduler_patience, args.n_epochs, args.record_trace),
        device=args.device)
    summarize(results).to_csv(out_dir / "summary.csv", index=False)
    if {"nmmr_c", "nmmr_v_clip"} <= set(methods):
        paired_comparison(results, out_dir).to_csv(out_dir / "paired_rw_vclip.csv", index=False)
    print(f"written to {out_dir}")


if __name__ == "__main__":
    main()
