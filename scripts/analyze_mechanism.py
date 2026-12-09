"""
Mechanism metrics of the fitted bridges (direction lambda along m* - h0, true-bridge
error, treatment-bridge quantiles) from saved predictions; see
src/experiments/mechanism_analysis.py.

  python scripts/analyze_mechanism.py --scenario NL1 \
      --dirs results/sim_nonlinear/NL1_E2_* --out_dir results/sim_nonlinear/NL1_mechanism --max_rep 200
"""
import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.experiments.mechanism_analysis import MECHANISM_METHODS, run_mechanism_analysis  # noqa: E402
from src.experiments.scenarios import get_scenario  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scenario", required=True)
    parser.add_argument("--dirs", nargs="+", required=True, help="result directories of this scenario (merged)")
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--methods", default=",".join(MECHANISM_METHODS))
    parser.add_argument("--max_rep", type=int, default=None, help="use only repetitions 1..max_rep")
    args = parser.parse_args()
    paths = run_mechanism_analysis([Path(d) for d in args.dirs], get_scenario(args.scenario), Path(args.out_dir),
                                   methods=[m.strip() for m in args.methods.split(",") if m.strip()],
                                   max_rep=args.max_rep)
    for name, path in paths.items():
        print(f"{name}: {path}")


if __name__ == "__main__":
    main()
