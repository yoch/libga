"""Fixed evaluation comparison on the eight low-budget problems of the realistic suite."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "realistic"))
import run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--baseline", action="store_true", help="run only the two unmodified engines")
    args = parser.parse_args()
    sink = run.Sink(args.output)
    sink.write(run.provenance())
    run.MO_BUDGETS = {"low": 200}
    if args.baseline:
        run.MO_SOLVERS["low"] = ("libga_sa_moead", "libga_moead")
    else:
        run.MO_SOLVERS["low"] += ("libga_sa_sbx",)
    for holdout in (False, True):
        run.run_mo(sink, range(11, 31), holdout)


if __name__ == "__main__":
    main()
