"""Rebuild metrics and geometry from stored predictions and training logs, without PyTorch."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.evaluation import CHECKPOINTS, ROOT, evaluate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=CHECKPOINTS,
        help="Seed ZIPs or parent of completed 200-step seed directories",
    )
    parser.add_argument("--out", type=Path, default=ROOT / "build/replay")
    parser.add_argument(
        "--compare",
        action="store_true",
        help="Require a match with all 57 archived runs, even on custom input",
    )
    args = parser.parse_args()
    check = args.compare or args.input.resolve() == CHECKPOINTS.resolve()
    runs, trajectories = evaluate(args.input, check=check)
    args.out.mkdir(parents=True, exist_ok=True)
    runs.to_csv(args.out / "runs.csv", index=False)
    trajectories.to_csv(args.out / "trajectories.csv", index=False)
    print(f"Rebuilt {len(runs)} adapters and {len(trajectories)} trajectory rows.")
    if check:
        print("Stored reference tables match.")
    dgh = runs[runs.arm.isin(list("DGH")) & (runs.lr == 5e-4)]
    if not dgh.empty:
        print(
            dgh.groupby(["phase", "arm"])
            .agg(
                seeds=("seed", "nunique"),
                evaluations=("n", "sum"),
                errors=("errors", "sum"),
                prefix_errors=("err_pre2", "sum"),
                accuracy=("accuracy", "mean"),
                delta_erank=("delta_erank", "mean"),
                left=("left", "mean"),
            )
            .round(6)
            .to_string()
        )


if __name__ == "__main__":
    main()
