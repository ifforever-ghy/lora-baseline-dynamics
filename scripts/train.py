"""Run the exact experiment roster or a CPU-only pipeline check."""

import argparse
import os
import sys
from pathlib import Path

# Set cuBLAS reproducibility before importing torch.
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.training import conditions, config, run_seed  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("all", "exploratory", "replication"), default="all")
    parser.add_argument("--seed", type=int, help="Filter by paired initialization seed")
    parser.add_argument("--arm", choices=list("ABCDEFGH"), help="Run only one objective")
    parser.add_argument("--lr", type=float, help="Filter by LoRA learning rate")
    parser.add_argument("--device", choices=("cpu", "cuda"), default=None)
    parser.add_argument(
        "--out", type=Path, help="Parent directory for seed folders (default runs/)"
    )
    parser.add_argument(
        "--smoke", action="store_true", help="CPU pipeline check on validation data"
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="List all matching conditions and exit"
    )
    args = parser.parse_args()
    if args.smoke and (args.device == "cuda" or args.phase != "all"):
        parser.error("--smoke is a separate CPU preflight and cannot select a research phase")
    phases = ["exploratory", "replication"] if args.phase == "all" else [args.phase]
    if args.smoke:
        phases = ["smoke"]
    device = args.device or ("cpu" if args.smoke else "cuda")
    output = args.out or Path("runs/smoke" if args.smoke else "runs")
    jobs = []
    for phase in phases:
        cfg = config(phase)
        selected = [
            (a, r)
            for a, r in conditions(cfg)
            if (args.arm is None or args.arm == a) and (args.lr is None or args.lr == r)
        ]
        for seed in cfg["seeds"]:
            if selected and (args.seed is None or args.seed == seed):
                jobs.append((cfg, seed, selected))
    if not jobs:
        parser.error("No matching condition. Inspect the roster with --dry-run.")
    for cfg, seed, selected in jobs:
        print(cfg["phase"], seed, ", ".join(f"{a}_{lr:.0e}" for a, lr in selected))
    print(f"{len(jobs)} seeds, {sum(len(x) for _, _, x in jobs)} adapter runs", flush=True)
    if args.dry_run:
        return
    for cfg, seed, selected in jobs:
        rows = run_seed(output, cfg, device, seed, selected)
        print(
            f"Verified seed {seed}, {len(rows) - 1} adapters in {output / str(seed)}",
            flush=True,
        )


if __name__ == "__main__":
    main()
