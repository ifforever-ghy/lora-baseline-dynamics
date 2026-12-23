"""Recompute probability masses and check CPU greedy decoding for saved models."""

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.evaluation import CHECKPOINTS, ROOT
from src.verification import replay


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=CHECKPOINTS)
    parser.add_argument("--out", type=Path, default=ROOT / "build/replay")
    parser.add_argument("--seed", type=int, help="Only replay this seed")
    parser.add_argument("--threads", type=int, default=2, help="Intra-op CPU threads")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    check = args.input.resolve() == CHECKPOINTS.resolve()
    probabilities = replay(args.input, args.seed, check=check)
    args.out.mkdir(parents=True, exist_ok=True)
    probabilities.to_csv(args.out / "probabilities.csv", index=False)
    print(
        f"Verified {len(probabilities):,} models and {len(probabilities) * 1024:,} generations."
    )


if __name__ == "__main__":
    main()
