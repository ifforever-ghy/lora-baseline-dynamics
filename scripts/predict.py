"""Decode one prompt with a saved base or adapted model."""

import argparse
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.model import load_model, predict  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=ROOT / "checkpoints",
        help="Seed ZIP, directory of ZIPs or training output root",
    )
    parser.add_argument("--seed", type=int, default=109)
    parser.add_argument("--arm", choices=["SFT", *"ABCDEFGH"], default="G")
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--prompt", default="904841=")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    torch.set_num_threads(1)
    try:
        model = load_model(args.input, args.seed, args.arm, args.lr, args.device)
        print(predict(model, args.prompt))
    except (ValueError, OSError, KeyError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
