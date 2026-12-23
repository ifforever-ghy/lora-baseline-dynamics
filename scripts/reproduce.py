"""Build the five figures and both tables from logged predictions and model weights."""

import argparse
import subprocess
import sys
from pathlib import Path

import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.dataset import VOCAB, make_data
from src.evaluation import CHECKPOINTS, KEY, ROOT, evaluate, open_seed, scoring, sources
from src.verification import replay


def example():
    seq, rewards = make_data()[0]["adapt"]
    rows = []
    for entry, reward in zip(seq[0], rewards[0]):
        text = "".join(VOCAB[i] for i in entry.tolist())
        rows.append({"prompt": text[:7], "candidate": text[7:], "reward": int(reward)})
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=CHECKPOINTS)
    parser.add_argument("--out", type=Path, default=ROOT / "build" / "reproduction")
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    if args.out.resolve() == ROOT.resolve():
        parser.error("Use a separate output directory to preserve the archived results.")
    bundled = args.input.resolve() == CHECKPOINTS.resolve()
    runs, curves = evaluate(args.input, check=bundled)
    if len(runs) != 57:
        parser.error("Expected the full 57-run study. Use evaluate.py for subsets.")
    probability = replay(args.input, check=bundled)
    bases = []
    for number, path in sources(args.input).items():
        with open_seed(number, path) as seed:
            base = seed.table("base_predictions.csv")
            bases.append(
                dict(
                    seed=number,
                    arm="SFT",
                    lr=5e-4,
                    phase=seed.phase,
                    **scoring(base, base.prompt),
                )
            )
    # Match every model to its independently computed probability distribution.
    keys = KEY + ["accuracy"]
    joined = pd.concat([runs, pd.DataFrame(bases)], ignore_index=True).merge(
        probability, on=keys, how="inner", validate="one_to_one"
    )
    if len(joined) != 65:
        raise ValueError("Expected one performance and mass row for each model")
    data = args.out / "results"
    data.mkdir(parents=True, exist_ok=True)
    adapters = joined[joined.arm != "SFT"]
    adapters.to_csv(data / "runs57.csv", index=False)
    joined[joined.phase == "replication"].to_csv(data / "probability20.csv", index=False)
    curves[curves.seed.isin([11, 23, 47])].to_csv(data / "trajectories42.csv", index=False)
    example().to_csv(data / "example_group.csv", index=False)
    for kind in ["tables", "figures"]:
        subprocess.run(
            [
                sys.executable,
                ROOT / "scripts" / f"make_{kind}.py",
                "--results",
                data,
                "--out",
                args.out / kind,
            ],
            check=True,
        )
    if bundled:
        for name in ["table1.tex", "table2.tex"]:
            if (args.out / "tables" / name).read_bytes() != (
                ROOT / "tables" / name
            ).read_bytes():
                raise ValueError(f"Recomputed {name} differs from published version")
        print("Both published tables reproduced at printed precision.")
    print(f"Five figures and two tables saved in {args.out}")


if __name__ == "__main__":
    main()
