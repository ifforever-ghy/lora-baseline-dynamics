"""Rebuild the two paper tables. Requires only pandas and NumPy."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
IDS = ["seed", "arm", "lr"]
SCORES = [
    "n",
    "accuracy",
    "errors",
    "err_pre2",
    "valid",
    "loss_1",
    "loss_2",
    "loss_5",
    "loss_6",
]
GEOMETRY = ["erank", "delta_erank", "left"]
ARMS = {5e-4: "ABCDEFGH", 5e-5: "ABCD", 5e-6: "AD"}


def load(results):
    runs = pd.read_csv(results / "runs57.csv")
    replay = pd.read_csv(results / "probability20.csv")
    old = runs[runs.phase == "exploratory"]
    new = runs[runs.phase == "replication"]
    if (len(old), len(new), len(replay)) != (42, 15, 20):
        raise ValueError("Check the two phase rosters and the five SFT controls")
    for frame in [runs, replay]:
        if frame.duplicated(IDS).any() or not frame.n.eq(1024).all():
            raise ValueError("Expected one run per seed and condition, each with 1,024 prompts")
        np.testing.assert_allclose(
            frame.accuracy, 1 - frame.errors / frame.n, atol=1e-12, rtol=0
        )
    # Verify the replay and use the same evaluator for all rows of table 2.
    reproduced = replay[replay.arm != "SFT"].set_index(IDS).sort_index()
    expected = new.set_index(IDS).sort_index()
    pd.testing.assert_frame_equal(
        reproduced[SCORES], expected[SCORES], atol=1e-10, rtol=0, check_dtype=False
    )
    joined = replay[IDS + SCORES].merge(
        new[IDS + GEOMETRY], on=IDS, how="left", validate="one_to_one"
    )
    return old, joined


def summarize(frame, arm, lr, seeds):
    rows = frame[(frame.arm == arm) & (frame.lr == lr)]
    if sorted(rows.seed) != list(seeds) or not np.isfinite(rows[SCORES]).all().all():
        raise ValueError(f"Incomplete observations for {arm} at {lr:g}")
    if arm != "SFT" and not np.isfinite(rows[GEOMETRY]).all().all():
        raise ValueError(f"Incomplete geometry for {arm} at {lr:g}")
    return dict(
        arm=arm,
        lr=lr,
        seeds=len(rows),
        evaluations=int(rows.n.sum()),
        errors=int(rows.errors.sum()),
        prefix_errors=int(rows.err_pre2.sum()),
        accuracy_pct=100 * rows.accuracy.mean(),
        valid_pct=100 * rows.valid.mean(),
        exit12_pct=100 * (rows.loss_1 + rows.loss_2).mean(),
        exit56_pct=100 * (rows.loss_5 + rows.loss_6).mean(),
        delta_erank=rows.delta_erank.mean(),
        delta_erank_sd=rows.delta_erank.std(ddof=1),
        erank200=rows.erank.mean(),
        left=rows.left.mean(),
    )


def cells(row, table, tex):
    y = left = "---" if tex else "—"
    if row["arm"] != "SFT":
        mean, sd = row["delta_erank"], row["delta_erank_sd"]
        y = rf"${mean:.3f} \pm {sd:.3f}$" if tex else f"{mean:.3f} ± {sd:.3f}".replace("-", "−")
        left = f"{row['left']:.4f}"
    err = [str(row["errors"]), str(row["prefix_errors"])]
    scores = [f"{row[key]:.3f}" for key in ("accuracy_pct", "valid_pct")]
    if table == 1:
        power = int(round(-np.log10(row["lr"] / 5)))
        rate = (
            rf"$5\times10^{{-{power}}}$"
            if tex
            else f"5 × 10⁻{str(power).translate(str.maketrans('456', '⁴⁵⁶'))}"
        )
        return [rate, row["arm"], y, f"{row['erank200']:.3f}", left, *scores, *err]
    exits = [f"{row[key]:.3f}" for key in ("exit12_pct", "exit56_pct")]
    return [row["arm"], *err, *scores, *exits, y, left]


def write(out, number, rows, title, headings, note):
    target = out / f"table{number}"
    pd.DataFrame(rows).to_csv(target.with_suffix(".csv"), index=False, float_format="%.12g")
    md = [
        f"# Table {number}. {title}",
        "",
        "| " + " | ".join(headings) + " |",
        "|" + "---:|" * len(headings),
    ]
    cols = "rlrrrrrrr" if number == 1 else "lrrrrrrrr"
    tex_headers = [
        name.replace("%", r"\%")
        .replace("–", "--")
        .replace("Y ± SD", r"$Y \pm \mathrm{SD}$")
        .replace("eRank 200", r"$\mathrm{eRank}_{200}$")
        for name in headings
    ]
    tex = [
        r"\begin{tabular}{@{}" + cols + r"@{}}",
        r"\toprule",
        " & ".join(tex_headers) + r" \\",
        r"\midrule",
    ]
    for i, row in enumerate(rows):
        if i and rows[i - 1]["lr"] != row["lr"]:
            tex.append(r"\midrule")
        tex.append(" & ".join(cells(row, number, True)) + r" \\")
        md.append("| " + " | ".join(cells(row, number, False)) + " |")
    tex.extend([r"\bottomrule", r"\end{tabular}"])
    common = (
        "Counts sum greedy generations across seeds. Prefix counts the subset of errors "
        "whose first impossible character is at position 1 or 2. Acc. is exact greedy "
        "accuracy. Valid sums the model probabilities of all three legal answers. "
        "Y is the change in effective rank from step 25 to 200, reported as the mean "
        "and sample standard deviation across paired seeds. L is left-subspace overlap "
        "between steps 5 and 200. Other continuous values are seed means."
    )
    md.extend(
        [
            "",
            note,
            "",
            common,
            "",
            "Run `python scripts/make_tables.py` from the repository root to regenerate "
            "this table from recorded results. The LaTeX fragment requires `booktabs`.",
        ]
    )
    target.with_suffix(".tex").write_text("\n".join(tex) + "\n", encoding="utf-8")
    target.with_suffix(".md").write_text("\n".join(md) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    parser.add_argument("--out", type=Path, default=ROOT / "tables")
    args = parser.parse_args()
    old, new = load(args.results)
    rows1 = [summarize(old, arm, lr, (11, 23, 47)) for lr, arms in ARMS.items() for arm in arms]
    rows2 = [summarize(new, arm, 5e-4, (59, 71, 83, 97, 109)) for arm in ["SFT", "D", "G", "H"]]
    args.out.mkdir(parents=True, exist_ok=True)
    scores = ["Acc. (%)", "Valid (%)"]
    counts = ["Errors", "Prefix"]
    write(
        args.out,
        1,
        rows1,
        "Exploratory conditions across three learning rates",
        ["LR", "Arm", "Y ± SD", "eRank 200", "L", *scores, *counts],
        "Each condition has 3,072 evaluations of the same 1,024 prompts across seeds 11, 23 and 47. "
        "LR is the adapter learning rate. eRank 200 is the final effective rank. "
        "The 14 rows cover all 42 exploratory runs in `runs57.csv`.",
    )
    write(
        args.out,
        2,
        rows2,
        "Paired replication on new prompts",
        ["Arm", *counts, *scores, "Exit 1–2 (%)", "Exit 5–6 (%)", "Y ± SD", "L"],
        "Each row covers 5,120 evaluations of the same 1,024 new prompts across seeds 59, 71, "
        "83, 97 and 109. Every adapter uses a learning rate of 5 × 10⁻⁴. "
        "SFT is the selected base for each seed, so LoRA geometry is undefined. "
        "Exit denotes the probability of first leaving the legal answer tree in the specified "
        "pair of positions. Generation metrics come from `probability20.csv`, checked against "
        "the 15 corresponding adapter rows in `runs57.csv`.",
    )
    print(f"Saved paper tables in {args.out}")


if __name__ == "__main__":
    main()
