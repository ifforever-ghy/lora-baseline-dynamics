"""Regenerate all five figures from the public tables. No model runtime required."""

import argparse
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "results"
INK = "#142E45"
MUTE = "#465F73"
GRID = "#DDE6EC"
A, D, G, H = "#7752A4", "#245AB0", "#007A66", "#B54C10"
PALE = ["#EAF1FC", "#DDF4EB", "#FBECDD"]
mpl.rcParams.update(
    {
        "font.size": 9,
        "text.color": INK,
        "axes.labelcolor": INK,
        "axes.edgecolor": "#9CB0BD",
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.spines.left": False,
        "axes.axisbelow": True,
        "axes.titleweight": "bold",
        "axes.titlesize": 10,
        "xtick.color": MUTE,
        "ytick.color": MUTE,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "xtick.major.pad": 5,
        "ytick.major.pad": 4,
        "grid.color": GRID,
        "grid.linewidth": 0.65,
        "lines.linewidth": 1.8,
        "lines.markersize": 4.5,
        "legend.frameon": False,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
        "svg.hashsalt": "lora",
        "savefig.facecolor": "white",
        "font.family": "DejaVu Sans",
    }
)


def group(data):
    group = pd.read_csv(data / "example_group.csv")
    prompt = group.prompt.iloc[0]
    reward = group.reward.to_numpy()
    weights = reward - reward.mean()
    assert weights.sum() == 0 and group.candidate.str[:2].nunique() == 1
    fig, ax = plt.subplots(figsize=(7.2, 3.05))
    fig.subplots_adjust(left=0.013, right=0.99, bottom=0.025, top=0.99)
    ax.set(xlim=(0, 100), ylim=(0, 42))
    ax.axis("off")

    def note(x, y, s, c=INK, size=9, w="normal", align="left", font="DejaVu Sans"):
        ax.text(x, y, s, color=c, fontsize=size, weight=w, ha=align, va="center", family=font)

    note(1, 39, "a   One offline group", size=10, w="bold")
    note(1, 34, f"Prompt   {prompt}", D, 10, "bold", font="DejaVu Sans Mono")
    note(32, 34, "Reward", MUTE, 8, align="center")
    note(44, 34, "Centered", MUTE, 8, align="center")
    for j in range(7):
        x = 3 + j * 3.82
        c = G if j < 2 else H if 4 <= j < 6 else MUTE
        note(x, 29.8, str(j + 1), c, 8, "bold", "center")
        ax.add_patch(
            Rectangle(
                (x - 1.79, 10.35),
                3.58,
                17.5,
                fc=PALE[1] if j < 2 else PALE[2] if j in (4, 5) else "#F2F5F7",
            )
        )
        for i, v in enumerate(group.candidate):
            note(
                x,
                25.7 - i * 4.4,
                v[j],
                c if c != MUTE else INK,
                11,
                "bold",
                "center",
                "DejaVu Sans Mono",
            )
    for i, w in enumerate(weights):
        note(32, 25.7 - i * 4.4, str(reward[i]), INK, 10, "normal", "center")
        note(
            44,
            25.7 - i * 4.4,
            f"{w:+.2f}".replace("-", "−"),
            D,
            10,
            "bold",
            "center",
            "DejaVu Sans Mono",
        )
    ax.plot([1, 49], [9.1, 9.1], lw=0.75, c=GRID)
    note(1, 5.6, "Sum of centered rewards", MUTE, 8.5)
    note(44, 5.6, f"{weights.sum():.2f}", D, 10, "bold", "center", "DejaVu Sans Mono")
    ax.plot([52, 52], [3, 40], lw=0.85, c=GRID)
    note(55, 39, "b   Where the signal cancels", size=10, w="bold")
    note(55, 33.8, "D    Centered contrast", D, 9.5, "bold")
    note(55, 29.9, "The first two tokens share both target", size=8.7)
    note(55, 26.6, "and history. Their direct gradients cancel.", size=8.7)
    note(55, 21, "G    Restore positions 1–2", G, 9.5, "bold")
    note(55, 17, "Add positive loss on the shared prefix.", size=8.7)
    note(55, 11.5, "H    Restore positions 5–6", H, 9.5, "bold")
    note(55, 7.6, "These digits match, but their histories", size=8.7)
    note(55, 4.3, "can differ after position 3.", size=8.7)
    return fig


def trajectories(data):
    df = pd.read_csv(data / "trajectories42.csv").query("projection == 'All'")
    fig, axs = plt.subplots(2, 3, figsize=(7.2, 4.07), sharex=True, sharey="row")
    fig.subplots_adjust(
        top=0.803, left=0.097, right=0.98, bottom=0.16, wspace=0.12, hspace=0.155
    )
    for col, (lr, lab) in enumerate(
        [(5e-6, "5 × 10⁻⁶"), (5e-5, "5 × 10⁻⁵"), (5e-4, "5 × 10⁻⁴")]
    ):
        axs[0, col].set_title(f"LR  {lab}", pad=7)
        for row, (key, ylab, ylim, yt) in enumerate(
            [
                ("erank", "Effective rank", (2.85, 5.12), [3, 3.5, 4, 4.5, 5]),
                ("left", "Left overlap", (0.17, 1.04), [0.2, 0.4, 0.6, 0.8, 1.0]),
            ]
        ):
            ax = axs[row, col]
            ax.set_xscale("log")
            ax.xaxis.set_minor_locator(NullLocator())
            ax.set(xlim=(4.5, 222), ylim=ylim, yticks=yt)
            ticks = [5, 10, 25, 50, 100, 200]
            ax.set_xticks(ticks, labels=ticks)
            ax.tick_params(axis="x", labelsize=7.6)
            if not col:
                ax.set_ylabel(ylab)
            ax.grid(axis="y")
            ax.axvline(25, lw=0.85, ls=(0, (2, 2)), c="#96AABB")
            for arm, name, c, marker in [
                ("A", "A   Reward only", A, "o"),
                ("D", "D   Centered contrast", D, "s"),
            ]:
                s = df[(df.lr == lr) & (df.arm == arm)].pivot(
                    index="step", columns="seed", values=key
                )
                assert s.shape == (7, 3)
                ax.plot(s.index, s.values, c=c, lw=0.77, alpha=0.26)
                ax.plot(
                    s.mean(axis=1),
                    c=c,
                    marker=marker,
                    ms=3.9,
                    lw=1.65,
                    markeredgewidth=0.48,
                    markeredgecolor="white",
                    label=name,
                    linestyle="-" if arm == "A" else "--",
                )
    fig.legend(
        *axs[0, 0].get_legend_handles_labels(),
        loc="upper center",
        ncol=2,
        bbox_to_anchor=(0.53, 1.012),
    )
    fig.text(0.54, 0.035, "Adaptation step  (log scale)", ha="center")
    return fig


def interaction(data):
    df = pd.read_csv(data / "runs57.csv").query("phase == 'exploratory'")
    fig, axs = plt.subplots(
        1, 3, figsize=(7.2, 2.92), gridspec_kw={"width_ratios": [1, 1, 1.06]}
    )
    fig.subplots_adjust(top=0.754, left=0.109, right=0.982, bottom=0.224, wspace=0.34)
    ax2 = axs[2]
    for j, (lr, title) in enumerate([(5e-5, "5 × 10⁻⁵"), (5e-4, "5 × 10⁻⁴")]):
        ax = axs[j]
        s = df[df.lr == lr].pivot(index="seed", columns="arm", values="delta_erank")
        ax.set_title(f"LR  {title}", pad=10)
        ax.set(
            xlim=(-0.38, 1.38),
            xticks=[0, 1],
            ylim=(-1.16, -0.18),
            yticks=[-1, -0.8, -0.6, -0.4],
        )
        ax.set_xticklabels(["By k", "Equal"])
        if not j:
            ax.set_ylabel("Rank change, Y")
        else:
            ax.tick_params(labelleft=False)
        ax.grid(axis="y")
        for arms, c, marker, label in [
            ("AB", A, "o", "Positive only"),
            ("CD", D, "s", "Signed contrast"),
        ]:
            v = s[list(arms)].mean()
            ax.plot([0, 1], v.values, marker=marker, c=c, label=label, lw=1.9, ms=5)
            for i, a in enumerate(arms):
                y = v[a]
                shift = (
                    (15 if arms == "AB" else -15) if j == 0 else (13 if arms == "CD" else -14)
                )
                ax.annotate(
                    f"{a}  {y:.2f}".replace("-", "−"),
                    (i, y),
                    xytext=(2 if i == 0 else -2, shift),
                    textcoords="offset points",
                    color=c,
                    ha="center",
                    va="center",
                    fontsize=7.9,
                    weight="bold",
                )
        effect = (s.D - s.C) - (s.B - s.A)
        ax2.plot(
            j + np.linspace(-0.115, 0.115, len(effect)),
            effect,
            marker="o",
            ls="",
            ms=5.2,
            mec=INK,
            mfc="white",
            mew=1.05,
        )
        ax2.plot([j - 0.21, j + 0.21], [effect.mean()] * 2, lw=2.6, c=G)
        ax2.text(
            j,
            effect.max() + 0.075,
            f"{effect.mean():+.3f}",
            ha="center",
            fontsize=8.5,
            weight="bold",
            color=G,
        )
    ax2.set_title("Paired interaction", pad=10)
    ax2.set(xlim=(-0.41, 1.41), ylim=(-0.14, 0.77), yticks=[0, 0.2, 0.4, 0.6], xticks=[0, 1])
    ax2.set_xticklabels(["5 × 10⁻⁵", "5 × 10⁻⁴"])
    ax2.axhline(0, c=MUTE, ls="--", lw=0.9)
    ax2.grid(axis="y")
    fig.text(0.355, 0.047, "Prompt weighting", ha="center")
    fig.text(0.86, 0.047, "Learning rate", ha="center")
    handles, labels = axs[0].get_legend_handles_labels()
    fig.legend(
        handles
        + [
            mpl.lines.Line2D([], [], marker="o", ls="", mec=INK, mfc="white"),
            mpl.lines.Line2D([], [], c=G, lw=2.6),
        ],
        labels + ["Seed", "Mean interaction"],
        ncol=4,
        loc="upper center",
        bbox_to_anchor=(0.52, 1.02),
        columnspacing=1.5,
        fontsize=8.5,
    )
    return fig


def replication(data):
    prob = pd.read_csv(data / "probability20.csv").sort_values(["seed", "arm"]).round(11)
    p = prob.pivot(index="seed", columns="arm", values="valid") * 100
    errors = prob.pivot(index="seed", columns="arm", values="errors")
    assert len(p) == 5 and (prob.n == 1024).all()
    fig, (ax, bx) = plt.subplots(
        1, 2, figsize=(7.2, 3.45), gridspec_kw={"width_ratios": [0.94, 1.32]}
    )
    fig.subplots_adjust(top=0.875, bottom=0.177, left=0.015, right=0.981, wspace=0.14)
    ax.set(xlim=(-0.44, 3.46), ylim=(5.55, -1.3))
    ax.axis("off")
    ax.set_title("a   Greedy errors", loc="left", pad=5)
    for j, (txt, c) in enumerate(zip(["Seed", "D", "G", "H"], [MUTE, D, G, H])):
        ax.text(j, -0.83, txt, ha="center", va="center", color=c, weight="bold")
    for i, seed in enumerate(p.index):
        ax.text(0, i, seed, ha="center", va="center", color=MUTE)
        for j, (arm, c) in enumerate(zip("DGH", [D, G, H]), 1):
            count = errors.loc[seed, arm]
            ax.add_patch(
                Rectangle(
                    (j - 0.46, i - 0.433),
                    0.92,
                    0.866,
                    fc=c,
                    alpha=0.055 + 0.29 * count / errors.D.max(),
                )
            )
            ax.text(
                j,
                i,
                str(count),
                ha="center",
                va="center",
                weight="bold" if count else "normal",
                color=INK if count else MUTE,
                fontsize=9.5,
            )
    ax.plot([-0.39, 3.45], [4.58] * 2, c="#92A9B9", lw=0.75)
    ax.text(0, 5.02, "All", ha="center", va="center", weight="bold")
    for j, (arm, c) in enumerate(zip("DGH", [D, G, H]), 1):
        ax.text(
            j,
            5.02,
            str(errors[arm].sum()),
            ha="center",
            va="center",
            weight="bold",
            color=c,
            fontsize=10.5,
        )
    bx.set(xlim=(-0.1, 3.44), ylim=ax.get_ylim(), yticks=[], xticks=np.arange(0, 3.1, 0.5))
    bx.set_title("b   Gain in legal-answer probability", loc="left", pad=5)
    bx.spines["bottom"].set_visible(False)
    bx.grid(axis="x")
    bx.axvline(0, c="#90A7B7", lw=0.9)
    bx.axhline(4.58, c="#92A9B9", lw=0.75)
    bx.set_xlabel("Change from D  (percentage points)", labelpad=5)
    for i in range(5):
        bx.axhline(i, c=GRID, lw=0.55, zorder=0)
    for arm, c, marker, offset in [("G", G, "o", -0.175), ("H", H, "^", 0.175)]:
        v = p[arm] - p.D
        xs = np.r_[v, v.mean()]
        ys = np.arange(6) + offset
        bx.scatter(
            xs, ys, s=34, marker=marker, fc=c, ec="white", lw=0.55, label=f"{arm} − D", zorder=4
        )
        for i, x in enumerate(xs):
            bx.text(
                x + 0.09,
                ys[i],
                f"{x:+.2f}",
                va="center",
                size=7.5,
                color=c,
                weight="bold" if i == 5 else "normal",
            )
    bx.legend(
        loc="center",
        bbox_to_anchor=(0.48, 0.935),
        ncol=2,
        handletextpad=0.1,
        columnspacing=1.25,
        fontsize=8.5,
        facecolor="white",
        frameon=True,
        framealpha=1,
        edgecolor="none",
        borderpad=0.1,
    )
    return fig


def positions(data):
    p = pd.read_csv(data / "probability20.csv").sort_values(["seed", "arm"]).round(11)
    cols = [f"loss_{i}" for i in range(1, 8)]
    assert np.allclose(p[cols].sum(axis=1) + p.valid, 1)
    m = p.groupby("arm")[cols].mean() * 100
    fig, (ax, bx) = plt.subplots(
        1, 2, figsize=(7.2, 3.12), gridspec_kw={"width_ratios": [1.62, 1]}
    )
    fig.subplots_adjust(top=0.763, left=0.086, right=0.963, bottom=0.192, wspace=0.28)
    for j, (arm, c) in enumerate(zip("DGH", [D, G, H])):
        ax.bar(np.arange(1, 8) + (j - 1) * 0.24, m.loc[arm], width=0.218, color=c, label=arm)
    ax.set(
        xticks=range(1, 8),
        xlim=(0.47, 7.53),
        ylabel="First-exit probability (%)",
        xlabel="Answer position",
        ylim=(0, 1.08),
    )
    ax.set_title("a   First impossible character", pad=10, loc="left")
    ax.grid(axis="y")
    bx.set_title("b   D to G by seed", pad=10, loc="left")
    x = p[p.arm == "D"].set_index("seed")[cols] - p[p.arm == "G"].set_index("seed")[cols]
    total = x.sum(axis=1) * 100
    prefix = x[cols[:2]].sum(axis=1) * 100
    ys = np.arange(len(total))
    bx.set(
        ylim=(4.58, -0.55),
        yticks=ys,
        yticklabels=total.index,
        xlim=(0, 3.11),
        xticks=[0, 1, 2, 3],
        xlabel="Reduction (pp)",
    )
    bx.grid(axis="x")
    bx.barh(ys, prefix, color=G, height=0.41)
    bx.plot(total, ys, "D", c=INK, mec="white", mew=0.5, ms=5.4)
    fig.legend(
        *ax.get_legend_handles_labels(),
        loc="upper left",
        bbox_to_anchor=(0.174, 1.008),
        ncol=3,
        handlelength=1.15,
        columnspacing=1.6,
        handletextpad=0.5,
    )
    fig.legend(
        [mpl.patches.Patch(fc=G), mpl.lines.Line2D([], [], marker="D", ls="", color=INK)],
        ["1–2", "All positions"],
        loc="upper right",
        bbox_to_anchor=(0.99, 1.008),
        ncol=2,
        handletextpad=0.4,
        columnspacing=0.95,
        handlelength=1.05,
        fontsize=8.5,
    )
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "figures")
    parser.add_argument("--results", type=Path, default=DATA)
    parser.add_argument(
        "--formats", nargs="+", choices=["pdf", "png", "svg"], default=["pdf", "png"]
    )
    opts = parser.parse_args()
    opts.out.mkdir(parents=True, exist_ok=True)
    for name, draw in [
        ("01_cancellation", group),
        ("02_dynamics", trajectories),
        ("03_interaction", interaction),
        ("04_replication", replication),
        ("05_positions", positions),
    ]:
        fig = draw(opts.results)
        for ext in opts.formats:
            meta = {"pdf": {"CreationDate": None}, "svg": {"Date": None}, "png": {}}[ext]
            fig.savefig(opts.out / f"{name}.{ext}", dpi=320, metadata=meta)
        plt.close(fig)
        print(name)


if __name__ == "__main__":
    main()
