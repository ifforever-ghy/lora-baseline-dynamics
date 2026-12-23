"""Rebuild the paper's run-level observations from archived logs or a fresh run."""

import json
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass
from io import StringIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CHECKPOINTS = ROOT / "checkpoints"
REFERENCE = ROOT / "results"
KEY = ["seed", "arm", "lr"]
CHECKS = [5, 10, 25, 50, 100, 150, 200]
CURVES = ["erank", "left", "right", "norm", "top1_share", "top4_left", "top4_right"]
SPLITS = {
    "52428a1395685838a298ddf74dde2044f8113b8ce36a4523c0bcc844d616a8cd": "exploratory",
    "bd41eb7fe838d041bbd8c13c7b7c975d96a33acbda240146965155cb35da20b9": "replication",
}


@dataclass(frozen=True)
class Seed:
    """One seed directory, possibly stored under a matching prefix in a ZIP."""

    number: int
    source: Path | ZipFile
    branches: tuple[str, ...]
    phase: str

    def read(self, name):
        if isinstance(self.source, ZipFile):
            return self.source.read(f"{self.number}/{name}")
        return (self.source / name).read_bytes()

    def metadata(self, name):
        return json.loads(self.read(name))

    def table(self, name):
        return pd.read_csv(
            StringIO(self.read(name).decode()),
            keep_default_na=False,
            dtype={"prompt": str, "response": str},
        )


def sources(root, only=None):
    """Find completed full-size experiments. Reject ambiguous seed assignments."""
    root = Path(root)
    paths = (
        [root]
        if root.is_file() or (root / "spec.json").is_file()
        else [*root.glob("LoRA*_seed_*.zip"), *(p.parent for p in root.glob("*/spec.json"))]
    )
    found = {}
    for path in sorted(paths):
        number = int(path.stem.rsplit("_", 1)[-1])
        if only is not None and only != number:
            continue
        if number in found:
            raise ValueError(f"Two inputs contain seed {number}")
        found[number] = path
    if not found:
        raise FileNotFoundError(
            f"No matching seed ZIPs or completed seed directories in {root}"
        )
    return found


@contextmanager
def open_seed(number, path):
    """Read archive members directly. No untrusted files are extracted or executed."""
    source = ZipFile(path) if path.is_file() else path
    try:
        if isinstance(source, ZipFile):
            names = source.namelist()
            if len(names) != len(set(names)):
                raise ValueError(f"Duplicate archive member in {path}")
            names = [name.removeprefix(f"{number}/") for name in names]
        else:
            names = [f"{p.parent.name}/done.json" for p in path.glob("*/done.json")]
        branches = tuple(sorted(n.split("/")[0] for n in names if n.endswith("/done.json")))
        spec = Seed(number, source, branches, "").metadata("spec.json")
        phase = SPLITS.get(spec["splits"]["test"]["sha256"])
        if (
            spec["seed"] != number
            or phase is None
            or not branches
            or spec["config"]["steps"] != 200
        ):
            raise ValueError(f"Expected a completed 200-step study at {path}")
        yield Seed(number, source, branches, phase)
    finally:
        if isinstance(source, ZipFile):
            source.close()


def compare(frame, reference, keys, tolerance=2e-6):
    """Check all reported fields shared with the reference, without relying on row order."""
    x = frame.set_index(keys, verify_integrity=True).sort_index()
    y = reference.set_index(keys, verify_integrity=True).sort_index()
    if not x.index.equals(y.index):
        raise ValueError(
            f"Row mismatch for {keys}: {x.index.symmetric_difference(y.index)[:4]}"
        )
    for name in x:
        if name not in y:
            raise ValueError(f"Reference is missing {name}")
        if pd.api.types.is_numeric_dtype(x[name]):
            keep = np.isclose(x[name], y[name], rtol=0, atol=tolerance)
        else:
            keep = x[name].eq(y[name])
        if not keep.all():
            i = x.index[~keep][0]
            raise ValueError(f"Mismatch at {i}, {name}: {x.at[i, name]} vs {y.at[i, name]}")


def first_invalid(prompt, answer):
    """Return (outcome, first impossible digit or symbol), with 0 for a correct answer."""
    if len(prompt) != 7 or not prompt[:6].isdigit() or prompt[-1] != "=" or len(answer) != 7:
        raise ValueError("Expected seven characters each for prompt and answer")
    target, lo = int(prompt[:3]), int(prompt[3:6])
    legal = [f"{target - v:03}+{v:03}" for v in range(lo, lo + 3)]
    if answer in legal:
        return "valid", 0
    j = next(i for i in range(1, 8) if not any(v.startswith(answer[:i]) for v in legal))
    if not (answer[:3].isdigit() and answer[3] == "+" and answer[4:].isdigit()):
        return "format", j
    if not lo <= int(answer[4:]) <= lo + 2:
        return "range", j
    return "sum", j


def scoring(predictions, prompts):
    """Reclassify generated strings and locate the first impossible answer prefix."""
    if len(prompts) != 1024 or not predictions.prompt.equals(prompts) or not prompts.is_unique:
        raise ValueError("Expected 1,024 unique prompts, paired with the SFT evaluation")
    if not np.isfinite(predictions[["pos_lp", "neg_lp"]]).all().all():
        raise ValueError("Nonfinite prediction scores")
    errors = Counter()
    positions = Counter()
    for row in predictions.itertuples():
        kind, position = first_invalid(row.prompt, row.response)
        if kind != row.outcome or (position == 0) != row.correct:
            raise ValueError(f"Incorrect label for {row.prompt} {row.response}")
        errors[kind] += 1
        positions[position] += 1
    n = len(prompts)
    return {
        "n": n,
        "accuracy": errors["valid"] / n,
        "pos_lp": predictions.pos_lp.mean(),
        "neg_lp": predictions.neg_lp.mean(),
        "margin": (predictions.pos_lp - predictions.neg_lp).mean(),
        "errors": n - errors["valid"],
        "err_pre2": positions[1] + positions[2],
        "err_last": positions[7],
        "format_rate": 1 - errors["format"] / n,
        "range_rate": 1 - (errors["format"] + errors["range"]) / n,
        **{f"err_{name}": errors[name] for name in ("format", "range", "sum")},
        **{f"err_pos{j}": positions[j] for j in range(1, 8)},
    }


def trajectory(geometry):
    """Compute unweighted means across Q/V matrices, overall and separately."""
    modules = {f"{layer}.{side}" for layer in range(4) for side in "qv"}
    groups = geometry.groupby("step")
    if (
        sorted(groups.groups) != CHECKS
        or len(geometry) != 8 * len(CHECKS)
        or not all(set(rows.module) == modules for _, rows in groups)
    ):
        raise ValueError("Expected eight Q/V projections at each of seven steps")
    if not np.isfinite(geometry[CURVES]).all().all():
        raise ValueError("Missing or nonfinite spectral record")
    parts = geometry.assign(projection=geometry.module.str[-1].str.upper())
    return (
        pd.concat([parts, parts.assign(projection="All")])
        .groupby(KEY + ["projection", "step"], as_index=False)[CURVES]
        .mean()
    )


def geometry_metrics(curves):
    """Summarize the endpoint and the changes over steps 25–100 and 100–200."""
    result = {}
    for projection, rows in curves.groupby("projection"):
        trace = rows.set_index("step")
        rank = trace.erank
        prefix = "" if projection == "All" else projection.lower() + "_"
        result[prefix + "early"] = rank.at[100] - rank.at[25]
        result[prefix + "late"] = rank.at[200] - rank.at[100]
        result[prefix + ("delta" if prefix else "delta_erank")] = rank.at[200] - rank.at[25]
        for metric in ["left", "right", "norm"] if prefix else CURVES:
            result[prefix + metric] = trace.at[200, metric]
        if projection == "All":
            result.update({f"erank{i}": rank.at[i] for i in CHECKS[:-1]})
    result["v_minus_q_delta"] = result["v_delta"] - result["q_delta"]
    return result


def evaluate_branch(seed, branch, prompts):
    """Check an adapter's identity, its log and its recomputed summary against done.json."""
    info = seed.metadata(f"{branch}/done.json")
    identity = {k: info[k] for k in KEY}
    if (
        seed.number != info["seed"]
        or branch != f"{info['arm']}_{info['lr']:.0e}"
        or info["step"] != 200
        or info["split"] != "test"
    ):
        raise ValueError(f"Unexpected branch identity in seed {seed.number}, {branch}")

    log = seed.table(f"{branch}/train.csv")
    geo = pd.DataFrame(seed.metadata(f"{branch}/geometry.json"))
    for frame in (log, geo):
        if any(not frame[k].eq(v).all() for k, v in identity.items()):
            raise ValueError(f"Inconsistent log keys for {identity}")
    if (
        log.step.tolist() != list(range(1, 201))
        or not np.isfinite(log[["loss", "grad_norm", "prefix_nll"]]).all().all()
    ):
        raise ValueError(f"Incomplete or nonfinite training log for {identity}")

    curves = trajectory(geo)
    metrics = scoring(seed.table(f"{branch}/predictions.csv"), prompts)
    metrics.update(
        clip_rate=(log.grad_norm > 1).mean(),
        grad_mean=log.grad_norm.mean(),
        grad_max=log.grad_norm.max(),
        min_rank=geo.numerical_rank.min(),
        min_gap4=geo.gap4.min(),
        prefix_nll_first25=log.prefix_nll.iloc[:25].mean(),
        prefix_nll_last25=log.prefix_nll.iloc[-25:].mean(),
    )
    for k in metrics.keys() & info.keys():
        if not np.isclose(info[k], metrics[k], atol=2e-6, rtol=0):
            raise ValueError(f"{identity} {k}: done.json disagrees with raw data")
    metrics.update(geometry_metrics(curves))
    return {**info, **metrics, "phase": seed.phase}, curves


def evaluate(root=CHECKPOINTS, check=True):
    """Return adapter observations and all trajectories. Validate bundled data by default."""
    rows, curves, prompts_by_phase = [], [], {}
    for number, path in sources(root).items():
        with open_seed(number, path) as seed:
            prompts = seed.table("base_predictions.csv").prompt
            if not prompts_by_phase.setdefault(seed.phase, prompts).equals(prompts):
                raise ValueError(f"Seed {number}: inconsistent test order within phase")
            for branch in seed.branches:
                observations, trace = evaluate_branch(seed, branch, prompts)
                rows.append(observations)
                curves.append(trace)
    if len(prompts_by_phase) > 1 and set.intersection(
        *(set(x) for x in prompts_by_phase.values())
    ):
        raise ValueError("A test prompt appears in both study phases")
    runs = pd.DataFrame(rows)
    paths = pd.concat(curves, ignore_index=True)
    if check:
        compare(runs.drop(columns=["seconds"]), pd.read_csv(REFERENCE / "runs57.csv"), KEY)
        targets = pd.concat(pd.read_csv(REFERENCE / f"trajectories{i}.csv") for i in (42, 15))
        compare(paths, targets, KEY + ["projection", "step"], tolerance=1e-10)
    return runs, paths
