"""CPU replay for the exact three-answer arithmetic grammar used by this project."""

from hashlib import sha256

import numpy as np
import pandas as pd
import torch

from .dataset import VOCAB
from .evaluation import KEY, REFERENCE, compare, open_seed, sources
from .metrics import spectrum
from .model import answer_logits, load_model


def token_ids(words):
    return torch.tensor([[VOCAB.index(c) for c in word] for word in words])


def test_cases(seed, prompts):
    """Rebuild the 3 x 3 candidate grid independently from the recorded prompts."""
    grid = []
    for prompt in prompts:
        target, low = int(prompt[:3]), int(prompt[3:6])
        grid.extend(
            f"{prompt}{target - low - i:03}+{low + j:03}" for i in range(3) for j in range(3)
        )
    seq = token_ids(grid).view(len(prompts), 9, 14)
    expected = seed.metadata("spec.json")["splits"]["test"]["sha256"]
    if sha256(seq.numpy().tobytes()).hexdigest() != expected:
        raise ValueError(f"Seed {seed.number}: test sequence hash mismatch")
    if not (seq[:, :, 7:9] == seq[:, :1, 7:9]).all():
        raise ValueError("First two answer tokens must be shared across candidates")
    return seq


def score_grid(logits, seq):
    """Probability of leaving the legal prefix tree for the first time at each token.

    Three valid paths suffice. All nine alternatives share a six-token prefix with
    one valid path. The three legal strings first branch at token 3, so we count
    the shared first two digits once.
    """
    lp = logits.log_softmax(-1).double()
    first_six = lp[:, :, :6].gather(-1, seq[:, [0, 4, 8], 7:13, None]).squeeze(-1)
    last = lp[:, :, -1].gather(-1, seq[:, :, 13].reshape(-1, 3, 3))
    grid = last + first_six.sum(-1, keepdim=True)
    correct = torch.eye(3, dtype=torch.bool)
    valid = grid[:, correct].exp().sum(1)
    near = grid[:, ~correct].exp().sum(1)
    prefix = first_six.cumsum(-1).exp()
    cumulative = torch.cat(
        (
            torch.ones_like(valid[:, None]),
            prefix[:, 0, :2],
            prefix[:, :, 2:].sum(1),
            valid[:, None],
        ),
        dim=1,
    )
    losses = -cumulative.diff(dim=1)
    if (
        not torch.isfinite(grid).all()
        or losses.min() < -2e-6
        or (valid + near).max() > 1.000002
    ):
        raise ValueError("Invalid probability mass")
    metrics = dict(
        valid=valid.mean().item(),
        near=near.mean().item(),
        offgrid=(1 - valid - near).mean().item(),
        fail2=losses[:, :2].sum(1).mean().item(),
    )
    metrics.update({f"loss_{j}": v for j, v in enumerate(losses.mean(0).tolist(), 1)})
    return metrics, grid[:, correct].mean(1) / 7, grid[:, ~correct].mean(1) / 7


def batched_logits(model, x):
    return torch.cat([answer_logits(model, batch) for batch in x.split(64)])


@torch.inference_mode()
def verify_model(model, seq, predictions):
    legal = seq[:, [0, 4, 8]]
    logits = batched_logits(model, legal)
    metrics, pos, neg = score_grid(logits, seq)
    for col, score in [("pos_lp", pos), ("neg_lp", neg)]:
        np.testing.assert_allclose(
            score.numpy(), predictions[col].to_numpy(), atol=2e-5, rtol=0
        )

    # A causal decoder reproduces the greedy sequence iff each observed character
    # is the argmax on its own prefix. Reuse legal paths where possible.
    response = token_ids(predictions.response)
    is_path = legal[:, :, 7:].eq(response[:, None, :]).all(-1)
    hit = is_path.any(1)
    greedy = logits[torch.arange(len(seq)), is_path.long().argmax(1)]
    if (~hit).any():
        missed = torch.cat((seq[~hit, 0, :7], response[~hit]), 1)
        greedy[~hit] = batched_logits(model, missed)
    mismatches = (greedy.argmax(-1) != response).any(1)
    if mismatches.any():
        raise ValueError(f"CPU greedy replay disagreed on {mismatches.sum().item()} prompts")
    np.testing.assert_array_equal(hit.long().numpy(), predictions.correct.to_numpy())
    metrics["accuracy"] = hit.double().mean().item()
    return metrics


def replay(root, seed_number=None, check=True):
    rows = []
    for number, path in sources(root, seed_number).items():
        with open_seed(number, path) as seed:
            location = path if path.is_file() else path.parent
            base_pred = seed.table("base_predictions.csv")
            seq = test_cases(seed, base_pred.prompt)
            for name in ("SFT", *seed.branches):
                pred = base_pred
                arm, lr = "SFT", 5e-4
                if name != "SFT":
                    arm, rate = name.split("_")
                    lr = float(rate)
                    pred = seed.table(f"{name}/predictions.csv")
                model = load_model(location, number, arm, lr)
                if name != "SFT":
                    fields = ["module", "norm", "erank", "top1_share", "numerical_rank"]
                    final = pd.DataFrame(spectrum(model)[0])[fields]
                    geo = pd.DataFrame(seed.metadata(f"{name}/geometry.json"))
                    compare(final, geo[geo.step == 200], ["module"], tolerance=1e-5)
                if not pred.prompt.equals(base_pred.prompt):
                    raise ValueError(f"Test prompts changed in {number}/{name}")
                metrics = verify_model(model.eval(), seq, pred)
                rows.append(dict(seed=number, arm=arm, lr=lr, **metrics))
            print(
                f"Seed {number}: SFT replayed, adapters checked: {len(seed.branches)}",
                flush=True,
            )
    result = pd.DataFrame(rows)
    if check:
        ref = pd.read_csv(REFERENCE / "runs57.csv")
        if seed_number is not None:
            ref = ref[ref.seed == seed_number]
        compare(result[result.arm != "SFT"], ref, KEY)
        base_masses = pd.concat(
            pd.read_csv(REFERENCE / f"probability{i}.csv") for i in (45, 20)
        )
        base_masses = base_masses[base_masses.arm == "SFT"].copy()
        base_masses["fail2"] = base_masses.loss_1 + base_masses.loss_2
        base_acc = pd.concat(pd.read_csv(REFERENCE / f"bases{i}.csv") for i in (42, 5))
        base_masses = base_masses.drop(columns="accuracy").merge(
            base_acc[KEY + ["accuracy"]], on=KEY, validate="one_to_one"
        )
        compare(
            result[result.arm == "SFT"], base_masses[base_masses.seed.isin(result.seed)], KEY
        )
    return result
