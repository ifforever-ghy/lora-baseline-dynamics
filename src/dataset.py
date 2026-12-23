"""Deterministic arithmetic task. No pretrained data or network access."""

from hashlib import sha256

import numpy as np
import torch

VOCAB = "0123456789+="


def digits(x):
    return (x[..., None] // np.array([100, 10, 1]) % 10).astype(np.int64)


def carry_count(a, b):
    ones = (a % 10 + b % 10) // 10
    return ones + ((a // 10 % 10 + b // 10 % 10 + ones) // 10)


def make_data(data_seed=2701):
    """Return splits of (sequence, reward) plus their data hashes.

    A prompt TTTaaa= admits three completions bbb+ccc where b + c = T and
    c lies in [a, a+2]. The SFT pool contains all three correct answers, the
    offline adaptation pool four mixed candidates, and evaluation all nine
    Cartesian combinations. The target sum T determines the split.
    """
    rng = np.random.default_rng(data_seed)
    bands = np.stack([rng.permutation(np.arange(i, i + 100)) for i in range(100, 1000, 100)])
    splits = {}
    meta = {}
    for label, lo, hi, n in [
        ("sft", 0, 50, 32768),
        ("adapt", 50, 80, 4096),
        ("val", 80, 90, 512),
        ("test", 90, 100, 1024),
    ]:
        targets = bands[:, lo:hi].ravel()
        t, a = np.broadcast_arrays(targets[:, None], np.arange(998)[None, :])
        ok = (a % 10 <= 7) & (t - a >= 2) & ((t - a) % 10 >= 2)
        t, a = t[ok], a[ok]
        select = rng.choice(t.size, size=n, replace=False)
        t, a = t[select], a[select]
        j = np.arange(3)
        aa = a[:, None] + j
        bb = t[:, None] - aa
        cf = carry_count(aa, bb).sum(1)
        assert np.all(aa // 10 == aa[:, :1] // 10) and np.all(bb // 10 == bb[:, :1] // 10)
        assert len(np.unique(t * 1000 + a)) == n
        prompt = np.column_stack((digits(t), digits(a), np.full(n, 11)))
        if label == "adapt":
            # Assign k at random within strata, alternating to keep the pool balanced.
            perm = np.lexsort((rng.random(n), cf, t // 100))
            one = np.empty(n, dtype=bool)
            one[perm] = np.arange(n) % 2 == 0
            same = rng.integers(0, 3, n)
            x = np.broadcast_to(j, (n, 3))
            y = np.where(one[:, None], (x + rng.integers(1, 3, (n, 1))) % 3, x)
            left = np.column_stack((x, same))
            right = np.column_stack(
                (y, np.where(one, same, (same + rng.integers(1, 3, n)) % 3))
            )
            ix = rng.random((n, 4)).argsort(1)
            left, right = [np.take_along_axis(z, ix, axis=1) for z in (left, right)]
        elif label == "sft":
            left = right = np.broadcast_to(j, (n, 3))
        else:
            left, right = [np.broadcast_to(z, (n, 9)) for z in (j.repeat(3), np.tile(j, 3))]
        bval, aval = np.take_along_axis(bb, left, 1), np.take_along_axis(aa, right, 1)
        seq = np.concatenate(
            [
                np.broadcast_to(prompt[:, None, :], (*left.shape, 7)),
                digits(bval),
                np.full((*left.shape, 1), 10),
                digits(aval),
            ],
            -1,
        ).copy()
        assert np.all(seq[:, :, 7:9] == seq[:, :1, 7:9])
        assert np.all(np.diff(np.sort(1000 * bval + aval, axis=1), axis=1) > 0)
        # Verify the actual serialized answers, independently of the pairing logic.
        p = np.array([100, 10, 1])
        actual_a, actual_b = seq[:, :, 11:] @ p, seq[:, :, 7:10] @ p
        good = (
            (actual_a + actual_b == t[:, None])
            & (actual_a >= a[:, None])
            & (actual_a <= a[:, None] + 2)
            & (seq[:, :, 10] == 10)
        )
        assert np.array_equal(good, left == right)
        if label == "adapt":
            assert np.all(good.sum(1) == np.where(one, 1, 3)) and one.sum() == n // 2
        else:
            assert np.all(good.sum(1) == 3)
        splits[label] = (torch.from_numpy(seq), torch.from_numpy(good.astype(np.float32)))
        meta[label] = dict(
            n=n, targets=sorted(set(t.tolist())), sha256=sha256(seq.tobytes()).hexdigest()
        )
    assert len(set().union(*(s["targets"] for s in meta.values()))) == sum(
        len(s["targets"]) for s in meta.values()
    )
    return splits, meta


def group_schedule(reward, steps, batch, seed):
    """Paired balanced batches, no replacement within a pass."""
    assert batch % 2 == 0
    rng = np.random.default_rng(seed)
    k = reward.cpu().numpy().sum(1)
    assert np.count_nonzero(k == 1) == np.count_nonzero(k == 3) == len(k) // 2
    assert len(k) % batch == 0
    passes = []
    for _ in range((steps * batch + len(k) - 1) // len(k)):
        cols = [rng.permutation(np.flatnonzero(k == j)).reshape(-1, batch // 2) for j in (1, 3)]
        passes.append(np.column_stack(cols))
    return torch.from_numpy(np.vstack(passes)[:steps]).to(reward.device)


# Fresh prompts in the held-out target pool. Old training and validation data unchanged.
TEST_SEED = 570271


def make_replication(data_seed=2701):
    """Replace the old test set while retaining its held-out pool of sums.

    For a given sum, prompts with anchors within two units can share one or
    more of their three legal answers. Excluding those anchors gives a fresh
    draw with neither prompts nor legal strings shared with the old test set.
    """
    splits, meta = make_data(data_seed)
    old = splits["test"][0].numpy()
    coeff = np.array([100, 10, 1])
    old_t, old_a = old[:, 0, :3] @ coeff, old[:, 0, 3:6] @ coeff
    targets = np.array(meta["test"]["targets"])
    assert len(targets) == 90
    t, a = np.broadcast_arrays(targets[:, None], np.arange(998)[None, :])
    ok = (a % 10 <= 7) & (t - a >= 2) & ((t - a) % 10 >= 2)
    excluded = np.concatenate([1000 * old_t + old_a + j for j in range(-2, 3)])
    ok &= ~np.isin(1000 * t + a, excluded)
    t, a = t[ok], a[ok]
    ids = np.random.default_rng(TEST_SEED).choice(len(t), 1024, replace=False)
    t, a = t[ids], a[ids]
    rows = np.stack([digits(t), digits(a)], 1).reshape(-1, 6)
    prompt = np.column_stack([rows, np.full(1024, 11)])
    i, j = np.repeat(np.arange(3), 3), np.tile(np.arange(3), 3)
    left_value = t[:, None] - a[:, None] - i
    right_value = a[:, None] + j
    seq = np.concatenate(
        [
            np.broadcast_to(prompt[:, None], (1024, 9, 7)),
            digits(left_value),
            np.full((1024, 9, 1), 10),
            digits(right_value),
        ],
        -1,
    ).copy()
    good = (seq[:, :, 7:10] @ coeff) + (seq[:, :, 11:] @ coeff) == t[:, None]
    assert np.array_equal(good, np.broadcast_to(i == j, good.shape))
    assert np.all(seq[:, :, 7:9] == seq[:, 0:1, 7:9])
    assert np.unique(1000 * t + a).size == 1024
    assert not set(t) & set().union(*(meta[k]["targets"] for k in ("sft", "adapt", "val")))

    def legal(z):
        return set(map(tuple, z[:, [0, 4, 8], 7:].reshape(-1, 7)))

    assert not (legal(seq) & legal(old))
    splits["test"] = (torch.from_numpy(seq), torch.from_numpy(good.astype(np.float32)))
    meta["test"] = dict(
        n=len(seq),
        targets=sorted(set(t.tolist())),
        sha256=sha256(seq.tobytes()).hexdigest(),
        test_seed=TEST_SEED,
        old_test_sha256=meta["test"]["sha256"],
        pool_size=int(ok.sum()),
        old_prompts_shared=0,
        old_legal_strings_shared=0,
        unit="held-out prompt, same original test-target pool",
    )
    return splits, meta
