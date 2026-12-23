"""Energy entropy and left/right singular subspaces of rank-eight LoRA increments."""

import math

import torch


@torch.no_grad()
def spectrum(model, reference=None):
    """Return per-module records and compact bases. Pass step-5 bases at later steps.

    With no reference, valid subspaces are compared to themselves. Overlaps are
    undefined if either basis is rank deficient or tied at the truncation edge.
    gap4 is (sigma4 - sigma5) / sigma1. The cutoff accounts for FP32 products
    rounded before their CPU float64 SVD.
    """
    deltas = model.lora_deltas()
    if reference is not None and set(reference) != set(deltas):
        raise ValueError("Reference modules do not match the current model")
    rows, bases = [], {}
    for name, delta in deltas.items():
        w = delta.detach().to(device="cpu", dtype=torch.float64)
        if w.ndim != 2 or min(w.shape) < 8 or not torch.isfinite(w).all():
            raise ValueError(f"Invalid LoRA increment for {name}")
        u, singular, vh = torch.linalg.svd(w, full_matrices=False)
        s = singular[:8]
        threshold = max(w.shape) * torch.finfo(torch.float32).eps * float(s[0])
        rank = int((singular > threshold).sum())
        if rank > 8:
            raise ValueError(f"{name}: numerical rank {rank} exceeds adapter rank 8")
        norm = float(singular.norm())
        erank = gap4 = top1 = None
        if rank:
            prob = s.square() / s.square().sum()
            erank = float(torch.exp(-torch.special.xlogy(prob, prob).sum()))
            top1 = float(prob[0])
            gap4 = float((s[3] - s[4]) / s[0])
        bases[name] = {
            "left": u[:, :8].clone(),
            "right": vh[:8].T.clone(),
            "valid8": rank == 8,
            "valid4": rank >= 4 and float(s[3] - s[4]) > threshold,
        }
        cur = bases[name]
        ref = cur if reference is None else reference[name]
        row = dict(
            module=name, erank=erank, norm=norm, numerical_rank=rank, gap4=gap4, top1_share=top1
        )
        for size, prefix in [(8, ""), (4, "top4_")]:
            valid = cur[f"valid{size}"] and ref[f"valid{size}"]
            for side in ("left", "right"):
                overlap = None
                if valid:
                    cross = ref[side][:, :size].cpu().T @ cur[side][:, :size]
                    overlap = float((cross.square().sum() / size).clamp(0, 1))
                row[prefix + side] = overlap
        rows.append(row)
    return rows, bases


def check_spectrum():
    """Analytic checks, including a change to only the left singular subspace."""

    class Fixture:
        def __init__(self, matrix):
            self.matrix = matrix

        def lora_deltas(self):
            return {"test": self.matrix}

    def measure(w, ref=None):
        rows, basis = spectrum(Fixture(w), ref)
        return rows[0], basis

    w = torch.zeros(16, 16, dtype=torch.float64)
    zero, _ = measure(w)
    assert zero["erank"] is None and zero["left"] is None
    w[0, 0] = 1
    one, _ = measure(w)
    assert one["erank"] == 1 and one["right"] is None
    w.diagonal()[:8] = 1
    uniform, _ = measure(w)
    assert math.isclose(uniform["erank"], 8) and uniform["top4_left"] is None
    w.diagonal()[:4] = 2
    base, ref = measure(w)
    assert math.isclose(base["top1_share"], 0.2)
    assert math.isclose(
        base["erank"], math.exp(-4 * (0.2 * math.log(0.2) + 0.05 * math.log(0.05)))
    )
    moved, _ = measure(3 * w.roll(8, dims=0), ref)
    assert math.isclose(base["erank"], moved["erank"])
    for prefix in ("", "top4_"):
        assert math.isclose(moved[prefix + "left"], 0, abs_tol=1e-12)
        assert math.isclose(moved[prefix + "right"], 1)
    return {
        "uniform_erank": uniform["erank"],
        "rank1_erank": one["erank"],
        "rotated_left": moved["left"],
        "unchanged_right": moved["right"],
    }
