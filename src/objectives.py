"""Factorial offline LoRA objectives and independent differentiable checks."""

import torch


def loss_for(arm, lp, reward):
    """Minimize negative weighted log likelihood on mixed, four-answer groups.

    lp contains one teacher-forced log probability per answer token [N, 4, 7].
    Each row of reward [N, 4] must contain both 0 and 1. Validate this in the
    data loader to avoid GPU synchronization in the training loop.
    """
    # Reintroduce only B's positive-answer loss on the removed positions.
    # The historical expressions below preserve the original FP32 arithmetic.
    if arm in ("G", "H"):
        removed = "E" if arm == "G" else "F"
        return loss_for("D", lp, reward) + (
            loss_for("B", lp, reward) - loss_for(removed, lp, reward)
        )
    if lp.ndim != 3 or lp.shape[1:] != (4, 7) or reward.shape != lp.shape[:2]:
        raise ValueError("Expected lp [N,4,7] and reward [N,4]")
    if arm not in ("A", "B", "C", "D", "E", "F"):
        raise ValueError(f"Unknown objective {arm!r}")

    # E and F use B's weighting. Keep all tokens in the input and keep the
    # original denominator even when two positions do not contribute directly.
    if arm == "E":
        scores = lp[..., 2:].sum(-1) / 7
    elif arm == "F":
        scores = (lp[..., :4].sum(-1) + lp[..., 6]) / 7
    else:
        scores = lp.mean(-1)

    k = reward.sum(-1)
    # Mixed groups have k=1 or k=3. Both give k(1-k/4)=3/4, so B and D
    # weight each prompt equally. A and C use k as the prompt weight.
    mass = k if arm in ("A", "C") else k * (1 - k / 4)
    direction = (reward * scores).sum(-1) / k
    if arm in ("C", "D"):
        wrong = ((1 - reward) * scores).sum(-1) / (4 - k)
        direction = (direction - wrong) / 2
    return -(mass * direction).sum() / mass.sum()


@torch.enable_grad()
def check_losses(model, seq, reward, token_fn):
    """Check scalar identities and gradients without updating parameters or .grad.

    Call at initialization and again after several steps, with dropout off.
    The separate per-response coefficients below provide a reference against
    which to check both the direction and the normalization of each arm.
    """
    if not torch.all((reward == 0) | (reward == 1)):
        raise ValueError("Rewards must be binary")
    k = reward.sum(-1, keepdim=True)
    if not torch.all((k > 0) & (k < 4)):
        raise ValueError("Every prompt must have correct and incorrect answers")
    params = tuple(p for p in model.parameters() if p.requires_grad)
    lp = token_fn(model, seq)
    prefix = lp[..., :2]
    ref = prefix[:, :1, :].expand_as(prefix)
    torch.testing.assert_close(prefix, ref, atol=2e-6, rtol=2e-5)
    errors = {"prefix_lp_max_abs": (prefix - ref).detach().abs().max().item()}

    def compare(key, first, second):
        def gradient(value):
            parts = torch.autograd.grad(value, params, retain_graph=True)
            return torch.cat([part.reshape(-1) for part in parts])

        torch.testing.assert_close(first, second, atol=2e-6, rtol=2e-5)
        g1, g2 = gradient(first), gradient(second)
        torch.testing.assert_close(g1, g2, atol=2e-6, rtol=2e-5)
        delta = g1 - g2
        errors[key + "_loss_abs"] = (first - second).detach().abs().item()
        errors[key + "_grad_max_abs"] = delta.abs().max().item()
        scale = torch.maximum(g1.norm(), g2.norm()).clamp_min(1e-12)
        errors[key + "_grad_rel_l2"] = (delta.norm() / scale).item()

    balanced = torch.zeros_like(reward)
    balanced[:, :2] = 1
    for left, right in (("A", "B"), ("C", "D")):
        compare(
            "k2_" + left + right, loss_for(left, lp, balanced), loss_for(right, lp, balanced)
        )

    centered = reward - reward.mean(-1, keepdim=True)
    coefficients = {
        "A": reward,
        "B": centered.clamp_min(0),
        "C": torch.where(reward == 1, 1.0, -k / (4 - k)),
        "D": centered,
    }
    coefficients["E"] = coefficients["F"] = coefficients["B"]
    for arm, coeff in coefficients.items():
        mask = torch.ones_like(lp)
        if arm == "E":
            mask[..., :2] = 0
        if arm == "F":
            mask[..., 4:6] = 0
        direct = -(lp * mask * coeff.unsqueeze(-1)).sum() / (7 * coeff.abs().sum())
        compare("direct_" + arm, loss_for(arm, lp, reward), direct)

    masked = lp.clone()
    masked[..., :2] = 0
    compare("D_prefix", loss_for("D", lp, reward), loss_for("D", masked, reward))
    pos = (reward - reward.mean(-1, keepdim=True)).clamp_min(0)
    for name, j in [("G", 0), ("H", 4)]:
        direct = -(lp[..., j : j + 2].sum(-1) * pos).sum() / (7 * pos.sum())
        compare(
            "addback_" + name, loss_for(name, lp, reward), loss_for("D", lp, reward) + direct
        )
    return errors
