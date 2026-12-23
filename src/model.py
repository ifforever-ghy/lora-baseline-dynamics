"""Character-level decoder and explicit query/value low-rank adapters."""

import json
import math
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import torch
from torch import nn
from torch.nn import functional as F

from .dataset import VOCAB


class AdaptableLinear(nn.Linear):
    def attach(self, rank=8, alpha=16):
        if hasattr(self, "A"):
            raise RuntimeError("An adapter already exists.")
        self.scale = alpha / rank
        self.A = nn.Parameter(self.weight.new_empty(rank, self.in_features))
        self.B = nn.Parameter(self.weight.new_zeros(self.out_features, rank))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))

    def delta(self):
        return (self.B @ self.A) * self.scale

    def forward(self, x):
        # Merge into a temporary matrix to avoid materializing a second activation.
        weight = self.weight + self.delta() if hasattr(self, "A") else self.weight
        return F.linear(x, weight, self.bias)


class DecoderBlock(nn.Module):
    def __init__(self, width=128, heads=4):
        super().__init__()
        self.heads = heads
        self.norm1, self.norm2 = nn.LayerNorm(width), nn.LayerNorm(width)
        self.q, self.v = AdaptableLinear(width, width), AdaptableLinear(width, width)
        self.k, self.out = nn.Linear(width, width), nn.Linear(width, width)
        self.ff = nn.Sequential(
            nn.Linear(width, width * 4), nn.GELU(), nn.Linear(width * 4, width)
        )

    def forward(self, x):
        b, t, w = x.shape
        z = self.norm1(x)
        q, k, v = [
            layer(z).view(b, t, self.heads, w // self.heads).transpose(1, 2)
            for layer in (self.q, self.k, self.v)
        ]
        attn = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.out(attn.transpose(1, 2).reshape(b, t, w))
        return x + self.ff(self.norm2(x))


class Decoder(nn.Module):
    def __init__(self, vocab=12, width=128, depth=4):
        super().__init__()
        self.emb = nn.Embedding(vocab, width)
        self.pos = nn.Parameter(torch.randn(1, 32, width) * 0.4)
        self.blocks = nn.ModuleList(DecoderBlock(width) for _ in range(depth))
        self.readout = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, vocab))

    def forward(self, seq):
        x = self.emb(seq) + self.pos[:, : seq.size(1)]
        for block in self.blocks:
            x = block(x)
        return self.readout(x)

    def adapt(self):
        """Freeze the base decoder. Attach rank-eight updates to each Q and V."""
        self.requires_grad_(False)
        for block in self.blocks:
            block.q.attach()
            block.v.attach()
        assert (
            sum(p.numel() for p in self.parameters() if p.requires_grad)
            == 4 * self.emb.embedding_dim * len(self.blocks) * 8
        )
        return self

    def lora_deltas(self):
        return {
            f"{i}.{name}": getattr(block, name).delta()
            for i, block in enumerate(self.blocks)
            for name in ("q", "v")
        }


def answer_logits(model, seq):
    """Align seven output logits to each seven-character response.

    Teacher forcing starts at the '=' token, which predicts the first digit.
    """
    flat = seq.reshape(-1, 14)
    return model(flat[:, :-1])[:, 6:, :].reshape(*seq.shape[:-1], 7, -1)


def token_logps(model, seq):
    logits = answer_logits(model, seq)
    return logits.log_softmax(-1).gather(-1, seq[..., 7:, None]).squeeze(-1)


def load_model(path, seed, arm="SFT", lr=5e-4, device="cpu"):
    """Load a base and optional matching adapter without extracting or running ZIP code.

    Accept a single seed ZIP, a directory of seed ZIPs or the parent of the
    per-seed directories written by scripts/train.py.
    """
    path = Path(path)
    seed = int(seed)
    if arm not in {"SFT", *"ABCDEFGH"}:
        raise ValueError(f"Unknown objective {arm!r}")
    if path.is_dir() and not (path / str(seed) / "spec.json").exists():
        files = list(path.glob(f"LoRA*_seed_{seed}.zip"))
        if len(files) != 1:
            raise FileNotFoundError(f"Expected one archive for seed {seed} in {path}")
        path = files[0]

    def read_model(read):
        spec = json.loads(read("spec.json"))
        cfg = spec["config"]
        if spec["seed"] != seed or cfg["rank"] != 8 or cfg["alpha"] != 16:
            raise ValueError("Seed or adapter configuration does not match")

        def tensors(filename):
            return torch.load(BytesIO(read(filename)), map_location="cpu", weights_only=True)

        net = Decoder(width=cfg["width"], depth=cfg["depth"])
        state = tensors("best.pt")["model"]
        net.load_state_dict(state, strict=True)
        if arm != "SFT":
            branch = f"{arm}_{lr:.0e}"
            record = json.loads(read(f"{branch}/done.json"))
            if (record["seed"], record["arm"], record["lr"]) != (seed, arm, lr):
                raise ValueError("Adapter metadata does not match the requested condition")
            net.adapt()
            update = tensors(f"{branch}/adapter_{record['step']}.pt")
            if set(update) != {k for k, p in net.named_parameters() if p.requires_grad}:
                raise ValueError("Missing or unexpected adapter tensors")
            net.load_state_dict({**state, **update}, strict=True)
        if any(not t.isfinite().all() for t in net.parameters()):
            raise ValueError("Nonfinite checkpoint")
        return net.eval().to(device)

    if path.is_dir():
        return read_model(lambda name: (path / str(seed) / name).read_bytes())
    with ZipFile(path) as z:
        return read_model(lambda name: z.read(f"{seed}/{name}"))


@torch.inference_mode()
def predict(model, prompt):
    """Generate exactly seven characters, greedily and without candidate constraints."""
    if len(prompt) != 7 or prompt[-1] != "=" or not all(c in VOCAB[:10] for c in prompt[:6]):
        raise ValueError("Expected six decimal digits followed by '=' (e.g. 904841=)")
    seq = torch.tensor(
        [[VOCAB.index(c) for c in prompt]], device=next(model.parameters()).device
    )
    for _ in range(7):
        token = model(seq)[:, -1].argmax(-1, keepdim=True)
        seq = torch.cat((seq, token), dim=1)
    return "".join(VOCAB[i] for i in seq[0, 7:].tolist())
