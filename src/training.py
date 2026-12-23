"""Run the paired SFT and LoRA experiments, with resumable optimizer checkpoints."""

import copy
import json
import math
import os
import platform
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .dataset import TEST_SEED, VOCAB, group_schedule, make_data, make_replication
from .metrics import check_spectrum, spectrum
from .model import Decoder, answer_logits, load_model, token_logps
from .objectives import check_losses, loss_for

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def config(phase):
    """Read the phase-specific roster and hashes of the fixed input sequences."""
    if phase not in ("exploratory", "replication", "smoke"):
        raise ValueError(f"Unexpected phase {phase}")
    cfg = json.loads((CONFIGS / f"{phase}.json").read_text())
    if (cfg["rank"], cfg["alpha"], cfg["lambda_addback"]) != (8, 16, 1.0):
        raise ValueError("This implementation fixes rank=8, alpha=16 and restoration weight=1")
    if phase == "replication" and cfg["test_seed"] != TEST_SEED:
        raise ValueError("Replication holdout seed changed")
    return cfg


def conditions(cfg):
    """List exactly the runs assigned to one base in the specified phase."""
    groups = cfg["arms_by_rate"] if "arms_by_rate" in cfg else [cfg["arms"]]
    return [(arm, lr) for lr, arms in zip(cfg["lr"], groups, strict=True) for arm in arms]


def configure(device):
    """Use the same deterministic FP32 attention path as the Colab study."""
    if not __debug__:
        raise RuntimeError("Enable Python assertions for experiment checks")
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("No CUDA device. Select a GPU runtime or pass --device cpu.")
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        if hasattr(torch.backends.cuda, "enable_cudnn_sdp"):
            torch.backends.cuda.enable_cudnn_sdp(False)
        torch.backends.cuda.enable_math_sdp(True)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)


def start_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_float32_matmul_precision("highest")
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True, warn_only=False)


def sync_clock(device):
    if device.type == "cuda":
        torch.cuda.synchronize()
    return time.perf_counter()


def atomic(obj, path):
    tmp = path.with_suffix(".tmp")
    if path.suffix == ".pt":
        torch.save(obj, tmp)
    else:
        tmp.write_text(json.dumps(obj, indent=2, allow_nan=False))
    os.replace(tmp, path)


def read_pt(path, device):
    return torch.load(path, map_location=device, weights_only=True)


@torch.no_grad()
def val_nll(model, val):
    seq, reward = val
    gold = seq[reward.bool()]
    return -float(torch.cat([token_logps(model, b) for b in gold.split(256)]).mean())


def train_base(folder, cfg, device, seed, splits):
    """Precompute the SFT draws and select the best base strictly by validation loss."""
    start_seed(seed)
    path = folder / "sft.pt"
    best = folder / "best.pt"
    model = Decoder(width=cfg["width"], depth=cfg["depth"]).to(device)
    opt = torch.optim.AdamW(
        model.parameters(), lr=cfg["sft_lr"], weight_decay=0.01, foreach=True
    )
    seq = splits["sft"][0]
    rng = np.random.default_rng(seed + 1010)
    dims = (cfg["sft_steps"], cfg["sft_batch"])
    ix = torch.as_tensor(rng.integers(len(seq), size=dims), device=device)
    iy = torch.as_tensor(rng.integers(3, size=dims), device=device)
    last, history, seconds = 0, [], 0.0
    if path.exists():
        state = read_pt(path, device)
        last, history, seconds = state["step"], state["history"], state["seconds"]
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
    start = sync_clock(device)
    for step in range(last + 1, cfg["sft_steps"] + 1):
        opt.zero_grad(set_to_none=True)
        batch = seq[ix[step - 1], iy[step - 1]]
        value = -token_logps(model, batch).mean()
        value.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        if step % cfg["sft_eval"] == 0 or step == cfg["sft_steps"]:
            secs = seconds + sync_clock(device) - start
            valid = val_nll(model, splits["val"])
            if not math.isfinite(valid):
                raise FloatingPointError("Nonfinite validation loss")
            if valid < min([h["val_nll"] for h in history], default=float("inf")):
                atomic(dict(step=step, model=model.state_dict(), val_nll=valid), best)
            history.append(
                dict(
                    seed=seed,
                    step=step,
                    train_loss=float(value.detach()),
                    val_nll=valid,
                    seconds=secs,
                )
            )
            atomic(
                dict(
                    step=step,
                    history=history,
                    seconds=secs,
                    model=model.state_dict(),
                    opt=opt.state_dict(),
                ),
                path,
            )
            atomic(history, folder / "sft_history.json")
            print(f"seed {seed}, SFT {step}, val NLL {valid:.4f}, {secs:.1f}s", flush=True)
    # Restore the history if interrupted between saving the optimizer and the JSON.
    if (
        not (folder / "sft_history.json").is_file()
        or json.loads((folder / "sft_history.json").read_text()) != history
    ):
        atomic(history, folder / "sft_history.json")
    chosen = read_pt(best, device)
    if chosen["step"] != min(history, key=lambda v: v["val_nll"])["step"]:
        raise RuntimeError("Inconsistent SFT checkpoint and validation history")
    model.load_state_dict(chosen["model"])
    return model, chosen["step"]


@torch.no_grad()
def greedy_stats(model, seq):
    """Decode from the prompt and check formatting, the interval and the target sum."""
    x = seq[:, 0, :7]
    for _ in range(7):
        x = torch.cat((x, model(x)[:, -1].argmax(-1, keepdim=True)), 1)
    z = x.detach().cpu().numpy()
    mul = np.array([100, 10, 1])
    a = z[:, 11:] @ mul
    b = z[:, 7:10] @ mul
    low = z[:, 3:6] @ mul
    target = z[:, :3] @ mul
    fmt = (z[:, 7:10] < 10).all(1) & (z[:, 10] == 10) & (z[:, 11:] < 10).all(1)
    interval = fmt & (a >= low) & (a <= low + 2)
    hit = interval & (a + b == target)
    return z, fmt, interval, hit


@torch.no_grad()
def evaluate(model, held, init_log=None):
    """Evaluate free decoding plus teacher-forced log scores for all nine candidates."""
    seq, r = held
    cols = []
    for chunk in seq.split(64):
        cols.append(answer_logits(model, chunk).log_softmax(-1))
    prob = torch.cat(cols)
    scores = prob.gather(-1, seq[..., 7:, None]).squeeze(-1).mean(-1)
    pos = ((scores * r).sum(1) / 3).cpu().numpy()
    neg = ((scores * (1 - r)).sum(1) / 6).cpu().numpy()
    kl = 0.0 if init_log is None else float((init_log.exp() * (init_log - prob)).sum(-1).mean())
    z, fmt, rng, hit = [
        np.concatenate(v) for v in zip(*[greedy_stats(model, b) for b in seq.split(256)])
    ]
    if not np.isfinite(kl) or not torch.isfinite(scores).all():
        raise ValueError("Nonfinite output")
    example = []
    for i, row in enumerate(z):
        text = "".join(VOCAB[t] for t in row)
        example.append(
            dict(
                prompt=text[:7],
                response=text[7:],
                correct=int(hit[i]),
                outcome=(
                    "valid"
                    if hit[i]
                    else "format"
                    if not fmt[i]
                    else "range"
                    if not rng[i]
                    else "sum"
                ),
                pos_lp=float(pos[i]),
                neg_lp=float(neg[i]),
            )
        )
    agg = dict(
        accuracy=float(hit.mean()),
        format_rate=float(fmt.mean()),
        range_rate=float(rng.mean()),
        pos_lp=float(pos.mean()),
        neg_lp=float(neg.mean()),
        margin=float((pos - neg).mean()),
        kl=kl,
    )
    return agg, example, prob


def init_lora(base, seed):
    # Generate on CPU, even when using CUDA, to make initialization reproducible.
    start_seed(seed + 10000)
    return copy.deepcopy(base).cpu().adapt().to(next(base.parameters()).device)


def verify_run(base, seed, splits, cfg):
    """Run direct algebra checks and a throwaway five-step adaptation."""
    check = {"svd": check_spectrum()}
    seq, r = splits["adapt"]
    ids = group_schedule(r, 6, 8, seed)
    x, y = seq[ids[0]], r[ids[0]]
    model = init_lora(base, seed)
    params = [p for p in model.parameters() if p.requires_grad]
    check["trainable"] = sum(p.numel() for p in params)
    check["frozen"] = sum(p.numel() for p in model.parameters() if not p.requires_grad)
    with torch.no_grad():
        logits = answer_logits(model, x)
        torch.testing.assert_close(logits, answer_logits(base, x))
        # The first answer logit must coincide with the last prompt logit.
        pred = model(x[:, :, :7].reshape(-1, 7))[:, -1]
        torch.testing.assert_close(pred, logits[:, :, 0].reshape(-1, 12), atol=4e-5, rtol=5e-5)
    check["init"] = check_losses(model, x, y, token_logps)
    opt = torch.optim.Adam(params, lr=max(cfg["lr"]))
    for i in range(5):
        opt.zero_grad(set_to_none=True)
        loss_for("D", token_logps(model, seq[ids[i]]), r[ids[i]]).backward()
        if i == 0:
            check["A_first_grad"] = max(
                float(p.grad.abs().max())
                for n, p in model.named_parameters()
                if n.endswith(".A")
            )
            check["B_first_grad"] = max(
                float(p.grad.abs().max())
                for n, p in model.named_parameters()
                if n.endswith(".B")
            )
            assert check["A_first_grad"] == 0 and check["B_first_grad"] > 0
        torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        opt.step()
    assert all(
        torch.equal(p, base.get_parameter(n))
        for n, p in model.named_parameters()
        if not p.requires_grad
    )
    check["step5"] = check_losses(model, x, y, token_logps)
    return check


def train_arm(folder, cfg, device, seed, splits, base, initial_logits, schedule, arm, lr):
    """Start a paired branch or resume it with the original step-five SVD reference."""
    path = folder / f"{arm}_{lr:.0e}"
    path.mkdir(exist_ok=True)
    done = path / "done.json"
    if done.exists():
        if not (path / f"adapter_{cfg['steps']}.pt").is_file():
            raise FileNotFoundError(f"Missing adapter in {path}")
        return
    model = init_lora(base, seed)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.Adam(params, lr=lr, foreach=True)
    seq, r = splits["adapt"]
    meta = dict(seed=seed, arm=arm, lr=lr)
    hist, geom, ref, last, prior = [], [], None, 0, 0.0
    resume = path / "resume.pt"
    if resume.exists():
        state = read_pt(resume, device)
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        hist, geom, ref, last, prior = [
            state[key] for key in ("hist", "geom", "ref", "step", "secs")
        ]
    start = sync_clock(device)
    for step in range(last + 1, cfg["steps"] + 1):
        idx = schedule[step - 1]
        opt.zero_grad(set_to_none=True)
        lp = token_logps(model, seq[idx])
        val = loss_for(arm, lp, r[idx])
        val.backward()
        gn = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        opt.step()
        hist.append(
            dict(
                **meta,
                step=step,
                loss=float(val.detach()),
                grad_norm=float(gn),
                prefix_nll=-float(lp[:, :, :2].detach().mean()),
            )
        )
        if step in {5, 10, 25, 50, 100, 150, cfg["steps"]}:
            rows, bases = spectrum(model, ref)
            if step == 5:
                ref = bases
            geom.extend([dict(**meta, step=step, **row) for row in rows])
            if step in {5, 25, 100, cfg["steps"]}:
                atomic(
                    {
                        n: p.detach().cpu()
                        for n, p in model.named_parameters()
                        if p.requires_grad
                    },
                    path / f"adapter_{step}.pt",
                )
            if step >= 25:
                secs = prior + sync_clock(device) - start
                atomic(
                    dict(
                        hist=hist,
                        geom=geom,
                        ref=ref,
                        step=step,
                        secs=secs,
                        model=model.state_dict(),
                        opt=opt.state_dict(),
                    ),
                    resume,
                )
    train_time = prior + sync_clock(device) - start
    stats, examples, _ = evaluate(model, splits[cfg["eval_split"]], initial_logits)
    stats.update(
        **meta,
        step=cfg["steps"],
        split=cfg["eval_split"],
        clip_rate=sum(v["grad_norm"] > 1.0 for v in hist) / len(hist),
        seconds=train_time,
    )
    pd.DataFrame(examples).to_csv(path / "predictions.csv", index=False)
    pd.DataFrame(hist).to_csv(path / "train.csv", index=False)
    atomic(geom, path / "geometry.json")
    atomic(stats, done)
    print(
        f"seed {seed} {arm} {lr:g} {train_time:.1f}s | {stats['split']} evaluated", flush=True
    )


@torch.inference_mode()
def verify_saved_models(root, seed, cfg, device, held):
    """Reload every completed model and sum probabilities of the legal answer strings."""
    folder = root / str(seed)
    seq, reward = held
    rows = []
    for arm, lr in [("SFT", cfg["sft_lr"])] + conditions(cfg):
        metadata = (
            folder / "base.json" if arm == "SFT" else folder / f"{arm}_{lr:.0e}" / "done.json"
        )
        if not metadata.is_file():
            continue
        info = json.loads(metadata.read_text())
        model = load_model(root, seed, arm, lr, device)
        logp = torch.cat([token_logps(model, b) for b in seq.split(64)]).double()
        for key, mask in [("pos_lp", reward == 1), ("neg_lp", reward == 0)]:
            if abs(logp[mask].mean().item() - info[key]) > 1e-5:
                raise RuntimeError(f"Reload check failed for seed {seed}, {arm} at {lr}")
        mass = logp.sum(-1).exp()
        good = (mass * reward).sum(1)
        near = (mass * (1 - reward)).sum(1)
        other = 1 - good - near
        assert other.min() > -1e-5
        rows.append(
            dict(
                seed=seed,
                arm=arm,
                lr=lr,
                split=info["split"],
                valid_mass=good.mean().item(),
                near_miss_mass=near.mean().item(),
                outside_mass=other.mean().item(),
                greedy_accuracy=info["accuracy"],
                margin=info["margin"],
                mean_legal_nll=-info["pos_lp"],
            )
        )
    pd.DataFrame(rows).to_csv(folder / "probability_mass.csv", index=False)
    return rows


def run_seed(root, cfg, device, seed, selected=None):
    """Train one SFT base and a subset of its paired adapters.

    Identical configuration and runtime metadata are required for resumption.
    Each output path belongs to one writer. Branch filters do not change the
    configuration, so a later call can finish the same seed's other branches.
    """
    available = conditions(cfg)
    selected = available if selected is None else list(selected)
    if not selected or seed not in cfg["seeds"] or not set(selected) <= set(available):
        raise ValueError("No matching condition for this seed and phase")
    device = torch.device(device)
    configure(device)
    root = Path(root)
    folder = root / str(seed)
    folder.mkdir(parents=True, exist_ok=True)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    begin = sync_clock(device)
    generate = make_replication if cfg["phase"] == "replication" else make_data
    splits, meta = generate(cfg["data_seed"])
    for key, signature in cfg["sha256"].items():
        if meta[key]["sha256"] != signature:
            raise ValueError(f"Data hash mismatch in {key}")
    spec = dict(
        config=cfg,
        splits=meta,
        seed=seed,
        device=str(device),
        torch=str(torch.__version__),
        attention="math",
        deterministic=True,
        gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        python=platform.python_version(),
        threads=torch.get_num_threads(),
    )
    spec_path = folder / "spec.json"
    if spec_path.exists() and json.loads(spec_path.read_text()) != spec:
        raise ValueError("Configuration or environment changed. Use a new output directory.")
    if not spec_path.exists() and any(folder.iterdir()):
        raise FileExistsError(f"Unrecognized output directory {folder}")
    atomic(spec, spec_path)
    if cfg["mode"] == "smoke":
        # The preflight has no access to a test set during model evaluation.
        del splits["test"]
    else:
        atomic(dict(seq=splits["test"][0], labels=splits["test"][1]), folder / "test.pt")
    splits = {k: tuple(x.to(device) for x in pair) for k, pair in splits.items()}
    base, best_step = train_base(folder, cfg, device, seed, splits)
    atomic(verify_run(base, seed, splits, cfg), folder / "checks.json")
    held = splits[cfg["eval_split"]]
    stats, examples, initial = evaluate(base, held)
    atomic(
        dict(
            **stats,
            step=best_step,
            arm="SFT",
            seed=seed,
            lr=cfg["sft_lr"],
            split=cfg["eval_split"],
        ),
        folder / "base.json",
    )
    pd.DataFrame(examples).to_csv(folder / "base_predictions.csv", index=False)
    schedule = group_schedule(splits["adapt"][1], cfg["steps"], cfg["batch"], seed + 121)
    counts = splits["adapt"][1].sum(1)[schedule]
    assert torch.all((counts == 1).sum(1) == cfg["batch"] // 2)
    np.savetxt(folder / "schedule.csv", schedule.cpu().numpy(), delimiter=",", fmt="%d")
    for arm, lr in selected:
        train_arm(folder, cfg, device, seed, splits, base, initial, schedule, arm, lr)
    records = verify_saved_models(root, seed, cfg, device, held)
    if len(records) == len(available) + 1 and not (folder / "finished.json").exists():
        atomic(
            dict(
                wall_seconds=sync_clock(device) - begin,
                peak_cuda_bytes=torch.cuda.max_memory_allocated(device)
                if device.type == "cuda"
                else None,
            ),
            folder / "finished.json",
        )
    return records
