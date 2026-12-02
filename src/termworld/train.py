"""Train the GRU world model.

    python -m termworld.train --data data/pilot --size S --run pilot_S --epochs 60
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from dataclasses import asdict
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from .eval_gru import evaluate
from .nn.data import Collator, TrajDataset, to_device
from .nn.gru_wm import GruWM, make_config


def pick_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def lr_at(step: int, total: int, peak: float, warmup: int) -> float:
    if step < warmup:
        return peak * (step + 1) / warmup
    p = (step - warmup) / max(1, total - warmup)
    return peak * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * p)))


def build_optimizer(model, lr: float, wd: float):
    decay, no_decay = [], []
    for n, p in model.named_parameters():
        (no_decay if p.ndim < 2 or "emb" in n or "slot_pos" in n else decay).append(p)
    return torch.optim.AdamW([{"params": decay, "weight_decay": wd},
                              {"params": no_decay, "weight_decay": 0.0}], lr=lr)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/pilot")
    ap.add_argument("--size", default="S", choices=["S", "M", "L"])
    ap.add_argument("--run", default="run")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--lam", type=float, default=1.0, help="probe loss weight")
    ap.add_argument("--mu", type=float, default=0.1, help="kind loss weight")
    ap.add_argument("--detach_probe", action="store_true")
    ap.add_argument("--probe_max_items", type=int, default=None)
    ap.add_argument("--curriculum_start", type=int, default=5)
    ap.add_argument("--curriculum_frac", type=float, default=0.3)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--overfit_n", type=int, default=None, help="train+val on first N trajectories")
    ap.add_argument("--val_batches", type=int, default=None)
    ap.add_argument("--eval_every", type=int, default=5)
    a = ap.parse_args(argv)

    random.seed(a.seed); torch.manual_seed(a.seed)
    device = pick_device(a.device)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    data = Path(a.data)
    train_ds = TrajDataset(data / "train.jsonl", limit=a.overfit_n)
    val_ds = train_ds if a.overfit_n else TrajDataset(data / "val.jsonl")
    cfg = make_config(a.size, dropout=a.dropout)
    model = GruWM(cfg).to(device)
    run_dir = Path("runs") / a.run
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps({"args": vars(a), "model": asdict(cfg),
                                                     "params": model.n_params()}, indent=2))
    print(f"device={device} params={model.n_params():,} train={len(train_ds)} val={len(val_ds)}")

    collator = Collator()
    loader = DataLoader(train_ds, batch_size=a.bs, shuffle=True, collate_fn=collator)
    total = a.epochs * len(loader)
    opt = build_optimizer(model, a.lr, a.wd)
    log = open(run_dir / "metrics.jsonl", "a")
    best, step, t0 = -1.0, 0, time.time()
    for epoch in range(1, a.epochs + 1):
        model.train()
        agg: dict[str, float] = {}
        for batch in loader:
            frac = step / max(1, total * a.curriculum_frac)
            collator.max_steps = a.curriculum_start + round(10 * min(1.0, frac))
            for g in opt.param_groups:
                g["lr"] = lr_at(step, total, a.lr, a.warmup)
            batch = to_device(batch, device)
            loss, stats = model(batch, lam=a.lam, mu=a.mu, probe_max_items=a.probe_max_items,
                                detach_probe=a.detach_probe)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), a.clip)
            opt.step()
            step += 1
            for k, v in stats.items():
                agg[k] = agg.get(k, 0.0) + v
            agg["grad_norm"] = agg.get("grad_norm", 0.0) + float(gn)
        rec = {"epoch": epoch, "step": step, "lr": opt.param_groups[0]["lr"],
               "max_steps": collator.max_steps, "time": round(time.time() - t0, 1)}
        rec.update({k: v / len(loader) for k, v in agg.items()})
        if epoch % a.eval_every == 0 or epoch == a.epochs:
            ev = evaluate(model, val_ds, device, max_batches=a.val_batches)
            rec.update({"val_out_em": ev["out_em"], "val_state_em": ev["state_em"],
                        "val_out_sim": ev["out_sim"]})
            score = ev["out_em"] + ev["state_em"]
            if score > best:
                best = score
                torch.save({"model": model.state_dict(), "cfg": asdict(cfg), "epoch": epoch},
                           run_dir / "best.pt")
        log.write(json.dumps(rec) + "\n"); log.flush()
        print(" ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in rec.items()))
    torch.save({"model": model.state_dict(), "cfg": asdict(cfg), "epoch": a.epochs}, run_dir / "last.pt")


if __name__ == "__main__":
    main()
