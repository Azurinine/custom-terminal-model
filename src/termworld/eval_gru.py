"""Free-running evaluation of the GRU world model."""
from __future__ import annotations

from collections import defaultdict

import torch
from torch.utils.data import DataLoader

from . import metrics
from .nn.data import Collator, TrajDataset, to_device
from .sim import KINDS


@torch.no_grad()
def evaluate(model, ds: TrajDataset, device, batch_size: int = 64, max_batches: int | None = None):
    """Output/state exact match, overall and by kind and by step index.

    The state probe is evaluated at every step; step 0 is the initial state.
    """
    model.eval()
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, collate_fn=Collator())
    out_hits, st_hits, sims = [], [], []
    kinds, steps = [], []
    for bi, batch in enumerate(loader):
        if max_batches is not None and bi >= max_batches:
            break
        batch = to_device(batch, device)
        r = model.rollout(batch, max_out=ds.max_out_len + 4, max_probe=ds.max_probe_len + 4)
        v, pv = r["valid"], r["pvalid"]
        out_tgt = batch["out_tgt"][v]
        out_hits.append(metrics.exact_match(r["out"], out_tgt).cpu())
        sims.append(metrics.char_similarity(r["out"], out_tgt).cpu())
        kinds.append(batch["kind"][v].cpu())
        steps.append(v[1].cpu())
        st_hits.append(metrics.exact_match(r["probe"], batch["probe_tgt"][pv]).cpu())
    out_hits, st_hits = torch.cat(out_hits).float(), torch.cat(st_hits).float()
    kinds, steps, sims = torch.cat(kinds), torch.cat(steps), torch.cat(sims)
    res = {"out_em": out_hits.mean().item(), "state_em": st_hits.mean().item(),
           "out_sim": sims.mean().item(), "n_steps": int(out_hits.numel())}
    by_kind = {}
    for i, k in enumerate(KINDS):
        m = kinds == i
        if m.any():
            by_kind[k] = out_hits[m].mean().item()
    res["out_em_by_kind"] = by_kind
    by_step = defaultdict(list)
    for s, h in zip(steps.tolist(), out_hits.tolist()):
        by_step[s].append(h)
    res["out_em_by_step"] = {s: sum(h) / len(h) for s, h in sorted(by_step.items())}
    return res
