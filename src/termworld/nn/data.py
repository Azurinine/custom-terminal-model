"""Trajectory dataset and padded-batch collation for the GRU world model.

Index convention: probes have T+1 entries per trajectory; index 0 is the initial
state, index t+1 is the state after step t. Teacher-forcing inputs are the
targets shifted right with <bos> in front.
"""
from __future__ import annotations

import torch
from torch.utils.data import Dataset

from .. import serialize as ser
from .. import vocab
from ..sim import KINDS
from ..views import read_jsonl

KIND2ID = {k: i for i, k in enumerate(KINDS)}
PAD, BOS = vocab.PAD, vocab.BOS


def encode_traj(t: dict) -> dict:
    states = [t["init"]] + [s["state"] for s in t["steps"]]
    return {
        "id": t["id"],
        "cmds": [vocab.encode(ser.gru_command_tokens(s["cmd"])) for s in t["steps"]],
        "outs": [vocab.encode(ser.gru_output_tokens(s["out"])) for s in t["steps"]],
        "probes": [vocab.encode(ser.state_tokens(st) + ["<E>"]) for st in states],
        "kinds": [KIND2ID[s["kind"]] for s in t["steps"]],
    }


class TrajDataset(Dataset):
    def __init__(self, path, limit: int | None = None):
        self.items = []
        for i, t in enumerate(read_jsonl(path)):
            if limit is not None and i >= limit:
                break
            self.items.append(encode_traj(t))
        self.max_out_len = max(len(o) for it in self.items for o in it["outs"])
        self.max_probe_len = max(len(p) for it in self.items for p in it["probes"])

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int) -> dict:
        return self.items[i]


class Collator:
    """Pads trajectories into tensors. `max_steps` truncates (length curriculum)."""

    def __init__(self, max_steps: int | None = None):
        self.max_steps = max_steps

    def __call__(self, items: list[dict]) -> dict:
        cap = self.max_steps or 10**9
        n = [min(len(it["cmds"]), cap) for it in items]
        B, T = len(items), max(n)
        Lc = max(len(c) for it, k in zip(items, n) for c in it["cmds"][:k])
        Lo = max(len(c) for it, k in zip(items, n) for c in it["outs"][:k])
        Lp = max(len(c) for it, k in zip(items, n) for c in it["probes"][: k + 1])
        z = lambda *shape: torch.zeros(*shape, dtype=torch.long)  # noqa: E731
        cmd, out_tgt, out_in = z(B, T, Lc), z(B, T, Lo), z(B, T, Lo)
        probe_tgt, probe_in = z(B, T + 1, Lp), z(B, T + 1, Lp)
        kind = z(B, T)
        step_mask = torch.zeros(B, T, dtype=torch.bool)
        probe_mask = torch.zeros(B, T + 1, dtype=torch.bool)
        for b, (it, k) in enumerate(zip(items, n)):
            for t in range(k):
                c, o = it["cmds"][t], it["outs"][t]
                cmd[b, t, : len(c)] = torch.tensor(c)
                out_tgt[b, t, : len(o)] = torch.tensor(o)
                out_in[b, t, : len(o)] = torch.tensor([BOS] + o[:-1])
                kind[b, t] = it["kinds"][t]
                step_mask[b, t] = True
            for t in range(k + 1):
                p = it["probes"][t]
                probe_tgt[b, t, : len(p)] = torch.tensor(p)
                probe_in[b, t, : len(p)] = torch.tensor([BOS] + p[:-1])
                probe_mask[b, t] = True
        return {"cmd": cmd, "out_tgt": out_tgt, "out_in": out_in, "probe_tgt": probe_tgt,
                "probe_in": probe_in, "kind": kind, "step_mask": step_mask,
                "probe_mask": probe_mask}


def to_device(batch: dict, device) -> dict:
    return {k: v.to(device) for k, v in batch.items()}
