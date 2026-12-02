"""Non-neural baselines: predict empty output and an unchanged state at every step.

    python -m termworld.baselines data/pilot
"""
from __future__ import annotations

import sys
from collections import defaultdict
from pathlib import Path

from .sim import KINDS
from .views import read_jsonl, iter_transitions


def nothing_changes(path) -> dict:
    out_hit, st_hit, n = 0, 0, 0
    by_kind = defaultdict(lambda: [0, 0])
    for traj in read_jsonl(path):
        for t in iter_transitions(traj):
            hit = t["out"] == ""
            out_hit += hit
            st_hit += t["state_before"] == t["state_after"]
            n += 1
            by_kind[t["kind"]][0] += hit
            by_kind[t["kind"]][1] += 1
    return {"out_em": out_hit / n, "state_em": st_hit / n, "n_steps": n,
            "out_em_by_kind": {k: by_kind[k][0] / by_kind[k][1] for k in KINDS if by_kind[k][1]}}


if __name__ == "__main__":
    root = Path(sys.argv[1])
    for p in sorted(root.glob("*.jsonl")):
        r = nothing_changes(p)
        print(f"{p.stem:14s} out_em={r['out_em']:.3f} state_em={r['state_em']:.3f} steps={r['n_steps']}")
