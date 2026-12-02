"""Coverage report: python -m termworld.stats data/pilot"""
from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

from . import sim
from .state import make_state
from .views import read_jsonl

MIN_KIND_FRACTION = 0.005
_EMPTY = make_state()


def depends_on_history(step: dict) -> bool:
    """True if the step's output (or resulting contents) depends on prior state."""
    if step["kind"] in ("touch_existing", "append_existing"):
        return True
    out_empty, _ = sim.step(_EMPTY, step["cmd"])
    return out_empty != step["out"]


def split_stats(path: Path) -> dict:
    kinds, lengths, dep, total = Counter(), Counter(), 0, 0
    n_traj = 0
    for t in read_jsonl(path):
        n_traj += 1
        lengths[len(t["steps"])] += 1
        for s in t["steps"]:
            kinds[s["kind"]] += 1
            total += 1
            dep += depends_on_history(s)
    return {"trajectories": n_traj, "steps": total, "kinds": kinds, "lengths": lengths,
            "dependency_rate": dep / total if total else 0.0}


def check(stats: dict) -> list[str]:
    problems = []
    for k in sim.KINDS:
        if stats["kinds"][k] < MIN_KIND_FRACTION * stats["steps"]:
            problems.append(f"under-represented kind: {k} ({stats['kinds'][k]}/{stats['steps']})")
    if stats["dependency_rate"] < 0.5:
        problems.append(f"dependency rate {stats['dependency_rate']:.2f} < 0.5")
    return problems


def main() -> None:
    root = Path(sys.argv[1])
    bad = False
    for path in sorted(root.glob("*.jsonl")):
        s = split_stats(path)
        print(f"== {path.stem}: {s['trajectories']} trajectories, {s['steps']} steps, "
              f"dependency rate {s['dependency_rate']:.2f}")
        for k in sim.KINDS:
            print(f"   {k:16s} {s['kinds'][k]:7d}  {s['kinds'][k] / max(1, s['steps']):6.1%}")
        ls = sorted(s["lengths"])
        print(f"   length min/max: {ls[0]}/{ls[-1]}")
        if path.stem == "train":
            probs = check(s)
            for p in probs:
                print("   PROBLEM:", p)
            bad |= bool(probs)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
