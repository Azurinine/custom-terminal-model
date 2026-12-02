"""Trajectory generator + CLI.

    python -m termworld.generate --preset pilot --n 2000 --seed 0 --out data/pilot

`--n` is the number of in-distribution trajectories (split 80/10/10 into
train/val/test_iid). Extra held-out-vocab (n/10) and long (n/20) sets are added.
"""
from __future__ import annotations

import argparse
import json
import random
import string
from pathlib import Path

from . import sim
from .config import KIND_WEIGHTS, POOLS, PRESETS, PUNCT, SPLIT_FRACTIONS, Pool, Preset
from .sim import SimError
from .state import CapError, make_state

_RAND_CHARS = string.ascii_lowercase + string.digits


# ---------- string / name / command sampling ----------

def _rand_string(rng: random.Random, pool: Pool, lo: int, hi: int) -> str:
    n = rng.randint(lo, hi)
    return rng.choice(pool.first_chars) + "".join(rng.choice(_RAND_CHARS) for _ in range(n - 1))


def rand_word(rng: random.Random, pool: Pool, preset: Preset) -> str:
    if rng.random() < preset.p_random_string:
        w = _rand_string(rng, pool, 2, preset.max_word_len)
    else:
        w = rng.choice([x for x in pool.words if len(x) <= preset.max_word_len])
    if rng.random() < 0.1 and len(w) < preset.max_word_len:
        w += rng.choice(PUNCT)
    return w


def rand_words(rng: random.Random, pool: Pool, preset: Preset) -> str:
    n = rng.randint(1, preset.max_words_per_echo)
    return " ".join(rand_word(rng, pool, preset) for _ in range(n))


def rand_name(rng: random.Random, pool: Pool, preset: Preset) -> str:
    ext = ("." + rng.choice(pool.exts)) if rng.random() < preset.p_extension else ""
    room = preset.caps.max_name - len(ext)
    if rng.random() < preset.p_random_string:
        stem = _rand_string(rng, pool, 3, min(6, room))
    else:
        stem = rng.choice([x for x in pool.words if len(x) <= room])
    return stem + ext


def choose_file(rng, state, pool, preset, p_existing, *, must_be_new=False) -> str:
    files = list(state["files"])
    if files and not must_be_new and rng.random() < p_existing:
        return rng.choice(sorted(files))
    for _ in range(50):
        name = rand_name(rng, pool, preset)
        if not must_be_new or name not in state["files"]:
            return name
    raise RuntimeError("could not find a fresh file name")


def random_cmd(rng, state, pool, preset) -> str:
    kind = rng.choices(list(KIND_WEIGHTS), weights=list(KIND_WEIGHTS.values()))[0]
    pe = preset.p_existing_file
    if kind in ("pwd", "ls"):
        return kind
    if kind == "touch":
        return f"touch {choose_file(rng, state, pool, preset, 0.4)}"
    if kind == "cat":
        if not state["files"] or rng.random() < preset.p_missing_cat:
            return f"cat {choose_file(rng, state, pool, preset, 0, must_be_new=True)}"
        return f"cat {choose_file(rng, state, pool, preset, 1.0)}"
    if kind == "echo":
        return f"echo {rand_words(rng, pool, preset)}"
    sym = ">" if kind == "write" else ">>"
    return f"echo {rand_words(rng, pool, preset)} {sym} {choose_file(rng, state, pool, preset, pe)}"


def make_motif(rng, state, pool, preset) -> list[str]:
    """Short command patterns that guarantee state-dependent steps."""
    w = lambda: rand_words(rng, pool, preset)  # noqa: E731
    kind = rng.choice(["create_write_cat", "append_cat", "overwrite_cat",
                       "touch_existing_cat", "ls_after_create", "missing_cat"])
    if kind == "touch_existing_cat" and state["files"]:
        f = rng.choice(sorted(state["files"]))
        return [f"touch {f}", f"cat {f}"]
    if kind == "missing_cat":
        return [f"cat {choose_file(rng, state, pool, preset, 0, must_be_new=True)}"]
    f = choose_file(rng, state, pool, preset, 0.3)
    if kind == "append_cat":
        return [f"echo {w()} >> {f}", f"echo {w()} >> {f}", f"cat {f}"]
    if kind == "overwrite_cat":
        return [f"echo {w()} > {f}", f"echo {w()} > {f}", f"cat {f}"]
    if kind == "ls_after_create":
        return [f"touch {f}", "ls"]
    return [f"touch {f}", f"echo {w()} > {f}", f"cat {f}"]


def gen_init(rng, pool, preset) -> dict:
    caps = preset.caps
    if rng.random() >= preset.init_nonempty_prob:
        return make_state()
    files = {}
    for _ in range(rng.randint(1, min(3, caps.max_files))):
        name = rand_name(rng, pool, preset)
        lines = rng.randint(1, caps.max_lines)
        files[name] = "".join(rand_words(rng, pool, preset) + "\n" for _ in range(lines))
    state = make_state(files)
    try:
        from .state import validate_state
        validate_state(state, caps)
    except CapError:
        return make_state()
    return state


# ---------- trajectories ----------

def gen_trajectory(seed: int, preset: Preset, pool: Pool, length: int) -> dict:
    rng = random.Random(seed)
    init = gen_init(rng, pool, preset)
    state, steps, queue = init, [], []
    while len(steps) < length:
        chosen = None
        for _ in range(40):
            if not queue and rng.random() < preset.motif_prob:
                queue = make_motif(rng, state, pool, preset)
            from_queue = bool(queue)
            cand = queue.pop(0) if queue else random_cmd(rng, state, pool, preset)
            try:
                out, new = sim.step(state, cand, preset.caps)
            except (CapError, SimError):
                if from_queue:
                    queue = []
                continue
            chosen = (cand, out, new)
            break
        if chosen is None:
            chosen = ("pwd", *sim.step(state, "pwd", preset.caps))
        cmd, out, new = chosen
        steps.append({"cmd": cmd, "out": out, "kind": sim.classify(state, cmd), "state": new})
        state = new
    return {"seed": seed, "pool": pool.name, "preset": preset.name, "init": init, "steps": steps}


def dedup_key(traj: dict) -> str:
    return json.dumps([traj["init"], [s["cmd"] for s in traj["steps"]]], sort_keys=True)


def generate_dataset(preset_name: str, n: int, seed: int, out_dir: str | Path | None = None,
                     ) -> dict[str, list[dict]]:
    preset = PRESETS[preset_name]
    n_split = {k: int(n * v) for k, v in SPLIT_FRACTIONS.items()}
    n_split["train"] = n - n_split["val"] - n_split["test_iid"]
    plan = [(s, c, "seen", False) for s, c in n_split.items()]
    plan.append(("test_heldout", max(1, n // 10), "heldout", False))
    plan.append(("test_long", max(2, n // 20), "alternate", True))

    seen: set[str] = set()
    counter = 0
    datasets: dict[str, list[dict]] = {}
    for split, count, pool_mode, long in plan:
        rows: list[dict] = []
        attempts = 0
        while len(rows) < count:
            attempts += 1
            if attempts > count * 50 + 1000:
                raise RuntimeError(f"cannot fill split {split}: too many duplicates")
            counter += 1
            pool_name = pool_mode if pool_mode != "alternate" else ("seen", "heldout")[len(rows) % 2]
            lo, hi = (preset.long_min_len, preset.long_max_len) if long else (preset.min_len, preset.max_len)
            length = random.Random(seed * 1_000_003 + counter).randint(lo, hi)
            traj = gen_trajectory(seed * 1_000_003 + counter, preset, POOLS[pool_name], length)
            key = dedup_key(traj)
            if key in seen:
                continue
            seen.add(key)
            traj["id"] = f"{split}-{len(rows):06d}"
            traj["split"] = split
            rows.append(traj)
        datasets[split] = rows
    if out_dir is not None:
        write_dataset(datasets, out_dir, preset_name, n, seed)
    return datasets


def write_dataset(datasets, out_dir, preset_name, n, seed) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for split, rows in datasets.items():
        with open(out / f"{split}.jsonl", "w") as f:
            for t in rows:
                f.write(json.dumps(t, separators=(",", ":"), ensure_ascii=True) + "\n")
    meta = {"preset": preset_name, "n": n, "seed": seed,
            "counts": {s: len(r) for s, r in datasets.items()},
            "transitions": {s: sum(len(t["steps"]) for t in r) for s, r in datasets.items()}}
    (out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--preset", choices=sorted(PRESETS), default="pilot")
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    ds = generate_dataset(a.preset, a.n, a.seed, a.out)
    for s, r in ds.items():
        print(f"{s:13s} {len(r):6d} trajectories {sum(len(t['steps']) for t in r):8d} transitions")


if __name__ == "__main__":
    main()
