import json

import pytest

from termworld import sim
from termworld.config import PRESETS, SEEN_FIRST, HELD_FIRST
from termworld.generate import generate_dataset
from termworld.state import validate_state
from termworld.stats import check, split_stats
from termworld.views import iter_transitions, trajectory_view, transition_example, read_jsonl


@pytest.fixture(scope="module", params=["pilot", "full"])
def ds(request):
    return request.param, generate_dataset(request.param, 200, seed=3)


def test_split_sizes(ds):
    _, d = ds
    assert {k: len(v) for k, v in d.items()} == {
        "train": 160, "val": 20, "test_iid": 20, "test_heldout": 20, "test_long": 10}


def test_replay_reproduces_recorded_data_and_caps(ds):
    preset_name, d = ds
    caps = PRESETS[preset_name].caps
    for rows in d.values():
        for t in rows:
            state = t["init"]
            validate_state(state, caps)
            for s in t["steps"]:
                out, new = sim.step(state, s["cmd"], caps)
                assert out == s["out"] and new == s["state"]
                assert sim.classify(state, s["cmd"]) == s["kind"]
                state = new


def test_lengths(ds):
    preset_name, d = ds
    p = PRESETS[preset_name]
    for split, rows in d.items():
        lo, hi = (p.long_min_len, p.long_max_len) if split == "test_long" else (p.min_len, p.max_len)
        assert all(lo <= len(t["steps"]) <= hi for t in rows)


def test_deterministic(ds):
    preset_name, d = ds
    d2 = generate_dataset(preset_name, 200, seed=3)
    assert json.dumps(d, sort_keys=True) == json.dumps(d2, sort_keys=True)
    d3 = generate_dataset(preset_name, 200, seed=4)
    assert json.dumps(d, sort_keys=True) != json.dumps(d3, sort_keys=True)


def _vocab_of(rows):
    names, words, exts = set(), set(), set()
    for t in rows:
        for st in [t["init"]] + [s["state"] for s in t["steps"]]:
            for n, c in st["files"].items():
                names.add(n)
                if "." in n:
                    exts.add(n.rsplit(".", 1)[1])
                words.update(c.split())
        for s in t["steps"]:
            words.update(w for w in s["cmd"].split()[1:] if w not in (">", ">>"))
    return names, words, exts


def test_no_duplicate_trajectories_and_vocab_disjoint(ds):
    _, d = ds
    keys = [json.dumps([t["init"], [s["cmd"] for s in t["steps"]]], sort_keys=True)
            for rows in d.values() for t in rows]
    assert len(keys) == len(set(keys))
    seen_rows = d["train"] + d["val"] + d["test_iid"]
    held_rows = d["test_heldout"]
    sn, sw, se = _vocab_of(seen_rows)
    hn, hw, he = _vocab_of(held_rows)
    assert sn.isdisjoint(hn) and se.isdisjoint(he)
    # words in commands include file names; compare content words only via first-char partition
    assert all(w[0] in HELD_FIRST for w in hw if w not in hn)
    assert all(w[0] in SEEN_FIRST for w in sw if w not in sn)
    # long-set held-out-pool trajectories also never use seen vocab
    long_held = [t for t in d["test_long"] if t["pool"] == "heldout"]
    ln, lw, le = _vocab_of(long_held)
    assert ln.isdisjoint(sn) and le.isdisjoint(se)


def test_coverage_and_dependency(ds, tmp_path):
    from termworld.generate import write_dataset
    preset_name, d = ds
    write_dataset(d, tmp_path, preset_name, 200, 3)
    stats = split_stats(tmp_path / "train.jsonl")
    assert stats["dependency_rate"] > 0.5
    assert check(stats) == [], check(stats)


def test_views(ds, tmp_path):
    from termworld.generate import write_dataset
    preset_name, d = ds
    write_dataset(d, tmp_path, preset_name, 200, 3)
    t = next(read_jsonl(tmp_path / "train.jsonl"))
    ts = list(iter_transitions(t))
    assert len(ts) == len(t["steps"])
    assert ts[0]["state_before"] == t["init"]
    assert ts[1]["state_before"] == t["steps"][0]["state"]
    prompt, target = transition_example(ts[0])
    assert prompt[0] == "<bos>" and target[-1] == "<E>"
    v = trajectory_view(t)
    assert len(v["cmds"]) == len(v["outs"]) == len(v["probe"]) == len(t["steps"])
