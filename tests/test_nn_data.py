import torch

from termworld import serialize as ser
from termworld import vocab
from termworld.generate import generate_dataset, write_dataset
from termworld.nn.data import Collator, TrajDataset
from termworld.views import read_jsonl


def _make(tmp_path):
    d = generate_dataset("pilot", 40, seed=5)
    write_dataset(d, tmp_path, "pilot", 40, 5)
    return tmp_path / "train.jsonl"


def test_collate_roundtrip(tmp_path):
    path = _make(tmp_path)
    ds = TrajDataset(path)
    raw = list(read_jsonl(path))
    batch = Collator()([ds[0], ds[1], ds[2]])
    B, T = batch["step_mask"].shape
    assert B == 3 and batch["probe_mask"].shape == (3, T + 1)
    for b in range(3):
        t = raw[b]
        k = len(t["steps"])
        assert int(batch["step_mask"][b].sum()) == k
        for i, s in enumerate(t["steps"]):
            toks = vocab.decode([x for x in batch["out_tgt"][b, i].tolist() if x])
            assert ser.tokens_text(toks[:-1]) == s["out"] and toks[-1] == "<E>"
            cmd = vocab.decode([x for x in batch["cmd"][b, i].tolist() if x])
            assert cmd == ["<bos>", *s["cmd"], "<E>"]
        states = [t["init"]] + [s["state"] for s in t["steps"]]
        for i, st in enumerate(states):
            toks = vocab.decode([x for x in batch["probe_tgt"][b, i].tolist() if x])
            assert ser.parse_state(toks[:-1]) == st
    # teacher-forcing inputs are targets shifted right
    nz = batch["out_tgt"][0, 0] != 0
    n = int(nz.sum())
    assert batch["out_in"][0, 0, 0] == vocab.BOS
    assert torch.equal(batch["out_in"][0, 0, 1:n], batch["out_tgt"][0, 0, : n - 1])


def test_truncation(tmp_path):
    ds = TrajDataset(_make(tmp_path))
    batch = Collator(max_steps=2)([ds[0], ds[1]])
    assert batch["step_mask"].shape[1] == 2
    assert batch["probe_mask"].shape[1] == 3
