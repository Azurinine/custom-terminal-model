import torch

from termworld import metrics
from termworld.vocab import EOS, PAD


def T(*rows):
    return torch.tensor(rows)


def test_exact_match_cuts_at_eos():
    tgt = T([5, 6, EOS, PAD], [EOS, PAD, PAD, PAD])
    pred = T([5, 6, EOS, 9, 9], [EOS, 3, 3, 3, 3])
    assert metrics.exact_match(pred, tgt).tolist() == [True, True]


def test_exact_match_detects_errors():
    tgt = T([5, 6, EOS], [5, 6, EOS], [EOS, PAD, PAD])
    pred = T([5, 7, EOS], [5, 6, 6], [3, EOS, PAD])
    assert metrics.exact_match(pred, tgt).tolist() == [False, False, False]


def test_similarity():
    tgt = T([5, 6, 7, EOS])
    assert metrics.char_similarity(T([5, 6, 8, EOS]), tgt).item() == 0.75
    assert metrics.char_similarity(T([5, 6, 7, EOS]), tgt).item() == 1.0


def test_nothing_changes_baseline(tmp_path):
    from termworld.baselines import nothing_changes
    from termworld.generate import generate_dataset, write_dataset
    write_dataset(generate_dataset("pilot", 40, seed=2), tmp_path, "pilot", 40, 2)
    r = nothing_changes(tmp_path / "train.jsonl")
    assert 0.0 < r["out_em"] < 1.0 and 0.0 < r["state_em"] < 1.0
    assert r["out_em_by_kind"]["cat_ok"] == 0.0 and r["out_em_by_kind"]["touch_new"] == 1.0
