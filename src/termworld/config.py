"""Presets and vocabulary pools.

Seen and held-out pools are disjoint *by construction*: every stem, word and
random string starts with a character from a pool-specific set, and extensions
come from disjoint lists. So a held-out name/word can never appear in train.
"""
from __future__ import annotations

from dataclasses import dataclass

from .state import Caps

SEEN_FIRST = "abcdefghijklm01234"
HELD_FIRST = "nopqrstuvwxyz56789"

_DICT = (
    "apple banana cherry grape lemon mango melon peach plum kiwi fig lime berry "
    "orange pear olive notes todo draft report data log config build test readme "
    "memo plan task idea list music photo video image paper essay book story poem "
    "song letter budget ticket invoice recipe diary quote queue river stone cloud "
    "tiger zebra panda koala eagle whale shark robin sunny rainy windy snowy green "
    "blue red gold silver copper iron steel linen velvet hello world first second "
    "third alpha beta gamma delta omega north south east west up down left right "
    "yes no"
).split()

SEEN_EXTS = ("txt", "md", "log", "csv")
HELD_EXTS = ("dat", "cfg", "tmp", "json")
PUNCT = ",.:-"


@dataclass(frozen=True)
class Pool:
    name: str
    first_chars: str
    words: tuple[str, ...]
    exts: tuple[str, ...]


def _make_pool(name: str, first: str, exts: tuple[str, ...]) -> Pool:
    words = tuple(w for w in _DICT if w[0] in first)
    return Pool(name, first, words, exts)


POOLS = {
    "seen": _make_pool("seen", SEEN_FIRST, SEEN_EXTS),
    "heldout": _make_pool("heldout", HELD_FIRST, HELD_EXTS),
}


@dataclass(frozen=True)
class Preset:
    name: str
    caps: Caps
    max_words_per_echo: int
    max_word_len: int
    min_len: int = 3
    max_len: int = 15
    long_min_len: int = 30
    long_max_len: int = 50
    init_nonempty_prob: float = 0.5
    p_existing_file: float = 0.7
    p_missing_cat: float = 0.08
    motif_prob: float = 0.45
    p_random_string: float = 0.5
    p_extension: float = 0.7


PRESETS = {
    "full": Preset("full", Caps(max_files=5, max_name=12, max_lines=3, max_chars=100),
                   max_words_per_echo=3, max_word_len=8),
    "pilot": Preset("pilot", Caps(max_files=3, max_name=10, max_lines=2, max_chars=16),
                    max_words_per_echo=2, max_word_len=5),
}

# Weights for random (non-motif) steps.
KIND_WEIGHTS = {
    "pwd": 0.04, "ls": 0.18, "touch": 0.10, "cat": 0.26,
    "echo": 0.06, "write": 0.14, "append": 0.22,
}

SPLIT_FRACTIONS = {"train": 0.8, "val": 0.1, "test_iid": 0.1}
