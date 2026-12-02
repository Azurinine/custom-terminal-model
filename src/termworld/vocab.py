"""Hand-built character vocabulary with real special tokens (~104 entries)."""
from __future__ import annotations

SPECIALS = ("<pad>", "<bos>", "<E>", "<S>", "<F>", "<V>", "<C>", "<O>", "<NL>")
CHARS = tuple(chr(c) for c in range(0x20, 0x7F))  # printable ASCII
TOKENS = SPECIALS + CHARS
TOK2ID = {t: i for i, t in enumerate(TOKENS)}
ID2TOK = {i: t for t, i in TOK2ID.items()}
PAD, BOS, EOS = TOK2ID["<pad>"], TOK2ID["<bos>"], TOK2ID["<E>"]
VOCAB_SIZE = len(TOKENS)


def encode(tokens: list[str]) -> list[int]:
    return [TOK2ID[t] for t in tokens]


def decode(ids: list[int]) -> list[str]:
    return [ID2TOK[i] for i in ids]
