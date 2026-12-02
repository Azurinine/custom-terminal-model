"""Metric helpers shared by evaluation scripts."""
from __future__ import annotations

import torch
import torch.nn.functional as F

from . import vocab

PAD, EOS = vocab.PAD, vocab.EOS


def cut_at_eos(ids: torch.Tensor) -> torch.Tensor:
    """Keep up to and including the first <E>; PAD everything after it."""
    is_eos = (ids == EOS).long()
    after = (is_eos.cumsum(-1) - is_eos) > 0
    return ids.masked_fill(after, PAD)


def _pad_to(x: torch.Tensor, L: int) -> torch.Tensor:
    return F.pad(x, (0, L - x.size(1)), value=PAD)


def exact_match(pred: torch.Tensor, tgt: torch.Tensor) -> torch.Tensor:
    """Per-row exact match of a greedy-decoded sequence against a PAD-padded target."""
    L = max(pred.size(1), tgt.size(1))
    return (_pad_to(cut_at_eos(pred), L) == _pad_to(tgt, L)).all(-1)


def char_similarity(pred: torch.Tensor, tgt: torch.Tensor) -> torch.Tensor:
    """Fraction of target positions matched (position-wise); a cheap partial-credit score."""
    L = max(pred.size(1), tgt.size(1))
    p, t = _pad_to(cut_at_eos(pred), L), _pad_to(tgt, L)
    m = t != PAD
    return ((p == t) & m).sum(-1).float() / m.sum(-1).clamp(min=1)
