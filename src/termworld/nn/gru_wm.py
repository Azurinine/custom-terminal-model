"""Latent-GRU world model.

command text -> CmdEncoder -> u -> StateCell (h_t) -> OutDecoder -> terminal output
                                         \\-> ProbeDecoder -> state text (aux loss)

h_0 comes from an InitEncoder over the serialized initial state. The output decoder
is Luong-style: a GRU over previously written chars, then cross-attention over the
command vectors E and over h_t viewed as K slots, then a tied-embedding output layer.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from .. import vocab
from ..sim import KINDS

PAD, BOS, EOS = vocab.PAD, vocab.BOS, vocab.EOS


@dataclass
class GruWMConfig:
    vocab: int = vocab.VOCAB_SIZE
    emb: int = 64
    enc_hidden: int = 64
    state_hidden: int = 192      # per state layer; h = 2 * state_hidden
    dec_hidden: int = 192
    slots: int = 8
    heads: int = 4
    dropout: float = 0.1
    n_kinds: int = len(KINDS)

    @property
    def h_dim(self) -> int:
        return 2 * self.state_hidden


SIZES = {
    "S": dict(enc_hidden=64, state_hidden=192, dec_hidden=160),
    "M": dict(enc_hidden=96, state_hidden=384, dec_hidden=384),
    "L": dict(enc_hidden=128, state_hidden=768, dec_hidden=768),
}


def make_config(size: str = "S", **overrides) -> GruWMConfig:
    return GruWMConfig(**{**SIZES[size], **overrides})


def _run_bigru(gru: nn.GRU, x: torch.Tensor, lengths: torch.Tensor):
    packed = pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
    out, hn = gru(packed)
    out, _ = pad_packed_sequence(out, batch_first=True, total_length=x.size(1))
    return out, hn


class CmdEncoder(nn.Module):
    """2-layer BiGRU over command chars; resets every command."""

    def __init__(self, cfg: GruWMConfig, emb: nn.Embedding):
        super().__init__()
        self.emb = emb
        self.gru = nn.GRU(cfg.emb, cfg.enc_hidden, num_layers=2, bidirectional=True,
                          batch_first=True, dropout=cfg.dropout)
        d = 2 * cfg.enc_hidden
        self.pool = nn.Linear(2 * d, cfg.state_hidden)
        self.e_dim = d + cfg.emb  # E = [encoder output ; raw char embedding]

    def forward(self, cmd: torch.Tensor):
        mask = cmd != PAD
        lens = mask.sum(-1)
        x = self.emb(cmd)
        out, hn = _run_bigru(self.gru, x, lens)
        mean = (out * mask.unsqueeze(-1)).sum(1) / lens.unsqueeze(-1)
        last = torch.cat([hn[-2], hn[-1]], -1)
        u = self.pool(torch.cat([last, mean], -1))
        return torch.cat([out, x], -1), u


class InitEncoder(nn.Module):
    """Encodes the serialized initial state into h_0."""

    def __init__(self, cfg: GruWMConfig, emb: nn.Embedding):
        super().__init__()
        self.emb = emb
        self.gru = nn.GRU(cfg.emb, cfg.enc_hidden, bidirectional=True, batch_first=True)
        self.proj = nn.Linear(2 * cfg.enc_hidden, cfg.h_dim)

    def forward(self, tokens: torch.Tensor):
        lens = (tokens != PAD).sum(-1)
        _, hn = _run_bigru(self.gru, self.emb(tokens), lens)
        return torch.tanh(self.proj(torch.cat([hn[0], hn[1]], -1)))


class StateCell(nn.Module):
    """Two stacked GRUCells with a residual around layer 1. LayerNorm only on the input."""

    def __init__(self, cfg: GruWMConfig):
        super().__init__()
        H = cfg.state_hidden
        self.H = H
        self.norm = nn.LayerNorm(H)
        self.drop = nn.Dropout(cfg.dropout)
        self.cell1, self.cell2 = nn.GRUCell(H, H), nn.GRUCell(H, H)
        for cell in (self.cell1, self.cell2):
            for chunk in cell.weight_hh.data.chunk(3, 0):
                nn.init.orthogonal_(chunk)
            nn.init.xavier_uniform_(cell.weight_ih)
            nn.init.zeros_(cell.bias_ih)
            nn.init.zeros_(cell.bias_hh)
            cell.bias_ih.data[H:2 * H] = 1.0  # update gate z: default to keeping state

    def forward(self, u: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        h1, h2 = h.chunk(2, -1)
        x = self.drop(self.norm(u))
        n1 = self.cell1(x, h1)
        n2 = self.cell2(n1 + x, h2)
        return torch.cat([n1, n2], -1)


class OutDecoder(nn.Module):
    def __init__(self, cfg: GruWMConfig, emb: nn.Embedding, e_dim: int):
        super().__init__()
        D, Hs = cfg.dec_hidden, cfg.h_dim
        self.emb, self.D = emb, D
        self.init = nn.Linear(Hs, 2 * D)
        self.gru = nn.GRU(cfg.emb, D, num_layers=2, batch_first=True, dropout=cfg.dropout)
        self.K, self.slot_dim = cfg.slots, Hs // cfg.slots
        self.slot_pos = nn.Parameter(torch.randn(cfg.slots, self.slot_dim) * 0.02)
        self.attn_cmd = nn.MultiheadAttention(D, cfg.heads, kdim=e_dim, vdim=e_dim, batch_first=True)
        self.attn_state = nn.MultiheadAttention(D, cfg.heads, kdim=self.slot_dim,
                                                vdim=self.slot_dim, batch_first=True)
        self.mix = nn.Linear(3 * D, cfg.emb)
        self.drop = nn.Dropout(cfg.dropout)

    def init_hidden(self, h):
        return torch.tanh(self.init(h)).view(-1, 2, self.D).transpose(0, 1).contiguous()

    def slots(self, h):
        return h.view(-1, self.K, self.slot_dim) + self.slot_pos

    def attend(self, d, E, E_mask, slots):
        c1, _ = self.attn_cmd(d, E, E, key_padding_mask=E_mask, need_weights=False)
        c2, _ = self.attn_state(d, slots, slots, need_weights=False)
        z = self.mix(self.drop(torch.cat([d, c1, c2], -1)))
        return F.linear(z, self.emb.weight)

    def forward(self, h, E, E_mask, out_in):
        d, _ = self.gru(self.emb(out_in), self.init_hidden(h))
        return self.attend(d, E, E_mask, self.slots(h))

    @torch.no_grad()
    def generate(self, h, E, E_mask, max_len: int) -> torch.Tensor:
        hid, slots = self.init_hidden(h), self.slots(h)
        N = h.size(0)
        tok = torch.full((N, 1), BOS, dtype=torch.long, device=h.device)
        done = torch.zeros(N, dtype=torch.bool, device=h.device)
        outs = []
        for _ in range(max_len):
            d, hid = self.gru(self.emb(tok), hid)
            nxt = self.attend(d, E, E_mask, slots)[:, -1].argmax(-1)
            nxt = torch.where(done, torch.full_like(nxt, PAD), nxt)
            outs.append(nxt)
            done = done | (nxt == EOS)
            tok = nxt.unsqueeze(1)
            if bool(done.all()):
                break
        return torch.stack(outs, 1)


class ProbeDecoder(nn.Module):
    """Rebuilds the serialized state from h alone (no access to the command)."""

    def __init__(self, cfg: GruWMConfig, emb: nn.Embedding):
        super().__init__()
        D = cfg.dec_hidden
        self.emb = emb
        self.init = nn.Linear(cfg.h_dim, D)
        self.gru = nn.GRU(cfg.emb, D, batch_first=True)
        self.out = nn.Linear(D, cfg.emb)

    def forward(self, h, tokens_in):
        d, _ = self.gru(self.emb(tokens_in), torch.tanh(self.init(h)).unsqueeze(0).contiguous())
        return F.linear(self.out(d), self.emb.weight)

    @torch.no_grad()
    def generate(self, h, max_len: int) -> torch.Tensor:
        hid = torch.tanh(self.init(h)).unsqueeze(0).contiguous()
        N = h.size(0)
        tok = torch.full((N, 1), BOS, dtype=torch.long, device=h.device)
        done = torch.zeros(N, dtype=torch.bool, device=h.device)
        outs = []
        for _ in range(max_len):
            d, hid = self.gru(self.emb(tok), hid)
            nxt = F.linear(self.out(d), self.emb.weight)[:, -1].argmax(-1)
            nxt = torch.where(done, torch.full_like(nxt, PAD), nxt)
            outs.append(nxt)
            done = done | (nxt == EOS)
            tok = nxt.unsqueeze(1)
            if bool(done.all()):
                break
        return torch.stack(outs, 1)


def _trim(*tensors: torch.Tensor):
    """Trim trailing all-PAD columns using the first tensor as reference."""
    L = max(1, int((tensors[0] != PAD).sum(-1).max()))
    return tuple(t[:, :L] for t in tensors)


class GruWM(nn.Module):
    def __init__(self, cfg: GruWMConfig):
        super().__init__()
        self.cfg = cfg
        self.emb = nn.Embedding(cfg.vocab, cfg.emb, padding_idx=PAD)
        self.encoder = CmdEncoder(cfg, self.emb)
        self.init_enc = InitEncoder(cfg, self.emb)
        self.cell = StateCell(cfg)
        self.dec = OutDecoder(cfg, self.emb, self.encoder.e_dim)
        self.probe = ProbeDecoder(cfg, self.emb)
        # kind depends on the state *before* the command (touch_new vs touch_existing),
        # so the head sees [u ; h_{t-1}], not the command alone.
        self.kind_head = nn.Linear(cfg.state_hidden + cfg.h_dim, cfg.n_kinds)

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def encode(self, batch: dict) -> dict:
        """Runs the encoder and the sequential state loop. Returns per-item tensors."""
        cmd, step_mask = batch["cmd"], batch["step_mask"]
        B, T, _ = cmd.shape
        valid = step_mask.nonzero(as_tuple=True)
        cmd_flat, = _trim(cmd[valid])
        E, u_flat = self.encoder(cmd_flat)
        u = torch.zeros(B, T, self.cfg.state_hidden, device=cmd.device, dtype=u_flat.dtype)
        u[valid] = u_flat
        h = self.init_enc(batch["probe_tgt"][:, 0])
        hs = [h]
        for t in range(T):
            h = torch.where(step_mask[:, t].unsqueeze(-1), self.cell(u[:, t], h), h)
            hs.append(h)
        Hs = torch.stack(hs, 1)
        return {"Hs": Hs, "h_items": Hs[valid[0], valid[1] + 1], "h_prev": Hs[valid[0], valid[1]], "E": E,
                "E_mask": cmd_flat == PAD, "u_flat": u_flat, "valid": valid}

    def forward(self, batch: dict, lam: float = 1.0, mu: float = 0.1,
                probe_max_items: int | None = None, detach_probe: bool = False):
        enc = self.encode(batch)
        valid, V = enc["valid"], self.cfg.vocab
        out_tgt, out_in = _trim(batch["out_tgt"][valid], batch["out_in"][valid])
        logits = self.dec(enc["h_items"], enc["E"], enc["E_mask"], out_in)
        l_out = F.cross_entropy(logits.reshape(-1, V), out_tgt.reshape(-1), ignore_index=PAD)

        pvalid = batch["probe_mask"].nonzero(as_tuple=True)
        if probe_max_items is not None and pvalid[0].numel() > probe_max_items:
            sel = torch.randperm(pvalid[0].numel(), device=pvalid[0].device)[:probe_max_items]
            pvalid = (pvalid[0][sel], pvalid[1][sel])
        hp = enc["Hs"][pvalid]
        if detach_probe:
            hp = hp.detach()
        p_tgt, p_in = _trim(batch["probe_tgt"][pvalid], batch["probe_in"][pvalid])
        plog = self.probe(hp, p_in)
        l_probe = F.cross_entropy(plog.reshape(-1, V), p_tgt.reshape(-1), ignore_index=PAD)

        kind_in = torch.cat([enc["u_flat"], enc["h_prev"]], -1)
        l_kind = F.cross_entropy(self.kind_head(kind_in), batch["kind"][valid])
        loss = l_out + lam * l_probe + mu * l_kind
        with torch.no_grad():
            def tok_acc(lg, tg):
                m = tg != PAD
                return ((lg.argmax(-1) == tg) & m).sum().item() / max(1, m.sum().item())
            stats = {"loss": loss.item(), "l_out": l_out.item(), "l_probe": l_probe.item(),
                     "l_kind": l_kind.item(), "acc_out": tok_acc(logits, out_tgt),
                     "acc_probe": tok_acc(plog, p_tgt)}
        return loss, stats

    @torch.no_grad()
    def rollout(self, batch: dict, max_out: int, max_probe: int) -> dict:
        """Free-running greedy decode of every step's output and every state."""
        enc = self.encode(batch)
        pvalid = batch["probe_mask"].nonzero(as_tuple=True)
        return {"valid": enc["valid"], "pvalid": pvalid,
                "out": self.dec.generate(enc["h_items"], enc["E"], enc["E_mask"], max_out),
                "probe": self.probe.generate(enc["Hs"][pvalid], max_probe)}
