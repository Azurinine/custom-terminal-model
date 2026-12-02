import torch

from termworld.generate import generate_dataset, write_dataset
from termworld.nn.data import Collator, TrajDataset
from termworld.nn.gru_wm import GruWM, make_config


def _batch(tmp_path, n=4):
    d = generate_dataset("pilot", 40, seed=5)
    write_dataset(d, tmp_path, "pilot", 40, 5)
    ds = TrajDataset(tmp_path / "train.jsonl")
    return ds, Collator()([ds[i] for i in range(n)])


def test_forward_backward(tmp_path):
    torch.manual_seed(0)
    ds, batch = _batch(tmp_path)
    model = GruWM(make_config("S"))
    loss, stats = model(batch)
    assert torch.isfinite(loss)
    loss.backward()
    for name in ("cell.cell1.weight_ih", "encoder.gru.weight_ih_l0", "init_enc.proj.weight",
                 "dec.attn_state.k_proj_weight", "probe.init.weight", "kind_head.weight"):
        p = dict(model.named_parameters())[name]
        assert p.grad is not None and p.grad.abs().sum() > 0, name


def test_masking_ignores_padded_steps(tmp_path):
    torch.manual_seed(0)
    ds, batch = _batch(tmp_path, 2)
    model = GruWM(make_config("S")).eval()
    # a trajectory's states must not depend on being batched with a longer one
    solo = Collator()([ds[0]])
    h_batch = model.encode(batch)["Hs"][0, : solo["probe_mask"].shape[1]]
    h_solo = model.encode(solo)["Hs"][0]
    assert torch.allclose(h_batch, h_solo, atol=1e-5)


def test_param_counts():
    counts = {s: GruWM(make_config(s)).n_params() for s in "SML"}
    print(counts)
    assert counts["S"] < counts["M"] < counts["L"]


def test_overfit_one_batch(tmp_path):
    torch.manual_seed(0)
    ds, batch = _batch(tmp_path, 4)
    model = GruWM(make_config("S", dropout=0.0))
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    first = None
    for step in range(120):
        loss, stats = model(batch)
        first = first or loss.item()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    assert stats["loss"] < 0.3 * first, (first, stats)
