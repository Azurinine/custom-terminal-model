# custom-terminal-model

A small world model of a terminal, trained from scratch. Given a stream of shell commands, the model predicts what the terminal prints, and it has to remember what earlier commands did to the filesystem. Nothing is executed: a deterministic Python simulator produces the ground truth, and the neural models learn to imitate it.

The question behind the project: **can a recurrent latent state (a GRU hidden vector) track a changing filesystem well enough to answer questions about it later?** A text-state transformer, which re-reads the whole state as text each step, is the comparison point.

## Status

| Part | State |
|---|---|
| Simulator, generator, splits, serialization | Built, tested |
| GRU world model, training loop, free-running evaluation | Built, tested; overfits a small set to 100% output exact match |
| "Nothing changes" baseline | Built |
| Pilot training results | Not yet recorded (a partial run reached 64% output / 13% state exact match at epoch 20 of 40, still climbing) |
| Text-state transformer baseline | Planned |
| Experiments, ablations, analysis, demo REPL | Planned |

Detailed build plan and deviations from it: [docs/model_plan.md](docs/model_plan.md).

## The task

Supported commands (one space between tokens, no quoting):

`pwd`, `ls`, `touch F`, `cat F`, `echo W...`, `echo W... > F`, `echo W... >> F`

plus one error: `cat` on a missing file prints `cat: F: No such file or directory`. The working directory is always `/`. A state is `{"cwd": "/", "files": {name: content}}`.

Semantics worth knowing: `touch` on an existing file leaves its contents alone; `ls` is sorted; `>` creates or overwrites; `>>` creates or appends; every `echo` writes a trailing newline.

## Design decisions

### Data
- **Pure-Python simulator, no Docker.** For this command set it is identical to a real shell, deterministic, and fast to test. ([sim.py](src/termworld/sim.py))
- **Hard state caps** keep sequences short and let us test capacity directly. Two presets: `pilot` (≤3 files, ≤16 chars and ≤2 lines per file) and `full` (≤5 files, ≤100 chars, ≤3 lines).
- **Trajectories, not isolated commands.** Each trajectory is 3–15 commands (30–50 for the long test). A motif generator guarantees dependent steps (create, write, then cat; repeated appends; overwrites), and about half of trajectories start with files already present. Over half of steps have output or contents that depend on earlier state; `python -m termworld.stats` reports this.
- **Splits are by trajectory:** `train` / `val` / `test_iid` (80/10/10), plus `test_heldout` and `test_long`.
- **Held-out vocabulary by construction.** Seen and held-out filenames and words are partitioned by first character and extension list, so a held-out string cannot appear in training. This is the memorization test.
- **Random strings in the data**, not only dictionary words, so the model has to learn to copy characters rather than memorize words.
- **Ground-truth state stored for every step.** The GRU never takes it as input; it is used for the probe loss and for evaluation.
- **Reproducible:** same seed gives byte-identical files.

### Format
- **Character-level vocabulary with real special tokens** (104 tokens): printable ASCII plus `<pad> <bos> <E> <S> <F> <V> <C> <O> <NL>`. Hand-built, no trained tokenizer, so unseen filenames never become unknown or oddly split tokens.
- **Compact state serialization:** `<S>/<F>a.txt<V>hi<NL>yo<NL><F>b.txt<V>` with files sorted by name, so each state has exactly one text form. Round-trips exactly (tested). ([serialize.py](src/termworld/serialize.py))

### Model: latent GRU (the main model)
The state is a learned vector, not text. One state update per command.

```
command chars -> CmdEncoder -> u (pooled) ---> StateCell (2 GRUCells) -> h_t -> OutDecoder -> terminal output
                           \-> E (per-char) ---------------------------------/  \-> ProbeDecoder -> state text (aux)
initial state text -> InitEncoder -> h_0
```

- **Why a latent state:** the interesting question is what a fixed-size vector can hold and how it is updated, not whether a transformer can copy text from its context.
- **Once per command, not per character.** A character-level GRU would carry the state through about 25x more steps, which is much harder to train for memory.
- **GRU gating** lets "keep most of the old state" be the easy default (`ls`, `pwd`) and lets a command overwrite only the part that matters. Update-gate bias starts at +1 and recurrent weights are orthogonal.
- **Residual between the two state layers; LayerNorm only on the cell input, never on the recurrent state**, so stored information is not rescaled away.
- **InitEncoder** encodes the starting files into `h_0`. Needed because the model only sees commands, and half of trajectories start non-empty.
- **Output decoder reads two sources by cross-attention:** the command's character vectors `E` (for text that is in the command, e.g. `echo hello`) and `h_t` viewed as 8 slots (for file contents, e.g. `cat`). Whether slots specialize per file is something to measure, not assume. `E` includes the raw character embeddings so exact characters stay visible.
- **Outputs never feed back into the state.** A wrong output character cannot corrupt later steps; only state-update errors accumulate.
- **Auxiliary probe decoder** rebuilds the true state text from `h_t` after every step. Most commands print nothing, so output loss alone is sparse; the probe gives a dense signal and a state-accuracy metric.
- **Kind head** predicts the command kind from `[u ; h_{t-1}]` (not `u` alone: `touch_new` vs `touch_existing` depends on prior state).
- **Sizes:** S / M / L = 1.51M / 6.21M / 22.8M parameters.
- **Deliberately left out of v1:** copy gate (pointer-generator mixing), multi-tick state update, branched encoders, character-level streaming GRU, quantization. Each is a candidate ablation if results call for it.

### Loss and training
- `L = L_out + λ·L_probe + μ·L_kind` (λ=1, μ=0.1), each term averaged per token before combining.
- **Backprop through whole trajectories (BPTT)**, so a `cat` at step 10 teaches the state to store what an `echo` wrote at step 2. Training matches the free-running rollout; there is no teacher-forced state.
- AdamW, warmup then cosine decay, gradient clipping at 1.0 (BPTT can explode), dropout 0.1 on non-recurrent paths only, trajectory-length curriculum (5 growing to 15 steps over the first 30%).
- Model selection on validation rollout accuracy, not lowest loss.

### Evaluation
- **Headline: output exact match** per step, broken down by command kind and by step index (where does memory fail?).
- State accuracy via the probe, to be reported three ways, because a jointly trained probe is optimistic: joint, detached (probe cannot shape `h`), and a frozen post-hoc probe on a model trained without the probe loss.
- Test sets: `test_iid`, `test_heldout` (unseen names and contents), `test_long` (length extrapolation).
- Baseline: "nothing changes" (empty output, unchanged state) scores about 53% output / 60% state on `val`, so that is the floor to beat.
- Planned: survival curves, accuracy vs files / content length / hidden size, rounding `h` to k bits to estimate stored information, slot-attention maps.

### Baseline (planned): text-state transformer
Decoder-only (pre-norm, RMSNorm, RoPE, SwiGLU), size-matched. It receives the full state as text and writes the next state as text; in rollout, its own parsed prediction is fed back, so errors compound through the text. Compare on output accuracy first, since GRU state accuracy goes through a probe.

## Known risks
- A single GRU vector may not store exact random strings at `full` caps; the accuracy-versus-caps curve is a result either way.
- Probe accuracy with joint training overstates what the state "naturally" holds.
- Slots are a reshape of `h`; they may not map to files.

## Quick start
```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install torch numpy pytest                         # use the CUDA build of torch on a GPU box
export PYTHONPATH=src                                  # Windows cmd: set PYTHONPATH=src
pytest -q

python -m termworld.generate --preset pilot --n 2000 --seed 0 --out data/pilot
python -m termworld.stats data/pilot
python -m termworld.baselines data/pilot
python -u -m termworld.train --data data/pilot --size S --run pilot_S_s0 --epochs 40
```
`data/`, `runs/` and `.venv/` are git-ignored; data regenerates identically from the seed. Training picks CUDA, then MPS, then CPU. The S model on `pilot` takes about 12 s per epoch on a laptop CPU.

## Running on Windows with a CUDA GPU (PowerShell)

Setup, once:
```powershell
git clone https://github.com/Azurinine/custom-terminal-model
cd custom-terminal-model
python -m venv .venv
.venv\Scripts\Activate.ps1          # if blocked: Set-ExecutionPolicy -Scope Process Bypass
pip install numpy pytest
pip install torch --index-url https://download.pytorch.org/whl/cu124   # match your CUDA version: pytorch.org/get-started
$env:PYTHONPATH = "src"             # set in every new terminal
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
python -m pytest -q
```

**Pilot run** (small caps, about 20k transitions):
```powershell
python -m termworld.generate --preset pilot --n 2000 --seed 0 --out data/pilot
python -m termworld.stats data/pilot
python -m termworld.baselines data/pilot        # the floor to beat: ~53% output, ~60% state
python -u -m termworld.train --data data/pilot --size S --run pilot_S_s0 --epochs 40
```
Per-epoch metrics go to `runs/<run>/metrics.jsonl`; validation runs every 5 epochs (`val_out_em`, `val_state_em`). If they are still climbing at epoch 40, train longer (`--epochs 150`).

**Full caps** (up to 5 files, 100 chars per file; states reach ~575 tokens):
```powershell
python -m termworld.generate --preset full --n 2000 --seed 0 --out data/full
python -u -m termworld.train --data data/full --size M --run full_M_s0 --epochs 60 --probe_max_items 256 --val_batches 5
```
`--probe_max_items` computes the probe loss on a random subset of steps per batch (decoding every long state is slow and memory-hungry), and `--val_batches` limits free-running validation. On a CUDA out-of-memory error, add `--bs 32`. The `full` preset and the M and L sizes have not been run yet.

**Scaling data and model size:**
```powershell
python -m termworld.generate --preset pilot --n 10000 --seed 0 --out data/pilot_10k
python -u -m termworld.train --data data/pilot_10k --size M --run pilot10k_M_s0 --epochs 40
```

Useful flags: `--lam 0` (no probe loss), `--detach_probe` (probe cannot shape the state), `--seed N` (the plan is 3 seeds per config), `--size L` (22.8M parameters).

## Layout
```
src/termworld/
  state.py sim.py config.py generate.py   simulator and dataset generation
  vocab.py serialize.py views.py          format and training views
  stats.py baselines.py metrics.py        coverage report, trivial baseline, metrics
  nn/data.py nn/gru_wm.py                 batching, GRU world model
  train.py eval_gru.py                    training loop, free-running evaluation
tests/                                    simulator, generator, format, model, metrics
docs/model_plan.md                        build plan
```
