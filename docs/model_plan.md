# Plan: latent-GRU world model + text-state transformer baseline

## Context
The data side is built (`src/termworld/`: simulator, generator, vocab, serialization, views; `data/pilot`, `data/full` generated). This plan covers the models, training, and evaluation. Goal: a small model trained from scratch that predicts terminal output for a command stream while keeping a latent state across commands, compared against a text-state transformer that re-reads the full state as text each step.

Decisions already made (from design discussion): latent GRU is the centerpiece; shared encoder; one state update per command; slot-view cross-attention readout; copy gate OFF in v1; multi-tick update OFF in v1; fresh data per epoch OFF; pilot preset first; sizes S/M/L; plain PyTorch; train on the 3060 box, demo on the Mac; no quantization.

## Reuse (already built)
- `vocab.py`: `TOK2ID`, `encode`, `decode`, `PAD`, `BOS`, `EOS`, `VOCAB_SIZE` (104)
- `serialize.py`: `gru_command_tokens`, `gru_output_tokens`, `state_tokens`, `parse_state`, `transition_prompt`, `transition_target`, `parse_target`
- `views.py`: `read_jsonl`, `trajectory_view`, `iter_transitions`, `transition_example`
- `sim.py` (`KINDS`, `step`), `stats.py`, `config.py` presets

## Architecture: GRU world model (`src/termworld/nn/gru_wm.py`)
Shapes: B trajectories, T steps, Lc command tokens, Lo output tokens, Lp probe tokens.

1. **Embedding** 104 x 64, shared by all modules, tied to output projection.
2. **CmdEncoder** (shared): 2-layer BiGRU over command tokens, resets every command. Returns per-char vectors `E` [B,T,Lc,D] and pooled `u` (final states + masked mean) [B,T,Du].
3. **InitEncoder**: 1-layer BiGRU over the serialized *initial state* tokens, projected to `h_0`. **Required**: ~50% of trajectories start with files already present, and the model only sees commands, so without this `cat existing.txt` is unpredictable. Trained via probe loss at step 0 (reconstruct the init state).
4. **StateCell**: 2 stacked `GRUCell`s, residual from layer 1 to layer 2, LayerNorm on the *input* `u` only (never on recurrent `h`), orthogonal recurrent init, update-gate bias +1. `h` = concat of both layers.
5. **OutDecoder**: 2-layer GRU, `d_0 = Linear(h_t)`; each character it attends (4-head cross-attention) over (a) `E` and (b) **state slots** = `h_t` reshaped to K=8 slots; logits = `Linear([d, c_E, c_slots])` projected through the tied embedding. Teacher-forced in training, free-running greedy at eval, stops at `<E>` (hard cap at max output length).
6. **ProbeDecoder**: 1-layer GRU, `d_0 = Linear(h_t)`, writes the serialized state (`state_tokens(...) + <E>`) at every step including step 0.
7. **KindHead**: Linear on `u`, 13 classes.
8. **Efficiency**: only the state loop is sequential over T (<=15). Encoder runs over all B*T commands at once; OutDecoder/Probe run over all B*T items as one batch after collecting every `h_t`.

Sizes (widths tuned at build time to hit the targets; verify with a param counter):

| Size | enc / state / dec hidden | h total | Slot dim (K=8) | Params (built) |
|---|---|---|---|---|
| S | 64 / 192 / 160 | 384 | 48 | 1.51M |
| M | 96 / 384 / 384 | 768 | 96 | 6.21M |
| L | 128 / 768 / 768 | 1536 | 192 | 22.8M |

**Build notes (deviations from the original design):**
- OutDecoder is Luong-style (GRU over previous chars, then cross-attention, then tied output), so attention runs in parallel over all positions during teacher forcing.
- The kind head reads `[u ; h_{t-1}]`, not `u` alone: the kind label depends on the state before the command (`touch_new` vs `touch_existing`), so a command-only head has an irreducible loss floor and feeds noise into the encoder.
- Losses are computed inside `GruWM.forward` (no separate `losses.py`).
- InitEncoder is a small BiGRU (width = `enc_hidden`) so it does not dominate the parameter count.

Note: the probe writes the full state each step. `pilot` states are ~90 tokens (fine). `full` states can reach ~575 tokens; for `full` runs the probe loss is computed on a random subset of steps per trajectory (configurable) to bound cost.

## Loss
`L = L_out + lambda * L_probe + mu * L_kind`, lambda=1, mu=0.1. Each term is mean cross-entropy **per token** (padding masked, finished-trajectory steps masked) before combining. Loss summed over all steps with BPTT through the whole trajectory (<=15 steps, no truncation). Ablations: lambda=0, probe detached from `h`.

## Training (`src/termworld/train.py`, shared loop for both models)
- AdamW lr 1e-3..2e-3, wd 0.01 (not on biases/embeddings), 200-step warmup then cosine decay, grad clip 1.0, batch 64 trajectories, dropout 0.1 on non-recurrent paths, fp32 + TF32.
- Length curriculum: max trajectory length 5 -> 15 over the first 30% of steps.
- Checkpoint on best validation rollout accuracy (not lowest loss). Seeded, config + metrics logged to `runs/<name>/` (gitignored).
- Device auto-select: cuda -> mps -> cpu.

## Baseline: text-state transformer (`src/termworld/nn/transformer_lm.py`)
Decoder-only, pre-norm, RMSNorm, RoPE, SwiGLU, SDPA attention, tied embeddings. Sequence = `transition_prompt` + `transition_target` from `serialize.py`; loss on target tokens only. Context 512 (pilot) / 1280 (full). Sizes S/M/L ~1.8M / 7M / 25M.
Evaluation: (a) teacher-forced single-step, (b) free-running rollout where its own parsed predicted state is fed to the next step. A parse failure marks the step wrong and the last valid state is kept.

## Evaluation (`src/termworld/eval/`)
- **Headline**: output exact match per step, broken down by `kind` and by step index.
- **Rollout**: survival curve (fraction of trajectories fully correct through step k), first-error step, trajectory exact match, char-similarity partial credit.
- **State accuracy**: GRU via probe decode of `h_t` (reported three ways: joint probe, detached probe, frozen post-hoc probe fit on a lambda=0 model); whole-state and per-file accuracy. Transformer: parsed output state. Compare the two models on **output accuracy** primarily.
- **Test sets**: `test_iid`, `test_heldout` (unseen names/contents), `test_long` (30-50 steps).
- **Baselines**: "nothing changes" (empty output, unchanged state).
- **Analysis scripts**: accuracy vs file count / content length / hidden size; round `h` to k bits at test time; dump slot-attention maps during `cat`.
- 3 seeds per config, report mean +/- std.

## Files to create
```
src/termworld/nn/{__init__,data,gru_wm,transformer_lm,losses,config}.py
src/termworld/{train,eval_gru,eval_tf,metrics,baselines,analysis}.py   (or an eval/ package)
src/termworld/demo.py          (CLI REPL; optional, last)
tests/{test_nn_data,test_gru_wm,test_transformer,test_losses,test_metrics}.py
pyproject.toml                 (add torch to an [train] extra)
```
`nn/data.py`: Dataset over `read_jsonl` + collate -> padded tensors (cmd, out, probe, init-state tokens, kind, step mask) for the GRU, and (prompt, target) for the transformer.

## Milestones (each ends with a check)
1. **Setup + data pipeline.** torch is NOT installed on this Mac; install torch on the 3060 box (CUDA) and optionally here (MPS/CPU). Build dataset/collate. Check: collate round-trips through `vocab.decode`/`parse_state`; masks correct; unit tests pass.
2. **GRU model.** Build all modules + size configs. Check: shape tests; param counts ~1.5M/6M/22M; **overfit a single batch to ~0 loss** (proves wiring + gradients); free-running decode reproduces the batch.
3. **Training loop.** Curriculum, schedule, clip, logging, checkpoint. Check: pilot S run finishes in minutes; train/val loss drops; non-state kinds (`pwd`, `echo`, `cat_missing`) near 100% output exact match.
4. **Evaluation + baselines.** Metrics, rollout, per-kind, per-step, nothing-changes baseline. Check: metric unit tests on synthetic predictions; pilot S results table.
5. **Transformer baseline.** Model, training, both eval modes. Check: overfit-one-batch, then pilot S/M results.
6. **Experiments.** lambda ablation (1 / 0 / detached), sizes S/M/L, data-scaling (pilot -> 100k -> 200k+ transitions), caps (pilot vs full), 3 seeds.
7. **Analysis + demo.** Frozen probe, bit-rounding, slot-attention maps, CLI REPL carrying `h` across commands (optionally printing the probe-decoded state).

## Risks
- A single GRU `h` may fail to store exact random strings; the accuracy-vs-caps curve is the result either way. Fallbacks (not in v1): multi-tick update, copy gate, structured slot memory.
- Probe accuracy with joint training is optimistic; always report the detached/frozen versions.
- Slots are a reshape of `h`; they may not specialize per file. Check with attention maps before claiming it.

## Out of scope
Copy gate, multi-tick update, streaming char-level GRU, branched encoders, quantization, Qwen fine-tuning, new simulator commands.
