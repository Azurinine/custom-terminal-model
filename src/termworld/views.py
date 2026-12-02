"""Training views derived on the fly from stored trajectories."""
from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path

from . import serialize as ser
from .state import make_state


def read_jsonl(path: str | Path) -> Iterator[dict]:
    with open(path) as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def iter_transitions(traj: dict) -> Iterator[dict]:
    """Transition view (transformer baseline): state_before + cmd -> out + state_after."""
    before = traj["init"]
    for i, s in enumerate(traj["steps"]):
        yield {"id": traj["id"], "step": i, "state_before": before, "cmd": s["cmd"],
               "out": s["out"], "state_after": s["state"], "kind": s["kind"]}
        before = s["state"]


def transition_example(t: dict) -> tuple[list[str], list[str]]:
    return (ser.transition_prompt(t["state_before"], t["cmd"]),
            ser.transition_target(t["out"], t["state_after"]))


def trajectory_view(traj: dict) -> dict:
    """Trajectory view (GRU): command stream in, outputs out, state targets for the probe."""
    return {
        "cmds": [ser.gru_command_tokens(s["cmd"]) for s in traj["steps"]],
        "outs": [ser.gru_output_tokens(s["out"]) for s in traj["steps"]],
        "probe": [ser.state_tokens(s["state"]) + ["<E>"] for s in traj["steps"]],
        "kinds": [s["kind"] for s in traj["steps"]],
        "init_state": traj["init"] or make_state(),
    }
