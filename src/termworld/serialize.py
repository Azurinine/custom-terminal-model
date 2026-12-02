"""Compact serialization shared by all model tracks.

state  : <S>/<F>a.txt<V>hi<NL>yo<NL><F>b.txt<V>      (files sorted by name)
prompt : <bos> state_before <C> cmd <O>               (text-state transformer)
target : out_tokens state_after <E>                   (output first, then state)
gru cmd: <bos> cmd <E>                                (probe target: state_after)
"""
from __future__ import annotations

from .state import make_state


def text_tokens(text: str) -> list[str]:
    return ["<NL>" if ch == "\n" else ch for ch in text]


def tokens_text(tokens: list[str]) -> str:
    out = []
    for t in tokens:
        if t == "<NL>":
            out.append("\n")
        elif len(t) == 1:
            out.append(t)
        else:
            raise ValueError(f"non-text token {t!r}")
    return "".join(out)


def state_tokens(state: dict) -> list[str]:
    toks = ["<S>", *state["cwd"]]
    for name in sorted(state["files"]):
        toks += ["<F>", *name, "<V>", *text_tokens(state["files"][name])]
    return toks


def parse_state(tokens: list[str]) -> dict:
    if not tokens or tokens[0] != "<S>":
        raise ValueError("state must start with <S>")
    i, cwd = 1, []
    while i < len(tokens) and tokens[i] != "<F>":
        cwd.append(tokens[i])
        i += 1
    files: dict[str, str] = {}
    while i < len(tokens):
        if tokens[i] != "<F>":
            raise ValueError("expected <F>")
        i += 1
        name = []
        while i < len(tokens) and tokens[i] != "<V>":
            name.append(tokens[i])
            i += 1
        if i >= len(tokens):
            raise ValueError("missing <V>")
        i += 1
        body = []
        while i < len(tokens) and tokens[i] != "<F>":
            body.append(tokens[i])
            i += 1
        files["".join(name)] = tokens_text(body)
    state = make_state(files)
    state["cwd"] = "".join(cwd)
    return state


def transition_prompt(state_before: dict, cmd: str) -> list[str]:
    return ["<bos>", *state_tokens(state_before), "<C>", *cmd, "<O>"]


def transition_target(out: str, state_after: dict) -> list[str]:
    return [*text_tokens(out), *state_tokens(state_after), "<E>"]


def parse_target(tokens: list[str]) -> tuple[str, dict]:
    if not tokens or tokens[-1] != "<E>":
        raise ValueError("target must end with <E>")
    body = tokens[:-1]
    if "<S>" not in body:
        raise ValueError("target has no state")
    i = body.index("<S>")
    return tokens_text(body[:i]), parse_state(body[i:])


def gru_command_tokens(cmd: str) -> list[str]:
    return ["<bos>", *cmd, "<E>"]


def gru_output_tokens(out: str) -> list[str]:
    return [*text_tokens(out), "<E>"]
