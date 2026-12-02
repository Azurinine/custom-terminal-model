"""Deterministic command simulator: the single source of truth for semantics.

Grammar (tokens separated by exactly one space):
    pwd | ls | touch F | cat F | echo W+ | echo W+ > F | echo W+ >> F
"""
from __future__ import annotations

from .state import NAME_RE, WORD_RE, Caps, copy_state, validate_state

KINDS = (
    "pwd", "ls_empty", "ls_nonempty", "touch_new", "touch_existing",
    "cat_ok", "cat_empty", "cat_missing", "echo",
    "write_new", "overwrite", "append_new", "append_existing",
)


class SimError(ValueError):
    """Raised for commands outside the supported grammar."""


def parse(cmd: str) -> tuple:
    """Return (op, args). op in pwd, ls, touch, cat, echo, write, append."""
    toks = cmd.split(" ")
    if any(t == "" for t in toks):
        raise SimError(f"empty token in {cmd!r}")
    head, rest = toks[0], toks[1:]
    if head in ("pwd", "ls"):
        if rest:
            raise SimError(f"{head} takes no arguments")
        return (head, ())
    if head in ("touch", "cat"):
        if len(rest) != 1 or not NAME_RE.match(rest[0]):
            raise SimError(f"{head} needs exactly one valid file name")
        return (head, (rest[0],))
    if head == "echo":
        for op, sym in (("write", ">"), ("append", ">>")):
            if sym in rest:
                i = rest.index(sym)
                words, tail = rest[:i], rest[i + 1:]
                if not words or len(tail) != 1 or not NAME_RE.match(tail[0]):
                    raise SimError(f"bad redirect in {cmd!r}")
                _check_words(words)
                return (op, (" ".join(words), tail[0]))
        if not rest:
            raise SimError("echo needs at least one word")
        _check_words(rest)
        return ("echo", (" ".join(rest),))
    raise SimError(f"unknown command {cmd!r}")


def _check_words(words: list[str]) -> None:
    for w in words:
        if not WORD_RE.match(w):
            raise SimError(f"bad word {w!r}")


def classify(state: dict, cmd: str) -> str:
    """Per-step kind tag, computed from the state *before* the command."""
    op, args = parse(cmd)
    files = state["files"]
    if op == "pwd":
        return "pwd"
    if op == "ls":
        return "ls_nonempty" if files else "ls_empty"
    if op == "echo":
        return "echo"
    name = args[-1] if op != "echo" else None
    exists = name in files
    if op == "touch":
        return "touch_existing" if exists else "touch_new"
    if op == "cat":
        if not exists:
            return "cat_missing"
        return "cat_ok" if files[name] else "cat_empty"
    if op == "write":
        return "overwrite" if exists else "write_new"
    return "append_existing" if exists else "append_new"


def step(state: dict, cmd: str, caps: Caps | None = None) -> tuple[str, dict]:
    """Run one command. Returns (terminal_output, new_state). Never mutates `state`."""
    op, args = parse(cmd)
    new = copy_state(state)
    files = new["files"]
    out = ""
    if op == "pwd":
        out = new["cwd"] + "\n"
    elif op == "ls":
        out = "".join(n + "\n" for n in sorted(files))
    elif op == "touch":
        files.setdefault(args[0], "")
    elif op == "cat":
        if args[0] in files:
            out = files[args[0]]
        else:
            out = f"cat: {args[0]}: No such file or directory\n"
    elif op == "echo":
        out = args[0] + "\n"
    elif op == "write":
        files[args[1]] = args[0] + "\n"
    elif op == "append":
        files[args[1]] = files.get(args[1], "") + args[0] + "\n"
    if caps is not None:
        validate_state(new, caps)
    return out, new
