"""State type, caps, and validation.

A state is a plain dict: {"cwd": "/", "files": {name: content}}.
cwd is always "/" (no `cd`). File content is a string whose lines end in "\n".
"""
from __future__ import annotations

import re
from dataclasses import dataclass

NAME_RE = re.compile(r"^[a-z0-9][a-z0-9._-]*$")
WORD_RE = re.compile(r"^[a-z0-9][a-z0-9,.:-]*$")


class CapError(ValueError):
    """Raised when a state exceeds the configured size caps."""


@dataclass(frozen=True)
class Caps:
    max_files: int
    max_name: int
    max_lines: int
    max_chars: int


def make_state(files: dict[str, str] | None = None) -> dict:
    return {"cwd": "/", "files": dict(files or {})}


def copy_state(state: dict) -> dict:
    return {"cwd": state["cwd"], "files": dict(state["files"])}


def validate_state(state: dict, caps: Caps) -> None:
    files = state["files"]
    if state["cwd"] != "/":
        raise CapError(f"cwd must be '/', got {state['cwd']!r}")
    if len(files) > caps.max_files:
        raise CapError(f"too many files: {len(files)} > {caps.max_files}")
    for name, content in files.items():
        if not NAME_RE.match(name):
            raise CapError(f"bad file name {name!r}")
        if len(name) > caps.max_name:
            raise CapError(f"name too long: {name!r}")
        if content.count("\n") > caps.max_lines:
            raise CapError(f"too many lines in {name!r}")
        if len(content) > caps.max_chars:
            raise CapError(f"content too long in {name!r}")
        if content and not content.endswith("\n"):
            raise CapError(f"content of {name!r} must end with a newline")
