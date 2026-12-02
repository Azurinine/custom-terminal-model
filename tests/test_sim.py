import pytest

from termworld import sim
from termworld.state import Caps, CapError, make_state

S = make_state


@pytest.mark.parametrize("files,cmd,out,after", [
    ({}, "pwd", "/\n", {}),
    ({}, "ls", "", {}),
    ({"b.txt": "", "a.txt": "x\n"}, "ls", "a.txt\nb.txt\n", {"b.txt": "", "a.txt": "x\n"}),
    ({}, "touch a.txt", "", {"a.txt": ""}),
    ({"a.txt": "hi\n"}, "touch a.txt", "", {"a.txt": "hi\n"}),
    ({"a.txt": "hi\n"}, "cat a.txt", "hi\n", {"a.txt": "hi\n"}),
    ({"a.txt": ""}, "cat a.txt", "", {"a.txt": ""}),
    ({"a.txt": "l1\nl2\n"}, "cat a.txt", "l1\nl2\n", {"a.txt": "l1\nl2\n"}),
    ({}, "cat nope.txt", "cat: nope.txt: No such file or directory\n", {}),
    ({}, "echo hello world", "hello world\n", {}),
    ({}, "echo hi > a.txt", "", {"a.txt": "hi\n"}),
    ({"a.txt": "old\n"}, "echo new > a.txt", "", {"a.txt": "new\n"}),
    ({"a.txt": "hi\n"}, "echo yo >> a.txt", "", {"a.txt": "hi\nyo\n"}),
    ({"a.txt": ""}, "echo yo >> a.txt", "", {"a.txt": "yo\n"}),
    ({}, "echo yo >> a.txt", "", {"a.txt": "yo\n"}),
])
def test_step(files, cmd, out, after):
    state = S(files)
    o, new = sim.step(state, cmd)
    assert o == out
    assert new == S(after)
    assert state == S(files), "input state must not be mutated"


@pytest.mark.parametrize("cmd", [
    "", "ls -l", "pwd x", "touch", "touch a b", "cat", "echo", "echo > a",
    "echo hi >", "echo hi > a b", "rm a", "echo  hi", "echo hi > ../a", "touch .",
    'echo "a b"', "echo $x",
])
def test_rejects_bad_commands(cmd):
    with pytest.raises(sim.SimError):
        sim.step(S(), cmd)


def test_caps():
    caps = Caps(max_files=1, max_name=5, max_lines=1, max_chars=5)
    with pytest.raises(CapError):
        sim.step(S({"a": ""}), "touch b", caps)
    with pytest.raises(CapError):
        sim.step(S(), "touch toolong.txt", caps)
    with pytest.raises(CapError):
        sim.step(S({"a": "x\n"}), "echo y >> a", caps)
    with pytest.raises(CapError):
        sim.step(S(), "echo abcdef > a", caps)
    sim.step(S(), "echo ab > a", caps)


def test_classify():
    assert sim.classify(S(), "ls") == "ls_empty"
    assert sim.classify(S({"a": ""}), "ls") == "ls_nonempty"
    assert sim.classify(S(), "touch a") == "touch_new"
    assert sim.classify(S({"a": ""}), "touch a") == "touch_existing"
    assert sim.classify(S(), "cat a") == "cat_missing"
    assert sim.classify(S({"a": ""}), "cat a") == "cat_empty"
    assert sim.classify(S({"a": "x\n"}), "cat a") == "cat_ok"
    assert sim.classify(S(), "echo hi > a") == "write_new"
    assert sim.classify(S({"a": ""}), "echo hi > a") == "overwrite"
    assert sim.classify(S(), "echo hi >> a") == "append_new"
    assert sim.classify(S({"a": ""}), "echo hi >> a") == "append_existing"
    assert sim.classify(S(), "echo hi") == "echo"
    assert sim.classify(S(), "pwd") == "pwd"
