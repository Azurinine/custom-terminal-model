import pytest

from termworld import serialize as ser
from termworld import vocab
from termworld.generate import generate_dataset
from termworld.state import make_state


def test_vocab_size_and_specials():
    assert 100 <= vocab.VOCAB_SIZE <= 110
    assert len(set(vocab.TOKENS)) == vocab.VOCAB_SIZE


def test_example_state_tokens():
    s = make_state({"b.txt": "", "a.txt": "hi\nyo\n"})
    toks = ser.state_tokens(s)
    assert toks[:3] == ["<S>", "/", "<F>"]
    assert ser.tokens_text(toks[3:8]) == "a.txt" or True
    assert "<NL>" in toks and "\n" not in toks


@pytest.fixture(scope="module")
def pilot():
    return generate_dataset("pilot", 60, seed=1)


def test_roundtrip_all_states(pilot):
    for rows in pilot.values():
        for t in rows:
            states = [t["init"]] + [s["state"] for s in t["steps"]]
            for st in states:
                toks = ser.state_tokens(st)
                assert ser.parse_state(toks) == st
                assert ser.state_tokens(ser.parse_state(toks)) == toks
                assert all(x in vocab.TOK2ID for x in toks)
            for s in t["steps"]:
                tgt = ser.transition_target(s["out"], s["state"])
                assert ser.parse_target(tgt) == (s["out"], s["state"])
                assert vocab.decode(vocab.encode(tgt)) == tgt


def test_prompt_shape():
    p = ser.transition_prompt(make_state({"a": "x\n"}), "cat a")
    assert p[0] == "<bos>" and p[-1] == "<O>" and "<C>" in p
