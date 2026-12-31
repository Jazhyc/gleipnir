"""The compiled id parser agrees with Python's, and refuses what it must."""

import json
import random
import shutil

import pytest

from gleipnir.serving import gleipnir2_server as server
from gleipnir.serving import token_ids


@pytest.fixture(autouse=True)
def built(tmp_path, monkeypatch):
    if not shutil.which("g++"):
        pytest.skip("no compiler")
    monkeypatch.setattr(token_ids, "LIBRARY", tmp_path / "ids.so")
    token_ids.build()
    token_ids.parser.cache_clear()
    yield
    token_ids.parser.cache_clear()


def test_matches_json_for_every_layout():
    rng = random.Random(0)
    for count in (1, 2, 3, 1000):
        ids = [rng.randrange(10 ** rng.randrange(1, 10)) for _ in range(count)]
        ids[-1] = 2**31 - 1
        for layout in ({}, {"separators": (",", ":")}, {"indent": 2}):
            for order in (("model", "prompt"), ("prompt", "model")):
                body = {"model": "monitor", "prompt": ids}
                body = json.dumps({k: body[k] for k in order}, **layout).encode()
                rest, found = token_ids.split_ids(body)
                assert found.tolist() == ids
                assert json.loads(rest) == {"model": "monitor", "prompt": [0]}


@pytest.mark.parametrize(
    "array",
    ["[]", "[ ]", "[-1]", "[1.0]", "[1e3]", "[01]", "[00]", "[2147483648]", "[1,]",
     "[,1]", "[1 2]", "[1,,2]", "[true]", "[null]", '["1"]', "[[1]]", "[1],[2]",
     "[99999999999999999999999]", "[1", "1]", "[1]]"],
)  # fmt: skip
def test_leaves_everything_else_to_the_general_parser(array):
    body = f'{{"prompt": {array}}}'.encode()
    assert token_ids.split_ids(body) is None


def test_random_bytes_are_read_as_json_or_not_at_all():
    rng = random.Random(1)
    accepted = 0
    for _ in range(30_000):
        text = "[" + "".join(rng.choices("0123, ]", k=rng.randrange(1, 8))) + "]"
        found = token_ids.split_ids(text.encode())
        if found:
            assert json.loads(text) == found[1].tolist()
            accepted += 1
        else:
            try:
                value = json.loads(text)
            except json.JSONDecodeError:
                continue
            assert value == []
    assert accepted > 100


def test_brackets_in_strings_do_not_change_the_request(monkeypatch):
    pytest.importorskip("msgspec")  # in the serve environment
    monkeypatch.setattr(token_ids, "LONG", 0)
    decode = server.decode_request
    assert decode(b'{"prompt": [1, 2], "model": "m"}').prompt.tolist() == [1, 2]
    for body in (
        {"model": "[1, 2]", "prompt": "x"},
        {"model": "[1]", "prompt": [3]},
        {"prompt": [3], "model": "]"},
        {"prompt": "a [1] b"},
    ):
        request = decode(json.dumps(body).encode())
        assert request.prompt == body["prompt"]
        assert request.model == body.get("model", "monitor")
