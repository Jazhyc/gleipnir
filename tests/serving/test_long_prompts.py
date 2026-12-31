"""The replacements for vLLM's per-token loops, without vLLM."""

import hashlib
import pickle
from array import array
from types import SimpleNamespace

import numpy as np
import pytest

from gleipnir.serving import long_prompts


def sha256(value):
    return hashlib.sha256(pickle.dumps(value)).digest()


def original_hash(function, parent, tokens, extra=None):
    return function((parent, tuple(tokens), extra))


@pytest.fixture
def hasher():
    return long_prompts.block_hasher(original_hash, sha256, lambda: b"n" * 32)


def test_block_hashes_differ_when_anything_in_them_does(hasher):
    block, parent = array("i", range(64)), b"p" * 32
    other = array("i", [*range(63), 99])
    found = [
        hasher(sha256, parent, block),
        hasher(sha256, parent, other),
        hasher(sha256, b"q" * 32, block),
        hasher(sha256, None, block),
        hasher(sha256, parent, block, ("salt",)),
        hasher(sha256, parent, block, ("pepper",)),
    ]
    assert len(set(found)) == len(found) and {len(h) for h in found} == {32}
    assert hasher(sha256, parent, array("i", range(64))) == found[0]
    assert hasher(sha256, None, block) == hasher(sha256, b"n" * 32, block)


def test_other_hash_functions_and_lists_keep_vllms_hash(hasher):
    block = array("i", range(64))
    assert hasher(repr, None, block) == original_hash(repr, None, block)
    assert hasher(sha256, None, list(block)) == original_hash(sha256, None, block)


def test_range_check_shows_vllm_the_extremes_and_keeps_the_array():
    seen, prompt = [], long_prompts.PackedPrompt()
    check = long_prompts.range_check(
        lambda self, ids, parameter=None: seen.append(ids), prompt
    )
    ids = list(range(5, 5 + long_prompts.LONG))
    check(None, ids)
    check(None, [7, 8])
    check(None, [2**40] * long_prompts.LONG)
    assert seen[:2] == [[5, 4 + long_prompts.LONG], [7, 8]]
    assert len(seen[2]) == long_prompts.LONG  # vLLM refuses it itself
    check(None, ids)
    kept = prompt.pack(ids)
    assert prompt.take(ids) is kept and kept.tolist() == ids
    assert prompt.take(ids) is not kept  # not held after it was sent


def test_text_positions_match_the_general_ones():
    calls, rows = [], {}
    state = SimpleNamespace(
        num_dims=3,
        prefill_delta=SimpleNamespace(np=np.full(4, 9)),
        prefill_positions=SimpleNamespace(
            stage_write=lambda row, start, x: rows.update({row: (start, x.copy())})
        ),
    )
    init = long_prompts.text_positions(
        lambda *args: calls.append(args), long_prompts.Positions()
    )
    for count in (10, 4, 25):
        init(state, 1, None, [0] * count, [])
        assert sorted(rows) == [3, 4, 5]
        for start, row in rows.values():
            assert start == 0 and row.tolist() == list(range(count))
    assert state.prefill_delta.np.tolist() == [9, 0, 9, 9] and not calls
    init(state, 1, None, [0], ["image"])
    init(state, 1, None, [0], [], 3)
    assert len(calls) == 2
