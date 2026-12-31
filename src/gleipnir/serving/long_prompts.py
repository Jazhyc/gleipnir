"""Cheaper handling of long prompts in vLLM 0.36, with the same results.

A cached prompt of a million tokens spent about 250 ms on the CPU, mostly in loops
over a Python list of its ids. `install` replaces five of them; each replacement
returns to vLLM's own code for anything but a plain text prompt:

- `validate_token_ids` checks the range on an int32 array, which
- `_with_packed_prompt` then sends to the engine instead of building it again;
- `hash_block_tokens` hashes a block's bytes instead of a pickled tuple of ints
  (other hash values, same matches; an SSD cache written before is not found);
- `init_prefill_positions` takes a text prompt's three identical position rows
  (0, 1, 2, ...) from one shared array;
- the detokenizer keeps its copy of the prompt as an int32 array.

The engine process is forked from the server's, so it inherits them.
"""

from __future__ import annotations

import hashlib
import pickle
from array import array
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

LONG = 4096  # shorter prompts keep vLLM's path: nothing to gain


class PackedPrompt:
    """The last checked prompt as an int32 array, kept until it is sent."""

    def __init__(self) -> None:
        self._ids: list[int] | None = None
        self._array: np.ndarray | None = None

    def pack(self, ids: list[int] | array) -> np.ndarray:
        """Raises OverflowError for an id beyond 32 bits."""
        if isinstance(ids, array):  # parsed as int32 already: no copy
            return np.frombuffer(ids, dtype=np.int32)
        if self._ids is not ids or len(self._array) != len(ids):
            self._array = np.frombuffer(array("i", ids), dtype=np.int32)
            self._ids = ids
        return self._array

    def take(self, ids: list[int] | array) -> np.ndarray:
        packed = self.pack(ids)
        self._ids = self._array = None
        return packed


class Positions:
    """0, 1, 2, ... as far as any prompt so far needed; never written to."""

    def __init__(self) -> None:
        self._row = np.arange(0, dtype=np.int32)

    def __call__(self, count: int) -> np.ndarray:
        if count > len(self._row):
            self._row = np.arange(max(count, 2 * len(self._row)), dtype=np.int32)
            self._row.flags.writeable = False
        return self._row[:count]


def block_hasher(original: Callable, sha256: Callable, none_hash: Callable) -> Callable:
    """`hash_block_tokens` over the raw int32 ids of a block."""

    def hash_block_tokens(
        hash_function: Callable,
        parent: bytes | None,
        tokens: Sequence[int],
        extra_keys: tuple[Any, ...] | None = None,
    ) -> bytes:
        if hash_function is not sha256 or not isinstance(tokens, array):
            return original(hash_function, parent, tokens, extra_keys)
        # Parent and block have fixed lengths, so extra keys cannot be mistaken
        # for tokens.
        digest = hashlib.sha256(parent or none_hash())
        digest.update(tokens)
        if extra_keys is not None:
            digest.update(pickle.dumps(extra_keys, protocol=pickle.HIGHEST_PROTOCOL))
        return digest.digest()

    return hash_block_tokens


def range_check(original: Callable, prompt: PackedPrompt) -> Callable:
    """`validate_token_ids` that shows vLLM only the smallest and largest id."""

    def validate_token_ids(self, token_ids, *, parameter=None):
        if isinstance(token_ids, (list, array)) and len(token_ids) >= LONG:
            try:
                packed = prompt.pack(token_ids)
            except (OverflowError, TypeError):
                pass  # vLLM words the error
            else:
                token_ids = [int(packed.min()), int(packed.max())]
        return original(self, token_ids, parameter=parameter)

    return validate_token_ids


def text_positions(original: Callable, positions: Positions) -> Callable:
    """`init_prefill_positions` for prompts without images or video."""

    def init_prefill_positions(
        self, req_idx, model, prefill_token_ids, mm_features, position_delta=None
    ):
        if mm_features or position_delta is not None:
            return original(
                self, req_idx, model, prefill_token_ids, mm_features, position_delta
            )
        self.prefill_delta.np[req_idx] = 0
        row = positions(len(prefill_token_ids))
        for i in range(self.num_dims):
            self.prefill_positions.stage_write(self.num_dims * req_idx + i, 0, row)

    return init_prefill_positions


def install() -> None:
    import msgspec
    from vllm.renderers.base import BaseRenderer
    from vllm.utils.hashing import sha256
    from vllm.v1.core import kv_cache_utils
    from vllm.v1.engine import core_client
    from vllm.v1.engine.detokenizer import (
        IncrementalDetokenizer,
        SlowIncrementalDetokenizer,
    )
    from vllm.v1.token_buffer import TokenBuffer
    from vllm.v1.worker.gpu.mm.rope import RopeState

    prompt = PackedPrompt()
    pack = core_client._with_packed_prompt

    def with_packed_prompt(request):
        ids = request.prompt_token_ids
        if not isinstance(ids, (list, array)) or len(ids) < LONG:
            return pack(request)
        return msgspec.structs.replace(request, prompt_token_ids=prompt.take(ids))

    start = IncrementalDetokenizer.__init__

    def start_with_buffer(self):
        start(self)
        if isinstance(self, SlowIncrementalDetokenizer):
            self.token_ids = TokenBuffer()

    IncrementalDetokenizer.__init__ = start_with_buffer
    core_client._with_packed_prompt = with_packed_prompt
    BaseRenderer.validate_token_ids = range_check(
        BaseRenderer.validate_token_ids, prompt
    )
    kv_cache_utils.hash_block_tokens = block_hasher(
        kv_cache_utils.hash_block_tokens, sha256, lambda: kv_cache_utils.NONE_HASH
    )
    RopeState.init_prefill_positions = text_positions(
        RopeState.init_prefill_positions, Positions()
    )
