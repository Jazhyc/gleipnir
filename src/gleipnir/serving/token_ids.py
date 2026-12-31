"""Read a request's token ids straight into an int32 array.

A Python list holds one object per id: at a million tokens, building it from JSON
and packing it again took about 45 ms; `token_ids.cpp` takes about 8. Compile it with
``python -m gleipnir.serving.token_ids`` (the image does). Without the library, or for
a body it does not cover, the server parses the request as before.
"""

from __future__ import annotations

import ctypes
import subprocess
from functools import cache
from pathlib import Path

import numpy as np

SOURCE = Path(__file__).with_name("token_ids.cpp")
LIBRARY = Path(__file__).with_name("_token_ids.so")
LONG = 32_768  # bytes; shorter bodies gain nothing


def build() -> Path:
    command = ["g++", "-O3", "-shared", "-fPIC", "-o", str(LIBRARY), str(SOURCE)]
    subprocess.run(command, check=True)
    return LIBRARY


@cache
def parser():
    """The compiled function, or None when it was not built."""
    if not LIBRARY.exists():
        return None
    function = ctypes.CDLL(str(LIBRARY)).gleipnir_parse_ids
    function.restype = ctypes.c_long
    function.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]
    return function


def split_ids(body: bytes) -> tuple[bytes, np.ndarray] | None:
    """``body`` with its array of ids replaced by ``[0]``, and the ids.

    None unless everything from the first ``[`` to the last ``]`` is one array of
    ids. If the shortened body then has a list as its prompt, that was the array: a
    list elsewhere, or brackets inside a string, would have put a quote between them.
    """
    parse = parser()
    start, stop = body.find(b"["), body.rfind(b"]") + 1
    if parse is None or start < 0 or stop <= start:
        return None
    size = stop - start
    ids = np.empty(size // 2 + 1, dtype=np.int32)
    address = ctypes.cast(ctypes.c_char_p(body), ctypes.c_void_p).value + start
    count = parse(address, size, ids.ctypes.data)
    if count < 0:
        return None
    return body[:start] + b"[0]" + body[stop:], ids[:count]


if __name__ == "__main__":
    print(build())
