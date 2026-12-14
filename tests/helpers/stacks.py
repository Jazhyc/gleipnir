"""Markers for tests bound to one of the lock's two dependency stacks.

``serve`` (the default group) is vLLM 0.31 with Transformers 5.14.1, which the
Gleipnir 1 Qwen3.5/3.8 code was written and validated against; ``train`` is
Qwen 4 training on Transformers 5.27 (see ``pyproject.toml``).
"""

from importlib.metadata import version

import pytest

SERVE_TRANSFORMERS = "5.14.1"

requires_serve_stack = pytest.mark.skipif(
    version("transformers") != SERVE_TRANSFORMERS,
    reason=(
        f"Qwen3.5 code tested against the serve stack's Transformers "
        f"{SERVE_TRANSFORMERS} (uv sync --locked)"
    ),
)
