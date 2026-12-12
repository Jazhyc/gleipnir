"""The prefill admission scheduler on the B200 stack's corrected pooling scheduler.

The B200 stack serves through `Vllm031PoolingScheduler`
(`gleipnir.serving.stack.scheduler`), which carries a source-bound correction
of vLLM 0.31's pooling scheduler. This class adds `PrefillScheduler`'s
admission policies on top of it, so neither file changes: `PrefillScheduler`
reorders the waiting queue and calls `super()`, which runs the corrected
scheduler. Pass it as `--scheduler-cls` with the same environment as
`PrefillScheduler`.
"""

from __future__ import annotations

from gleipnir.serving.prefill_scheduler import PrefillScheduler
from gleipnir.serving.stack.scheduler import Vllm031PoolingScheduler


class PoolingPrefillScheduler(PrefillScheduler, Vllm031PoolingScheduler):
    pass
