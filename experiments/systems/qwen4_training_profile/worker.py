"""Resident Qwen 4 training worker for profiling and optimization trials.

The trainer builds everything as for a real run (model, PEFT, checkpointing,
packing runtime, canaries, optimizer). The worker then takes over its update
step: the first ``stash`` logical batches are recorded without training (the
step returns a zero loss and no gradients, so nothing changes), and on the
last one the worker serves snippets from a queue directory instead of
training. Each snippet ``<name>.py`` runs in one persistent namespace holding
``trainer``, ``model``, ``batches`` and ``update`` (the original logical-batch
step); its output goes to ``<name>.log`` and a status line to ``<name>.done``.
A snippet that sets ``stop = True`` ends the process.
"""

from __future__ import annotations

import contextlib
import json
import os
import time
import traceback
from pathlib import Path
from typing import Any

QUEUE_ENV = "GLEIPNIR_QWEN4_WORKER"
STASH_ENV = "GLEIPNIR_QWEN4_WORKER_STASH"


def serve(queue: Path, namespace: dict[str, Any]) -> None:
    import torch

    queue.mkdir(parents=True, exist_ok=True)
    (queue / "worker.json").write_text(
        json.dumps({"pid": os.getpid(), "started": time.time()}) + "\n"
    )
    print(f"qwen4_worker serving {queue} pid={os.getpid()}", flush=True)
    while not namespace.get("stop"):
        pending = sorted(
            path
            for path in queue.glob("*.py")
            if not path.with_suffix(".done").exists()
        )
        if not pending:
            (queue / "heartbeat").write_text(f"{time.time()}\n")
            time.sleep(1.0)
            continue
        snippet = pending[0]
        started = time.time()
        status = "ok"
        with (
            snippet.with_suffix(".log").open("w", buffering=1) as log,
            contextlib.redirect_stdout(log),
            contextlib.redirect_stderr(log),
        ):
            try:
                code = compile(snippet.read_text(), str(snippet), "exec")
                exec(code, namespace)
            except BaseException:  # noqa: BLE001 - report and keep serving
                status = "error"
                traceback.print_exc()
                namespace.pop("stop", None)
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
        snippet.with_suffix(".done").write_text(
            json.dumps({"status": status, "seconds": time.time() - started}) + "\n"
        )
    print("qwen4_worker stopped", flush=True)


def install() -> bool:
    """Take over the adaptive update step when the worker is requested."""
    queue = os.environ.get(QUEUE_ENV)
    if not queue:
        return False
    import torch

    from gleipnir.training import adaptive_microbatching as module

    original = module.AdaptiveMicrobatchTrainerMixin.training_step
    stash = int(os.environ.get(STASH_ENV, "10"))
    batches: list[Any] = []

    def training_step(self, model, inputs, num_items_in_batch=None):
        batches.append(inputs)
        if len(batches) < stash:
            return torch.zeros((), device=self.args.device)
        namespace = {
            "__name__": "qwen4_worker",
            "trainer": self,
            "model": model,
            "batches": list(batches),
            "update": original,
        }
        serve(Path(queue), namespace)
        raise SystemExit(0)

    module.AdaptiveMicrobatchTrainerMixin.training_step = training_step
    return True
