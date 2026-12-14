"""Run the monitor trainer with this experiment's hooks installed.

    python -m experiments.systems.qwen4_training_profile.launch <trainer arguments>

The hooks act only when their environment variables are set (see
``worker.py``); otherwise this is the trainer unchanged.
"""

from __future__ import annotations

import runpy
import sys

from gleipnir.repository import experiment_dir, repo_root

ROOT = repo_root(__file__)


def main() -> None:
    from experiments.systems.qwen4_training_profile import worker

    worker.install()
    # Candidate speed changes for ten-update runs, by name (patches.py).
    import os

    from experiments.systems.qwen4_training_profile import patches

    patches.install_from_env(os.environ.get("GLEIPNIR_QWEN4_PATCHES"))
    script = experiment_dir("deception_distillation", ROOT) / "train_student_sft.py"
    # As if the trainer were run directly: its directory first on sys.path and
    # its own path in argv[0] (Hydra resolves --config-path from it).
    sys.argv = [str(script), *sys.argv[1:]]
    sys.path[0] = str(script.parent)
    runpy.run_path(str(script), run_name="__main__")


if __name__ == "__main__":
    main()
