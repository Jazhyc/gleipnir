"""Run frozen Qwen 4 bring-up jobs one after another on the Pod.

Each job runs the shared trainer command; the FlashQLA arm imports the
isolated FlashQLA target. A job's stdout/stderr go to its own log, and a
nonzero exit stops the sequence.

    python -m experiments.systems.qwen4_training_bringup.run_gpu \
        --jobs results/qwen4_training_bringup/preflight_jobs.jsonl preflight-fla
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from pathlib import Path

from gleipnir.campaigns.training_command import training_command
from gleipnir.repository import repo_root
from gleipnir.training.backends.flashqla import flashqla_environment

ROOT = repo_root(__file__)
LOGS = ROOT / "logs/runpod/qwen4_training_bringup"


def environment(job: dict) -> dict[str, str]:
    env = {
        **os.environ,
        "HF_HOME": "/root/hf-qwen4",
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "PYTHONPATH": f"{ROOT / 'src'}:{ROOT}",
        "PYTHONUNBUFFERED": "1",
        "WANDB_MODE": "disabled",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        # FLA's default Triton kernels, never its optional TileLang backends
        # (importable in the FlashQLA arm), as in every Qwen3.5/3.8 recipe.
        "FLA_DISABLE_BACKEND_DISPATCH": "1",
        # Transformers would otherwise swap in downloaded Hub kernels whenever
        # the model switches between train() and eval().
        "USE_HUB_KERNELS": "0",
    }
    # The isolated FlashQLA install also carries the TileLang that ART's QSA
    # kernel compiles with.
    if (
        job["gated_delta_backend"] == "flashqla"
        or job.get("qsa_attention_backend") == "tilelang_qsa"
    ):
        return flashqla_environment(env)
    return env


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--jobs", type=Path, required=True)
    parser.add_argument("names", nargs="+")
    args = parser.parse_args()
    jobs = {
        job["job_name"]: job
        for job in map(json.loads, args.jobs.read_text().splitlines())
    }
    LOGS.mkdir(parents=True, exist_ok=True)
    for name in args.names:
        job = jobs[name]
        command = training_command(job)
        Path(job["output_dir"]).mkdir(parents=True, exist_ok=True)
        (Path(job["output_dir"]) / "command.json").write_text(
            json.dumps({"job": job, "command": command}, indent=2) + "\n"
        )
        started = time.time()
        print(f"job_start {name} {time.strftime('%FT%TZ', time.gmtime())}", flush=True)
        with (LOGS / f"{name}.log").open("w") as log:
            code = subprocess.run(
                command, cwd=ROOT, env=environment(job), stdout=log, stderr=log
            ).returncode
        print(f"job_done {name} exit={code} seconds={time.time() - started:.0f}")
        if code:
            raise SystemExit(code)
    print("JOBS_DONE", flush=True)


if __name__ == "__main__":
    main()
