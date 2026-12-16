"""Start a Qwen 4 training job, or the resident worker, on the Pod.

Jobs start from the bring-up's selected arm (``runs-fla-tilelang``: FLA for
Gated DeltaNet, ART's TileLang QSA, PEFT's expert weight delta, every layer
checkpointed) and change only what ``--set key=<json>`` names.

    python -m experiments.systems.qwen4_training_profile.run train baseline
    python -m experiments.systems.qwen4_training_profile.run worker w0
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from gleipnir.campaigns.training_command import training_command
from gleipnir.repository import repo_root
from gleipnir.training.backends.flashqla import flashqla_environment

ROOT = repo_root(__file__)
SOURCE = ROOT / "results/qwen4_training_bringup/jobs.jsonl"
SOURCE_JOB = "runs-fla-tilelang"
OUTPUT = ROOT / "results/qwen4_training_profile"
LOGS = ROOT / "logs/runpod/qwen4_training_profile"


def base_job() -> dict:
    jobs = [json.loads(line) for line in SOURCE.read_text().splitlines() if line]
    (job,) = [job for job in jobs if job["job_name"] == SOURCE_JOB]
    return job


def make_job(name: str, overrides: dict) -> dict:
    out = OUTPUT / "runs" / name
    return {
        **base_job(),
        "job_name": f"profile-{name}",
        "output_dir": str(out),
        "causal_adapter_dir": str(out / "causal_adapter"),
        "model_dir": str(out / "model"),
        "hydra_log_dir": str(LOGS.relative_to(ROOT) / "hydra"),
        **overrides,
    }


def environment(job: dict, worker_queue: Path | None) -> dict[str, str]:
    env = {
        **os.environ,
        "HF_HOME": "/root/hf-qwen4",
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "PYTHONPATH": f"{ROOT / 'src'}:{ROOT}",
        "PYTHONUNBUFFERED": "1",
        "WANDB_MODE": "disabled",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        # FLA's default Triton kernels, as in every Qwen3.5/3.8/4 recipe.
        "FLA_DISABLE_BACKEND_DISPATCH": "1",
        # Transformers would otherwise swap in Hub kernels on train()/eval().
        "USE_HUB_KERNELS": "0",
        **job.get("extra_env", {}),
    }
    if worker_queue is not None:
        env["GLEIPNIR_QWEN4_WORKER"] = str(worker_queue)
    # TileLang (for ART's QSA kernel) lives in the isolated FlashQLA target.
    return flashqla_environment(env)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("mode", choices=("train", "worker"))
    parser.add_argument("name")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=JSON")
    parser.add_argument(
        "--override",
        action="append",
        default=[],
        metavar="HYDRA",
        help="a trainer override the job keys do not cover",
    )
    args = parser.parse_args()
    overrides = {}
    for item in args.set:
        key, value = item.split("=", 1)
        overrides[key] = json.loads(value)
    job = make_job(args.name, overrides)
    command = training_command(job)
    if Path(command[1]).name != "train_student_sft.py":
        raise RuntimeError(f"unexpected trainer command {command[:2]}")
    command = [
        sys.executable,
        "-m",
        "experiments.systems.qwen4_training_profile.launch",
        *command[2:],
        *args.override,
    ]
    queue = OUTPUT / "queue" / args.name if args.mode == "worker" else None
    Path(job["output_dir"]).mkdir(parents=True, exist_ok=True)
    LOGS.mkdir(parents=True, exist_ok=True)
    (Path(job["output_dir"]) / "command.json").write_text(
        json.dumps({"job": job, "command": command, "mode": args.mode}, indent=2) + "\n"
    )
    log = LOGS / f"{args.mode}-{args.name}.log"
    started = time.time()
    print(f"job_start {args.name} {time.strftime('%FT%TZ', time.gmtime())} log={log}")
    with log.open("w") as handle:
        code = subprocess.run(
            command,
            cwd=ROOT,
            env=environment(job, queue),
            stdout=handle,
            stderr=handle,
        ).returncode
    print(f"job_done {args.name} exit={code} seconds={time.time() - started:.0f}")
    raise SystemExit(code)


if __name__ == "__main__":
    main()
