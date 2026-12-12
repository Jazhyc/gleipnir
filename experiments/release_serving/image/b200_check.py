"""Validate the image's B200 path: launches, smoke tests, receipts, refusals.

Run inside the image on a B200 (a Runpod Pod started from it), from its
repository with the serving interpreter, after
``experiments.release_serving.fetch`` has placed both checkpoints:

    PYTHONPATH=src:. python -m experiments.release_serving.image.b200_check \\
        --session b200val01 --models /models

The cases are the H100 check's (``image/h100_check.py``) on the B200 stack,
plus ``--native-rope`` launches whose synthetic identity scores must equal
image 1.0's B200 rows, and launches that record the YaRN identity rows as the
new reference. Docker is not available in a Pod, so the cases that need a
container limit are left to the H100 check (the sizing code is shared). The
cases and their pass conditions are frozen in
``experiments/release_serving/README.md``.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from experiments.release_serving.image import h100_check
from experiments.release_serving.image.h100_check import LENGTHS, Case
from experiments.release_serving.targets import CONTEXT_LIMIT, ROOT, YARN_CONTEXT

# Image 1.0's B200 identity rows (fresh-Pod check), which 1.2 reproduced.
REFERENCE = ROOT / "results/release_serving/image10/fresh"
MODELS = ("4b", "27b")


def cases(offload_gib: float, too_big_gib: float) -> list[Case]:
    """Refusals, then per model: native RoPE, YaRN, protect, protect + auto tier."""
    tier = f"{offload_gib:g}"
    selected = [
        Case(
            "refuse_offload_without_prefix",
            "4b",
            ("--kv-offload-gib", tier),
            refuse="need --prefix-caching",
        ),
        Case(
            "refuse_offload_over_memory",
            "4b",
            ("--prefix-caching", "--kv-offload-gib", f"{too_big_gib:g}"),
            refuse="available host memory",
        ),
    ]
    for model in MODELS:
        selected += [
            Case(f"{model}_native", model, ("--native-rope",)),
            Case(f"{model}_default", model, smoke=("--long-tokens", *LENGTHS)),
            Case(
                f"{model}_protect",
                model,
                ("--prefix-caching",),
                ("--prefix-caching",),
                burst=True,
            ),
            Case(
                f"{model}_offload_auto",
                model,
                ("--prefix-caching", "--kv-offload-gib", "auto"),
                ("--prefix-caching", "--offload"),
                burst=True,
            ),
        ]
    return selected


def receipts(case: Case, state: Path) -> tuple[dict, list[str]]:
    directory = state / case.model
    found = {
        name: json.loads((directory / f"{name}.json").read_text())
        for name in ("command", "tokenizer", "frontend", "scheduler", "offload")
        if (directory / f"{name}.json").is_file()
    }
    problems = []
    command = found.get("command", {}).get("command", [])
    limit = command[command.index("--max-model-len") + 1] if command else None
    overrides = command[command.index("--hf-overrides") + 1] if command else ""
    yarn = '"rope_type": "yarn"' in overrides
    if "--native-rope" in case.serve:
        if limit != str(CONTEXT_LIMIT) or yarn:
            problems.append(f"not served with native RoPE to {CONTEXT_LIMIT} tokens")
    elif limit != str(YARN_CONTEXT) or not yarn:
        problems.append(f"not served with YaRN to {YARN_CONTEXT} tokens")
    if "gigatoken_native" not in json.dumps(found.get("tokenizer", {})):
        problems.append("Gigatoken was not the effective tokenizer")
    if "--prefix-caching" in case.serve:  # protect is the default there
        scheduler = found.get("scheduler", {})
        offload = "--kv-offload-gib" in case.serve
        problems += [
            message
            for failed, message in (
                (scheduler.get("policy") != "protect", "scheduler not protect"),
                (scheduler.get("max_num_seqs") != 1, "scheduler not one at a time"),
                (scheduler.get("orderings", 0) < 1, "scheduler never reordered"),
                (scheduler.get("host_tier") is not offload, "host tier mismatch"),
            )
            if failed
        ]
        worker = command[command.index("--scheduler-cls") + 1] if command else ""
        if not worker.endswith("PoolingPrefillScheduler"):
            problems.append(f"scheduler class {worker}")
    if "--kv-offload-gib" in case.serve and "offload" not in found:
        problems.append("no offload receipt")
    return found, problems


def identity(out: Path):
    """Native RoPE must reproduce 1.0's rows; YaRN rows become the reference."""

    def run(case: Case) -> list[str]:
        if case.name not in {f"{m}_{k}" for m in MODELS for k in ("native", "default")}:
            return []
        command = [
            sys.executable,
            "-m",
            "experiments.release_serving.image.identity",
            "--port",
            str(h100_check.PORT),
            "--output",
            str(out / f"{case.name}_identity.jsonl"),
        ]
        if case.name.endswith("_native"):
            command += ["--compare", str(REFERENCE / f"{case.model}_default.jsonl")]
        done = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
        (out / f"{case.name}_identity.log").write_text(done.stdout + done.stderr)
        return [] if done.returncode == 0 else [f"identity: {done.stderr[-300:]}"]

    return run


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", required=True)
    parser.add_argument("--models", type=Path, default=Path("/models"))
    parser.add_argument("--offload-gib", type=float, default=64.0)
    parser.add_argument("--only", nargs="+", help="case names to run")
    parser.add_argument("--platform", default="runpod", help="log directory name")
    args = parser.parse_args()
    out = ROOT / "results/release_serving" / args.session
    logs = ROOT / "logs" / args.platform / "release_serving" / args.session
    out.mkdir(parents=True, exist_ok=False)
    logs.mkdir(parents=True, exist_ok=True)
    state = h100_check.STATE
    for model in MODELS:
        (state / model).mkdir(parents=True, exist_ok=True)
    machine = h100_check.host()
    (out / "host.json").write_text(json.dumps(machine, indent=2) + "\n")
    selected = cases(args.offload_gib, machine["mem_available_gib"] + 16)
    if args.only:
        selected = [c for c in selected if c.name in args.only]
    results = []
    for case in selected:
        result = h100_check.run_case(
            case,
            None,
            state,
            args.models,
            out,
            logs,
            check=receipts,
            after_smoke=identity(out),
        )
        results.append({"case": case.name, "passed": result["passed"]})
        print(f"{case.name}: {'PASS' if result['passed'] else 'FAIL'}", flush=True)
    summary = {"host": machine, "cases": results}
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("B200_CHECK_DONE", all(r["passed"] for r in results), flush=True)


if __name__ == "__main__":
    main()
