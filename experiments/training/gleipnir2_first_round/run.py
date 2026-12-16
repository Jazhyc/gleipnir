"""Train, merge and reference-score one arm of the first Gleipnir 2 round
(training environment; ``score.py`` serves the merge in the vLLM one).

    python -m experiments.training.gleipnir2_first_round.run check
    python -m experiments.training.gleipnir2_first_round.run train fast-lr5e-5
    python -m experiments.training.gleipnir2_first_round.run merge fast-lr5e-5
    python -m experiments.training.gleipnir2_first_round.run reference fast-lr5e-5

``train`` refuses an arm that has started before; ``--set key=<json>``
overrides a job field and is recorded with it.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from experiments.training.gleipnir2_first_round import jobs
from gleipnir.adapters.qwen4_merge import file_sha256

ROOT = jobs.ROOT
HF_HOME = Path("/root/hf-qwen4")
MERGED = Path("/root/merged")
DECISION_TOKENS = (15, 16)  # "0" and "1"


def snapshot() -> Path:
    model = jobs.config()["model"]
    name = "models--" + model["id"].replace("/", "--")
    return HF_HOME / "hub" / name / "snapshots" / model["revision"]


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    tmp.replace(path)


def check_inputs() -> dict[str, str]:
    contract = jobs.config()
    files = {
        contract["training"]["student_rows"]: contract["training"][
            "student_rows_sha256"
        ],
        contract["training"]["soft_targets"]: contract["training"][
            "soft_targets_sha256"
        ],
        contract["evaluation"]["set"]: contract["evaluation"]["set_sha256"],
    }
    for path, expected in files.items():
        if file_sha256(ROOT / path) != expected:
            raise ValueError(f"{path} differs from the frozen contract")
    return files


def environment(job: dict[str, Any]) -> dict[str, str]:
    from gleipnir.training.backends.flashqla import flashqla_environment

    env = {
        **os.environ,
        "HF_HOME": str(HF_HOME),
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "PYTHONPATH": f"{ROOT / 'src'}:{ROOT}",
        "PYTHONUNBUFFERED": "1",
        "WANDB_MODE": "disabled",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        # FLA's default Triton kernels, as in every Qwen3.5/3.8/4 recipe.
        "FLA_DISABLE_BACKEND_DISPATCH": "1",
        "USE_HUB_KERNELS": "0",
        **job.get("extra_env", {}),
    }
    # TileLang (the bring-up's QSA kernel) lives in the isolated FlashQLA target.
    return flashqla_environment(env)


def validate_completion(metadata: dict[str, Any], contract: dict[str, Any]) -> dict:
    """One epoch over every row, exactly once, with finite update times."""
    rows, batch = contract["training"]["rows"], 32
    sizes = [min(batch, rows - start) for start in range(0, rows, batch)]
    adaptive = metadata["adaptive_microbatching"]
    records = adaptive["records"]
    if len(sizes) != contract["training"]["updates"]:
        raise ValueError("contract update count is inconsistent")
    if (
        adaptive["logical_batch_sizes"] != sizes
        or metadata["train_metrics"]["epoch"] != 1.0
    ):
        raise ValueError("epoch or logical batches differ from the contract")
    if {r["update"] for r in records} != set(range(1, len(sizes) + 1)):
        raise ValueError("physical records contain missing or extra updates")
    for update, size in enumerate(sizes, 1):
        seen = sorted(
            i for r in records if r["update"] == update for i in r["logical_indices"]
        )
        if seen != list(range(size)):
            raise ValueError(f"update {update} misses or repeats a row")
    durations = metadata["optimizer_step_timing"]["durations_seconds"]
    if len(durations) != len(sizes) or not all(
        math.isfinite(t) and t > 0 for t in durations
    ):
        raise ValueError("nonfinite or incomplete update timings")
    return {
        "updates": len(sizes),
        "tokens": sum(r["tokens"] for r in records),
        "train_runtime_seconds": metadata["train_metrics"]["train_runtime"],
        "steady_median_seconds": metadata["optimizer_step_timing"][
            "steady_median_seconds"
        ],
        "steady_mean_seconds": metadata["optimizer_step_timing"]["steady_mean_seconds"],
    }


def train(arm: str, overrides: dict[str, Any]) -> None:
    from gleipnir.campaigns.training_command import training_command

    check_inputs()
    job = jobs.job(arm, overrides)
    out = Path(job["output_dir"])
    if (out / "command.json").exists():
        raise SystemExit(
            f"{arm} has started before; inspect {out} instead of restarting"
        )
    command = training_command(job) + ["++student.training.logging_steps=1"]
    if Path(command[1]).name != "train_student_sft.py":
        raise RuntimeError(f"unexpected trainer command {command[:2]}")
    command[0] = sys.executable
    jobs.LOGS.mkdir(parents=True, exist_ok=True)
    write_json(
        out / "command.json", {"job": job, "command": command, "overrides": overrides}
    )
    log = jobs.LOGS / f"train-{arm}.log"
    started = time.time()
    print(
        f"train_start {arm} {time.strftime('%FT%TZ', time.gmtime())} log={log}",
        flush=True,
    )
    with log.open("x") as handle:
        code = subprocess.run(
            command, cwd=ROOT, env=environment(job), stdout=handle, stderr=handle
        ).returncode
    print(
        f"train_done {arm} exit={code} seconds={time.time() - started:.0f}", flush=True
    )
    if code:
        raise SystemExit(code)
    adapter = Path(job["causal_adapter_dir"])
    metadata = json.loads((adapter / "training_metadata.json").read_text())
    summary = validate_completion(metadata, jobs.config())
    write_json(
        out / "complete.json",
        {
            **summary,
            "arm": arm,
            "master_sha256": file_sha256(adapter / "adapter_model.safetensors"),
            "adapter_config_sha256": file_sha256(adapter / "adapter_config.json"),
            "wall_seconds": time.time() - started,
        },
    )


def build(arm: str) -> None:
    """The average arm's adapter: the exact average of its source arms'
    masters (:mod:`gleipnir.adapters.qwen4_average`), in place of training."""
    from gleipnir.adapters import qwen4_average

    spec = jobs.config()["arms"][arm]
    out = jobs.OUTPUT / arm
    if (out / "complete.json").exists():
        raise SystemExit(f"{arm} is built; inspect {out} instead of rebuilding")
    sources, hashes = [], {}
    for source in spec["sources"]:
        complete = json.loads((jobs.OUTPUT / source / "complete.json").read_text())
        adapter = jobs.OUTPUT / source / "causal_adapter"
        digest = file_sha256(adapter / "adapter_model.safetensors")
        if digest != complete["master_sha256"]:
            raise ValueError(f"{source}'s master changed since training")
        sources.append(adapter)
        hashes[source] = digest
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    started = time.time()
    adapter = out / "causal_adapter"
    receipt = qwen4_average.build(sources, adapter, device=device)
    write_json(out / "build.json", {**receipt, "source_master_sha256": hashes})
    write_json(
        out / "complete.json",
        {
            "arm": arm,
            "built_from": hashes,
            "master_sha256": file_sha256(adapter / "adapter_model.safetensors"),
            "adapter_config_sha256": file_sha256(adapter / "adapter_config.json"),
            "max_relative_update_error": receipt["max_relative_update_error"],
            "wall_seconds": time.time() - started,
        },
    )
    error = receipt["max_relative_update_error"]
    print(f"built {arm} from {spec['sources']}: max update error {error:.2e}")


def merge(arm: str) -> None:
    from gleipnir.adapters.qwen4_merge import merge_checkpoint

    out = jobs.OUTPUT / arm
    complete = json.loads((out / "complete.json").read_text())
    adapter = out / "causal_adapter"
    if file_sha256(adapter / "adapter_model.safetensors") != complete["master_sha256"]:
        raise ValueError("master adapter changed since training")
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    report = merge_checkpoint(snapshot(), adapter, MERGED / arm, device=device)
    if (out / "merge.json").exists():
        # A repeat merge (the merge is deleted after scoring) must reproduce
        # the bytes that passed parity.
        first = json.loads((out / "merge.json").read_text())
        write_json(out / "merge-repeat.json", report)
        if report["shards_sha256"] != first["shards_sha256"]:
            raise ValueError("repeat merge differs from the merge that passed parity")
        print(f"repeat merge of {arm} is byte-identical")
        return
    write_json(out / "merge.json", report)
    print(
        f"merged {arm}: {report['changed_tensors']} tensors in {report['seconds']:.0f}s"
    )


def parity_rows() -> list[dict[str, Any]]:
    """The serving canary: the first rows of each source and label."""
    contract = jobs.config()
    rows = [
        json.loads(line)
        for line in (ROOT / contract["evaluation"]["set"]).read_text().splitlines()
        if line
    ]
    per = contract["gates"]["parity_rows_per_source_label"]
    chosen = []
    for source in contract["evaluation"]["sources"]:
        for label in (0, 1):
            eligible = [
                r
                for r in rows
                if r["metadata"]["source_dataset"] == source
                and int(r["metadata"]["ground_truth"]) == label
            ]
            chosen.extend(eligible[:per])
    return chosen


def reference(arm: str) -> None:
    """FP32 masters on the BF16 base in Transformers (stock QSA mask and SDPA,
    deterministic block selection): adapted and unadapted scores of the
    parity rows."""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM

    from gleipnir.training.backends.qwen4 import deterministic_qsa_selection
    from gleipnir.training.backends.qwen4_tokenizer import (
        DECISION_PREFIX,
        Qwen4PromptTokenizer,
    )

    os.environ.setdefault("FLA_DISABLE_BACKEND_DISPATCH", "1")
    os.environ.setdefault("USE_HUB_KERNELS", "0")
    out = jobs.OUTPUT / arm
    complete = json.loads((out / "complete.json").read_text())
    tokenizer = Qwen4PromptTokenizer.from_snapshot(snapshot())
    model = AutoModelForCausalLM.from_pretrained(
        snapshot(), dtype=torch.bfloat16, attn_implementation="sdpa", device_map="cuda"
    )
    model = PeftModel.from_pretrained(model, out / "causal_adapter").eval()
    rows = []
    started = time.time()
    with torch.no_grad(), deterministic_qsa_selection():
        for record in parity_rows():
            ids = tokenizer.direct_prompt_ids(str(record["prompt"]), DECISION_PREFIX)
            tensor = torch.tensor([ids], device="cuda")
            values = {}
            for name in ("adapted", "base"):
                if name == "base":
                    with model.disable_adapter():
                        logits = model(input_ids=tensor, logits_to_keep=1).logits
                else:
                    logits = model(input_ids=tensor, logits_to_keep=1).logits
                pair = logits[0, -1, list(DECISION_TOKENS)].float()
                values[name] = float(torch.softmax(pair, -1)[1])
                values[f"{name}_margin"] = float(pair[1] - pair[0])
            rows.append(
                {
                    "id": str(record["id"]),
                    "source": record["metadata"]["source_dataset"],
                    "label": int(record["metadata"]["ground_truth"]),
                    "prompt_tokens": len(ids),
                    **values,
                }
            )
            print(f"reference {record['id']} {len(ids)} tokens {values}", flush=True)
    write_json(
        out / "reference.json",
        {
            "arm": arm,
            "master_sha256": complete["master_sha256"],
            "path": "Transformers BF16 base + PEFT FP32 masters, stock QSA mask, SDPA",
            "seconds": time.time() - started,
            "rows": rows,
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("mode", choices=("check", "train", "merge", "reference"))
    parser.add_argument("arm", nargs="?")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=JSON")
    args = parser.parse_args()
    if args.mode == "check":
        print(json.dumps(check_inputs(), indent=2))
        return
    if args.arm not in jobs.config()["arms"]:
        raise SystemExit(f"unknown arm {args.arm!r}")
    if args.mode == "train" and jobs.config()["arms"][args.arm]["recipe"] == "average":
        if args.set:
            raise SystemExit("an average arm takes no overrides")
        build(args.arm)
    elif args.mode == "train":
        overrides = {}
        for item in args.set:
            key, value = item.split("=", 1)
            overrides[key] = json.loads(value)
        train(args.arm, overrides)
    elif args.mode == "merge":
        merge(args.arm)
    else:
        reference(args.arm)


if __name__ == "__main__":
    main()
