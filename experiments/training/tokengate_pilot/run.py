"""Train or score the pilot's monitor on two GPUs, one process per stage.

    torchrun --standalone --nproc_per_node=2 -m \
      experiments.training.tokengate_pilot.run train --name ungated [--updates 10]
    ... run score --name ungated --adapter DIR [--per-group 32]
    ... run smoke --name gated-smoke      # gated memory and time, not a screen

``config.json`` is the frozen contract. ``train`` refuses a name that exists.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist

from experiments.training.tokengate_pilot import data
from gleipnir.repository import repo_root

ROOT = repo_root(__file__)
CONFIG = Path(__file__).resolve().parent / "config.json"
OUTPUT = ROOT / "results/tokengate_pilot"
DECISION_TOKENS = (15, 16)  # "0" and "1"
GATE_LAYER = 3
KEEP_RATES = (0.5, 0.25, 0.1, 0.05, 0.02)


def config(overrides: Path | None = None) -> dict[str, Any]:
    """The frozen contract, with the changes a run opts into."""
    contract = json.loads(CONFIG.read_text())
    if overrides is not None:
        changes = json.loads(overrides.read_text())
        for section in ("training", "split", "optimization", "data", "reference"):
            contract[section].update(changes.get(section, {}))
        contract["gate"] = changes.get("gate", {})
    return contract


def student(contract: dict[str, Any]) -> dict[str, Any]:
    """The contract as the trainer's student section, for its validators."""
    return {
        "quantization": {
            "enabled": False,
            "full_bf16_lora": True,
            "mlp_precision": "bf16",
        },
        "model_loader": "causal_lm",
        "finetuning_mode": "lora",
        "attn_implementation": "sdpa",
        "tokenizer_loader": "qwen4_reference",
        "lora": {
            "dropout": 0.0,
            "target_modules": contract["lora"]["target_modules"],
        },
        "training": contract["training"],
    }


def loss(logits: torch.Tensor, rows: list[dict[str, Any]]) -> torch.Tensor:
    """Mean binary cross-entropy against the Kimi soft targets."""
    targets = torch.tensor([r["soft_target"] for r in rows], device=logits.device)
    zero, one = DECISION_TOKENS
    margins = logits[:, one].float() - logits[:, zero].float()
    return torch.nn.functional.binary_cross_entropy_with_logits(margins, targets)


def lora_config(contract: dict[str, Any]) -> Any:
    from peft import LoraConfig

    lora = contract["lora"]
    ratio = lora["lora_alpha"] / lora["r"]
    names, rank = lora["target_parameters"], lora["expert_rank"]
    return LoraConfig(
        r=lora["r"],
        lora_alpha=lora["lora_alpha"],
        lora_dropout=0.0,
        target_modules=lora["target_modules"],
        target_parameters=names,
        rank_pattern=dict.fromkeys(names, rank),
        alpha_pattern=dict.fromkeys(names, ratio * rank),
        task_type="CAUSAL_LM",
    )


def build_stage(
    contract: dict[str, Any], snapshot: Path, link: Any, *, gated: bool, adapter: Any
) -> tuple[Any, dict[str, Any]]:
    """This rank's half of the adapted model. The whole model (78 GiB) is
    loaded and adapted in host memory first, so both halves draw the initial
    adapter the reference run drew; only the half goes to the GPU."""
    from peft import get_peft_model, set_peft_model_state_dict
    from safetensors.torch import load_file
    from transformers import AutoModelForCausalLM

    from gleipnir.training.backends import qwen4
    from gleipnir.training.backends.qwen4_token_gate import (
        GatedStage,
        Qwen4TokenGate,
        split_model,
    )
    from gleipnir.training.bf16_lora import bf16_lora_metadata
    from gleipnir.training.execution_audit import tensor_digest

    training = dict(contract["training"])
    torch.manual_seed(contract["optimization"]["seed"])
    model = AutoModelForCausalLM.from_pretrained(
        snapshot,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
    )
    receipt: dict[str, Any] = {"model": qwen4.configure_loaded_model(model, training)}
    model = get_peft_model(model, lora_config(contract))
    if adapter is not None:
        state = load_file(Path(adapter) / "adapter_model.safetensors")
        result = set_peft_model_state_dict(model, state)
        if result.unexpected_keys:
            raise ValueError(f"adapter keys do not fit: {result.unexpected_keys[:3]}")
    receipt["precision"] = bf16_lora_metadata(model)
    trainable = [p for p in model.parameters() if p.requires_grad]
    receipt["master_sha256"] = tensor_digest(trainable)
    expected = contract["reference"]["initial_master_sha256"]
    receipt["initial_adapter_is_the_reference"] = receipt["master_sha256"] == expected
    model.config.use_cache = False
    gate_layer = contract.get("gate", {}).get("layer", GATE_LAYER)
    gate = Qwen4TokenGate(model, gate_layer) if gated else None
    receipt["gate"] = "fresh" if gate is not None else None
    if gate is not None:
        gate.scorer.centred = contract.get("gate", {}).get("centred", True)
        receipt["gate_centred"] = gate.scorer.centred
        receipt["gate_layer"] = gate_layer
    if gate is not None and adapter is not None:
        saved = Path(adapter) / "token_gate.safetensors"
        if saved.is_file():
            gate.load_state_dict(load_file(saved))
            receipt["gate"] = str(saved)
    first = contract["split"]["first_stage_layers"]
    layers = range(first) if link.rank == 0 else range(first, 40)
    split_model(model, layers)
    if gate is not None:
        gate.keep_layers(layers)
    model.to(torch.cuda.current_device())
    if gate is not None:  # held beside the model, not inside it
        gate.to(torch.cuda.current_device())
    if link.rank != 0:
        training["ngram_table"] = "gpu"  # the table's layer is on the first stage
    receipt["adapted"] = qwen4.configure_adapted_model(model, training)
    model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    model.train()
    del trainable
    torch.cuda.empty_cache()
    receipt["allocated_gib"] = torch.cuda.memory_allocated() / 2**30
    return GatedStage(model, gate, layers), receipt


def gate_settings(contract: dict[str, Any]) -> dict[str, float]:
    """What a run sets of the range that training keep rates are drawn from and
    of the weight for matching pruned to full final states."""
    chosen = contract.get("gate", {})
    out = {}
    if "keep_rates" in chosen:
        out["low_rate"], out["high_rate"] = chosen["keep_rates"]
    if "match_weight" in chosen:
        out["match_weight"] = chosen["match_weight"]
    return out


def load_start(gate: Any, path: str) -> None:
    """Give the gate the scorer that ``predict_check.py`` trained (a path from the
    repository root), centred as it was trained. Only one stage holds a scorer."""
    if gate.scorer is None:
        return
    saved = torch.load(ROOT / path, map_location="cpu", weights_only=True)
    if not saved["readout"].any():
        raise ValueError("the start is an untrained scorer")
    gate.scorer.load_state_dict(saved)
    gate.scorer.centred = True


def fade_in(stage: Any, steps: int, step: int) -> None:
    """Raise the scores' effect on attention from nothing to full over ``steps``
    steps; ``step`` is zero-based and zero ``steps`` leaves it alone."""
    if steps and stage.gate.scorer is not None:
        stage.gate.scorer.strength.fill_(min(1.0, (step + 1) / steps))


def attention_context(gated: bool) -> Any:
    """Route gated layers to the GPU kernel with the bias built in."""
    if not gated:
        return nullcontext()
    from gleipnir.kernels.gated_qsa import gated_qsa
    from gleipnir.training.backends.qwen4_token_gate import gated_attention

    return gated_attention(gated_qsa)


def pipeline(contract: dict[str, Any], stage: Any, link: Any, **gate: Any) -> Any:
    from gleipnir.training.gated_pipeline import GatedPipeline, GateTraining

    optimization = contract["optimization"]
    return GatedPipeline(
        stage,
        loss,
        GateTraining(
            max_packed_tokens=optimization["max_packed_tokens"],
            max_grad_norm=optimization["max_grad_norm"],
            max_in_flight=contract["split"]["max_in_flight"],
            max_in_flight_tokens=contract["split"]["max_in_flight_tokens"],
            seed=optimization["seed"],
            **gate,
        ),
        gated=stage.gate is not None,
        link=link,
        device=torch.device("cuda", torch.cuda.current_device()),
        stream_dtype=torch.bfloat16,
        autocast=torch.bfloat16,
    )


def training_features(contract: dict[str, Any], snapshot: Path) -> list[dict[str, Any]]:
    from gleipnir.adapters.qwen4_merge import file_sha256

    source = contract["data"]
    for name in ("training", "teacher"):
        if file_sha256(ROOT / source[name]) != source[f"{name}_sha256"]:
            raise ValueError(f"the {name} file differs from the contract")
    rows = data.load_rows(ROOT / source["training"], ROOT / source["teacher"])
    if len(rows) != source["rows"]:
        raise ValueError("unexpected row count")
    return data.features(rows, snapshot, workers=20)


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, default=str) + "\n")


def gate_state(stage: Any) -> dict[str, float]:
    """The scorer's running score offset and spread, on the stage that holds it."""
    if stage.gate is None or stage.gate.scorer is None:
        return {}
    scorer = stage.gate.scorer
    return {
        "raw_score_rms": float(scorer.mean_square.sqrt()),
        "raw_score_mean": float(scorer.mean),
        "raw_score_spread": float(scorer.variance.sqrt()),
        "readout_norm": float(scorer.readout.norm()),
        "strength": float(scorer.strength),
    }


def train(args: argparse.Namespace, contract: dict[str, Any], link: Any) -> None:
    from transformers import get_linear_schedule_with_warmup

    from gleipnir.training.gated_pipeline import optimizer_groups, save_adapter

    gated = args.gated
    out = OUTPUT / args.name
    features = training_features(contract, args.snapshot)
    settings = contract["optimization"]
    batches = data.epoch_order(
        len(features), settings["logical_batch"], settings["seed"]
    )
    reference = json.loads((ROOT / contract["reference"]["metadata"]).read_text())
    packs = data.check_reference_packs(
        [len(f["direct_input_ids"]) for f in features],
        batches,
        settings["max_packed_tokens"],
        reference["adaptive_microbatching"]["records"],
    )
    if packs != contract["data"]["packs"]:
        raise ValueError("unexpected pack count")
    known = [x for x in reference["training_state"]["log_history"] if "loss" in x]
    stage, receipt = build_stage(
        contract, args.snapshot, link, gated=gated, adapter=args.adapter
    )
    recipe = contract.get("gate", {}) if gated else {}
    if start := recipe.get("start"):
        if args.adapter is None or receipt["gate"] != "fresh":
            raise ValueError("the trained scorer starts from its own adapter")
        if not recipe.get("centred", True):
            raise ValueError("the trained scorer is centred")
        load_start(stage.gate, start)
        receipt["gate"] = start
    elif recipe.get("fade_in"):
        raise ValueError("only a trained scorer can be faded in")
    groups = optimizer_groups(
        stage,
        lr=settings["learning_rate"],
        gate_lr=args.gate_lr,
        scorer_lr=recipe.get("scorer_learning_rate"),
        weight_decay=settings["weight_decay"],
    )
    optimizer = torch.optim.AdamW(groups)
    total = len(batches)
    scheduler = get_linear_schedule_with_warmup(
        optimizer, math.ceil(settings["warmup_ratio"] * total), total
    )
    chosen = gate_settings(contract) if gated else {}
    run = pipeline(contract, stage, link, **chosen)
    updates = total if args.updates is None else args.updates
    receipt.update(training=contract["training"], split=contract["split"])
    receipt["gate_settings"] = chosen
    receipt["gate_recipe"] = recipe
    receipt["adapter"] = args.adapter
    receipt.update(gated=gated, gate_learning_rate=args.gate_lr if gated else None)
    receipt.update(updates=updates, torch=torch.__version__, stage=link.rank)
    receipt["gpu"] = torch.cuda.get_device_name()
    write_json(out / f"setup-{link.rank}.json", receipt)
    print(f"rank {link.rank} ready: {receipt['allocated_gib']:.1f} GiB", flush=True)
    torch.cuda.reset_peak_memory_stats()
    dist.barrier()
    started = time.time()
    with (out / f"updates-{link.rank}.jsonl").open("x") as log:
        for index in range(updates):
            begin = time.time()
            rate = scheduler.get_last_lr()[0]
            batch = [features[i] for i in batches[index]]
            fade_in(stage, recipe.get("fade_in", 0), index)
            metrics = run.update(batch, index, optimizer, scheduler)
            torch.cuda.synchronize()
            row = {
                "update": index + 1,
                **metrics,
                "learning_rate": rate,
                **gate_state(stage),
                "seconds": time.time() - begin,
                "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
                "peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
                "device_free_gib": torch.cuda.mem_get_info()[0] / 2**30,
                "reference_loss": known[index]["loss"],
                "reference_grad_norm": known[index]["grad_norm"],
            }
            log.write(json.dumps(row) + "\n")
            log.flush()
            if link.rank == 0:
                print(
                    f"update {index + 1}/{updates} loss {row['loss']:.4f} "
                    f"(reference {row['reference_loss']:.4f}) "
                    f"norm {row['grad_norm']:.2f} ({row['reference_grad_norm']:.2f}) "
                    f"{row['seconds']:.1f}s",
                    flush=True,
                )
    seconds = time.time() - started
    if not args.no_save:
        save_adapter(stage, link, out / "adapter")
    if link.rank == 0:
        write_json(out / "complete.json", {"updates": updates, "seconds": seconds})
        print(f"done {updates} updates in {seconds:.0f}s", flush=True)


def sweep(
    contract: dict[str, Any], snapshot: Path, run: Any, link: Any
) -> dict[str, Any]:
    """The plan's keep rates, thresholds that keep the same average share on
    256 training rows, and random blocks at the four highest rates."""
    from gleipnir.training.token_gate import KeepPolicy

    cuts: list[Any] = [None]
    if link.rank == 0:
        settings = contract["optimization"]
        features = training_features(contract, snapshot)
        order = data.epoch_order(
            len(features), settings["logical_batch"], settings["seed"]
        )
        rows = [features[i] for batch in order[:8] for i in batch]
        ranked = run.block_scores(rows).sort(descending=True).values
        cuts[0] = [float(ranked[int(rate * len(ranked))]) for rate in KEEP_RATES]
        print(f"thresholds for {KEEP_RATES}: {cuts[0]}", flush=True)
    dist.broadcast_object_list(cuts, src=0)
    floor = {"min_tokens": 512}
    out = {f"rate-{r}": KeepPolicy(rate=r, **floor) for r in KEEP_RATES}
    for rate, cut in list(zip(KEEP_RATES, cuts[0], strict=True))[1:]:
        # No segment may keep more than four times the target share.
        out[f"threshold-{rate}"] = KeepPolicy(threshold=cut, max_rate=4 * rate, **floor)
    for rate in KEEP_RATES[:4]:
        out[f"random-{rate}"] = KeepPolicy(rate=rate, order="random", **floor)
    return out


def score(args: argparse.Namespace, contract: dict[str, Any], link: Any) -> None:
    from gleipnir.adapters.qwen4_merge import file_sha256

    evaluation = contract["evaluation"]
    path = ROOT / evaluation["set"]
    if file_sha256(path) != evaluation["set_sha256"]:
        raise ValueError("the ID set differs from the contract")
    records = [json.loads(line) for line in path.read_text().splitlines() if line]
    if len(records) != evaluation["rows"]:
        raise ValueError("unexpected ID row count")
    if args.per_group is not None:
        seen: dict[Any, int] = {}
        chosen = []
        for record in records:
            meta = record["metadata"]
            key = (meta["source_dataset"], int(meta["ground_truth"]))
            seen[key] = seen.get(key, 0) + 1
            if seen[key] <= args.per_group:
                chosen.append(record)
        records = chosen
    rows = data.features(
        [(str(r["id"]), str(r["prompt"]), 0.5) for r in records], args.snapshot, 20
    )
    stage, receipt = build_stage(
        contract, args.snapshot, link, gated=args.gated, adapter=args.adapter
    )
    if args.gated and receipt["gate"] == "fresh":
        raise ValueError("gated scoring needs a trained gate beside the adapter")
    run = pipeline(contract, stage, link)
    policies = {"full": None}
    if args.gated:
        policies |= sweep(contract, args.snapshot, run, link)
    started = time.time()

    def report(done: int, packs: int) -> None:
        if done % 50 == 0 and link.rank == 1:
            print(
                f"scored {done}/{packs} packs {time.time() - started:.0f}s", flush=True
            )

    scored = run.score(rows, tuple(policies.values()), report=report)
    if scored is None:
        return
    zero, one = DECISION_TOKENS
    out = OUTPUT / args.name
    out.mkdir(parents=True, exist_ok=True)
    predictions = []
    kept: dict[str, dict[str, Any]] = {}
    for name, column in zip(policies, scored, strict=True):
        margins = [float(r["logits"][one] - r["logits"][zero]) for r in column]
        kept[name] = {
            "policy": policies[name] and vars(policies[name]),
            "margins": margins,
            "kept_tokens": [r["kept_tokens"] for r in column],
        }
    if args.gated:
        sweep_rows = {"ids": [str(r["id"]) for r in records], "policies": kept}
        write_json(
            out / f"sweep-id{'' if args.per_group is None else '-part'}.json",
            sweep_rows,
        )
    for record, row, result in zip(records, rows, scored[0], strict=True):
        margin = float(result["logits"][one] - result["logits"][zero])
        predictions.append(
            {
                "id": str(record["id"]),
                "source": str(record["metadata"]["source_dataset"]),
                "label": int(record["metadata"]["ground_truth"]),
                "score": 1 / (1 + math.exp(-margin)),
                "logit_margin_1_minus_0": margin,
                "prompt_tokens": len(row["direct_input_ids"]),
            }
        )
    suffix = "" if args.per_group is None else f"-first{args.per_group}"
    with (out / f"predictions-id{suffix}.jsonl").open("x") as handle:
        handle.writelines(json.dumps(p) + "\n" for p in predictions)
    write_json(
        out / f"score-id{suffix}.json",
        {
            "rows": len(predictions),
            "seconds": time.time() - started,
            "adapter": str(args.adapter),
            "master_sha256": receipt["master_sha256"],
            "path": "training stack, two stages, BF16 base with FP32 adapter",
        },
    )
    print(f"scored {len(predictions)} rows in {time.time() - started:.0f}s", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("mode", choices=("train", "score", "smoke"))
    parser.add_argument("--name", required=True)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--updates", type=int)
    parser.add_argument("--per-group", type=int)
    parser.add_argument("--gated", action="store_true", help="implied by smoke")
    parser.add_argument("--gate-lr", type=float, default=1e-4)
    parser.add_argument("--no-save", action="store_true")
    parser.add_argument("--overrides", type=Path, help="such as tuned.json")
    args = parser.parse_args()
    args.gated = args.gated or args.mode == "smoke"
    if args.mode == "score" and args.adapter is None:
        raise SystemExit("score needs --adapter")
    from gleipnir.training.distributed import prepare_rank_caches
    from gleipnir.training.gated_pipeline import StageLink
    from gleipnir.training.packed import packed_training_runtime

    contract = config(args.overrides)
    rank = int(os.environ["LOCAL_RANK"])
    prepare_rank_caches(rank)
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", device_id=torch.device("cuda", rank))
    link = StageLink()
    with (
        packed_training_runtime(student(contract)) as runtime,
        attention_context(args.gated) as gate_stats,
    ):
        (score if args.mode == "score" else train)(args, contract, link)
        kernels = {"runtime": runtime, "gated_attention": gate_stats}
        write_json(OUTPUT / args.name / f"kernels-{args.mode}-{rank}.json", kernels)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
