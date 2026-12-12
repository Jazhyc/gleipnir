import json
from pathlib import Path

import pytest

from experiments.release_serving import fetch
from experiments.release_serving.targets import ROOT, TARGETS


@pytest.mark.parametrize("key", sorted(TARGETS))
def test_recorded_command_serves_the_recorded_merge(key: str) -> None:
    target = TARGETS[key]
    command = json.loads((ROOT / target.server_receipt).read_text())["command"]
    assert command[command.index("--model") + 1] == str(target.merged_path)
    assert {"--host", "--port", "--additional-config"} <= set(command)
    assert "--runner" in command and command[command.index("--runner") + 1] == "pooling"


@pytest.mark.parametrize("key", sorted(TARGETS))
def test_release_hashes_cover_weights_and_config(key: str) -> None:
    expected = fetch.expected_files(TARGETS[key].merged_artifact)
    assert "config.json" in expected
    assert any(name.endswith(".safetensors") for name in expected)
    assert all(len(digest) == 64 for digest in expected.values())


def test_verified_requires_every_file_to_match(tmp_path: Path) -> None:
    (tmp_path / "a.json").write_text("{}")
    good = {"a.json": fetch.file_hash(tmp_path / "a.json")}
    assert fetch.verified(tmp_path, good)
    assert not fetch.verified(tmp_path, {**good, "b.json": "0" * 64})
    assert not fetch.verified(tmp_path, {"a.json": "0" * 64})


def _long_context_case(tmp_path: Path, key: str):
    import dataclasses

    from experiments.release_serving.serve import extend_context

    receipt = tmp_path / "receipt.json"
    receipt.write_text("{}")
    source = tmp_path / "worker.py"
    source.write_text("pass\n")
    target = TARGETS[key]
    spec = dataclasses.replace(
        target.long_context,
        receipt=str(receipt),
        receipt_sha256=fetch.file_hash(receipt),
        sources=(str(source),) if target.long_context.sources else (),
    )
    target = dataclasses.replace(target, long_context=spec)
    from gleipnir.serving.sources import promote_command

    recorded = json.loads((ROOT / TARGETS[key].server_receipt).read_text())["command"]
    # prepare() promotes the recorded command before applying image options.
    return extend_context, target, promote_command(ROOT, recorded)


@pytest.mark.parametrize("key", sorted(TARGETS))
def test_recorded_context_replays_the_recorded_command(
    key: str, tmp_path: Path
) -> None:
    extend_context, target, command = _long_context_case(tmp_path, key)
    original, env = list(command), {}
    extend_context(command, env, target, 32768)
    assert command == original and env == {}


@pytest.mark.parametrize("key", sorted(TARGETS))
def test_long_context_changes_only_limit_worker_and_receipt(
    key: str, tmp_path: Path
) -> None:
    extend_context, target, command = _long_context_case(tmp_path, key)
    original, env = list(command), {}
    extend_context(command, env, target, 262144)
    changed = {
        original[i - 1]
        for i, (a, b) in enumerate(zip(original, command, strict=True))
        if a != b
    }
    assert changed <= {"--max-model-len", "--worker-cls", "--additional-config"}
    assert command[command.index("--max-model-len") + 1] == "262144"
    assert command[command.index("--max-num-batched-tokens") + 1] == "32768"
    before = json.loads(original[original.index("--additional-config") + 1])
    after = json.loads(command[command.index("--additional-config") + 1])
    spec = target.long_context
    if spec.receipt_env:
        assert env == {spec.receipt_env: spec.receipt}
        assert command[command.index("--worker-cls") + 1] == spec.worker[1]
        assert set(after["gleipnir_frost_fp4"]) - set(
            before["gleipnir_frost_fp4"]
        ) == set(spec.sources)
    else:
        assert env == {} and "--worker-cls" not in changed
        assert after[spec.additional_key]["validation_sha256"] == spec.receipt_sha256
    assert {k: v for k, v in after.items() if k != spec.additional_key} == {
        **before,
        "gleipnir_frost_fp4": after["gleipnir_frost_fp4"],
    }


def test_long_context_rejects_a_changed_receipt(tmp_path: Path) -> None:
    import dataclasses

    extend_context, target, command = _long_context_case(tmp_path, "4b")
    stale = dataclasses.replace(target.long_context, receipt_sha256="0" * 64)
    with pytest.raises(ValueError, match="receipt changed"):
        extend_context(
            command, {}, dataclasses.replace(target, long_context=stale), 262144
        )
    with pytest.raises(ValueError, match="context limit"):
        extend_context(command, {}, target, 2 * 1048576)


def test_repeat_relative_gate() -> None:
    from experiments.release_serving.gate import gate

    recorded = {str(i): i / 10 for i in range(10)}
    pass_a = {k: v + (0.01 if int(k) % 2 else -0.01) for k, v in recorded.items()}
    pass_b = {k: v + (-0.01 if int(k) % 2 else 0.01) for k, v in recorded.items()}
    result = gate(pass_a, pass_b, recorded, 0.910, 0.912)
    assert result["mae_ratio"] == pytest.approx(0.5) and result["passed"]
    assert not gate(pass_a, pass_a, recorded, 0.910, 0.912)["passed"]
    assert not gate(pass_a, pass_b, recorded, 0.900, 0.912)["passed"]


@pytest.mark.parametrize("key", sorted(TARGETS))
@pytest.mark.parametrize("limit", [32768, 262144])
def test_prefix_caching_is_opt_in_flags_and_twin_worker(
    key: str, limit: int, tmp_path: Path
) -> None:
    from experiments.release_serving.serve import enable_prefix_caching

    extend_context, target, command = _long_context_case(tmp_path, key)
    extend_context(command, {}, target, limit)
    assert "--no-enable-prefix-caching" in command
    worker = command[command.index("--worker-cls") + 1]
    enable_prefix_caching(command, target)
    assert "--no-enable-prefix-caching" not in command
    index = command.index("--enable-prefix-caching")
    assert command[index + 1 : index + 3] == ["--mamba-cache-mode", "align"]
    served = command[command.index("--worker-cls") + 1]
    assert served == target.prefix_workers.get(worker, worker)


def test_graphs_are_added_only_for_targets_that_name_sizes() -> None:
    from experiments.release_serving.serve import GRAPHS, add_graphs

    sizes = TARGETS["4b"].graph_sizes
    assert len(sizes) == 78 and list(sizes) == sorted(set(sizes))
    assert sizes[-1] == 4096 and {287, 288, 767, 768, 1535} <= set(sizes)
    assert not [n for n in sizes if 256 < n < 768 and n % 32 not in (0, 31)]
    command = ["python", "--port", "1"]
    add_graphs(command, TARGETS["4b"])
    assert command[:3] == ["python", "--port", "1"] and command[3] == GRAPHS
    assert json.loads(command[4]) == {"cudagraph_capture_sizes": list(sizes)}
    with pytest.raises(ValueError, match="already sets"):
        add_graphs(command, TARGETS["4b"])
    recorded = ["python", GRAPHS, "{}"]
    add_graphs(recorded, TARGETS["27b"])
    assert recorded == ["python", GRAPHS, "{}"]


def test_native_tokenizer_puts_the_hook_first_on_the_path(tmp_path: Path) -> None:
    from experiments.release_serving.serve import (
        TOKENIZER_HOOK,
        enable_native_tokenizer,
    )

    env = {"PYTHONPATH": "src:."}
    enable_native_tokenizer(env, tmp_path)
    assert env["PYTHONPATH"] == f"{TOKENIZER_HOOK}:src:."
    assert env["GLEIPNIR_TOKENIZER_HOOK"] == "1"
    assert (TOKENIZER_HOOK / "sitecustomize.py").is_file()


def test_only_a_compatible_gpu_is_routed_through_the_hardware_hook() -> None:
    from experiments.release_serving.serve import (
        HARDWARE_HOOK,
        enable_compatible_gpu,
    )

    for gpu in ("NVIDIA B200", "NVIDIA RTX PRO 6000"):
        env = {"PYTHONPATH": "src:."}
        assert not enable_compatible_gpu(env, gpu)
        assert env == {"PYTHONPATH": "src:."}
    env = {"PYTHONPATH": "hook:src:."}
    assert enable_compatible_gpu(env, "NVIDIA B300 SXM6 AC")
    assert env == {
        "PYTHONPATH": f"{HARDWARE_HOOK}:hook:src:.",
        "GLEIPNIR_GPU_ALIAS": "NVIDIA B200",
        "GLEIPNIR_GPU_CAPABILITY": "10.0",
    }


def test_hardware_hook_aliases_the_gpu_and_runs_the_next_hook(tmp_path: Path) -> None:
    import subprocess
    import sys

    from experiments.release_serving.serve import enable_compatible_gpu

    (tmp_path / "torch").mkdir()
    (tmp_path / "torch/__init__.py").write_text("")
    (tmp_path / "torch/cuda.py").write_text(
        "get_device_name = lambda d=None: 'NVIDIA B300 SXM6 AC'\n"
        "get_device_capability = lambda d=None: (10, 3)"
    )
    (tmp_path / "gleipnir.py").write_text(
        "import torch.cuda as c\ncapability = lambda: c.get_device_capability()"
    )
    (tmp_path / "next").mkdir()
    (tmp_path / "next/sitecustomize.py").write_text("print('chained')")
    env = {"PYTHONPATH": f"{tmp_path / 'next'}:{tmp_path}"}
    enable_compatible_gpu(env, "NVIDIA B300 SXM6 AC")
    code = (
        "import torch.cuda as c, gleipnir as g;"
        "print(c.get_device_name(), c.get_device_capability(), g.capability())"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], env=env, capture_output=True, text=True
    )
    assert result.stdout.splitlines() == ["chained", "NVIDIA B200 (10, 3) (10, 0)"]


def test_attention_compile_uses_the_target_plan_and_limit() -> None:
    from experiments.release_serving.serve import attention_compile_command

    module = "experiments.release_serving.compile_attention"
    small = attention_compile_command(TARGETS["4b"], 262144)
    assert small[1:] == ["-m", module, "--length", "262144"]
    large = attention_compile_command(TARGETS["27b"], 32768)
    assert large[1:] == ["-m", module, "--length", "32768", "--heads", "24", "4"]


ENTRYPOINT = ROOT / "experiments/release_serving/image/entrypoint.sh"


def test_entrypoint_runs_other_commands_as_given() -> None:
    import subprocess

    result = subprocess.run(
        ["bash", str(ENTRYPOINT), "echo", "shell"], capture_output=True, text=True
    )
    assert result.returncode == 0 and result.stdout == "shell\n"


def test_entrypoint_serves_the_release_models_and_starts_ssh_only_with_a_key() -> None:
    text = ENTRYPOINT.read_text()
    assert '"" | 4b | 27b) ;;' in text
    assert '[ -n "${PUBLIC_KEY:-}" ] && [ -x /start.sh ]' in text
    assert text.rstrip().endswith(
        'exec "$PY" -m experiments.release_serving.serve "$MODEL" "$@"'
    )


def test_layer12_replaces_the_image_entrypoint() -> None:
    from experiments.release_serving.image import layer12

    targets = [
        target for source, target in layer12.FILES if source == layer12.ENTRYPOINT
    ]
    assert "opt/gleipnir-release/entrypoint.sh" in targets
    assert f"{layer12.IMAGE_ROOT}/{layer12.ENTRYPOINT}" in targets
    assert layer12.BASE.endswith(":1.1")


def test_tmp_layer_makes_tmp_world_writable_and_sticky(tmp_path: Path) -> None:
    import tarfile

    from experiments.release_serving.image import layer12_tmp

    layer12_tmp.build(tmp_path / "layer.tar")
    with tarfile.open(tmp_path / "layer.tar") as archive:
        entry = archive.getmember("tmp")
    assert entry.isdir() and entry.mode == 0o1777
    targets = {target for _, _, target in layer12_tmp.BASES.values()}
    assert targets == {
        "ghcr.io/jazhyc/gleipnir-serve:1.2-rc2",
        "ghcr.io/jazhyc/gleipnir-serve:1.2-rc2-zstd",
    }


H100_RECORDED = {
    # (case, recorded H100 run whose command the image must reproduce)
    "s05": "results/prefill_scheduling/s05/4b_calibrated_offload150g/summary.json",
    "yarn02": "results/h100_serving/yarn02/4b_fast_yarn_quality/summary.json",
    "kv27": "results/h100_serving/kv27/27b_fastkv_yarn_quality/summary.json",
}


def flags(command: list[str]) -> tuple[list[str], dict[str, str | None]]:
    """Positional arguments and flag values, ignoring flag order."""
    positional, values, index = [], {}, 0
    while index < len(command):
        token = command[index]
        if token.startswith("--"):
            following = command[index + 1] if index + 1 < len(command) else "--"
            values[token] = None if following.startswith("--") else following
            index += 1 if following.startswith("--") else 2
        else:
            positional.append(token)
            index += 1
    return positional, values


def native_checkpoint(recorded: list[str], directory: Path) -> Path:
    """A config.json with the checkpoint's native RoPE, read back from YaRN."""
    overrides = json.loads(recorded[recorded.index("--hf-overrides") + 1])
    rope = dict(overrides["text_config"]["rope_parameters"])
    for key in ("factor", "original_max_position_embeddings"):
        rope.pop(key)
    rope["rope_type"] = "default"
    text = {"rope_parameters": rope, "max_position_embeddings": 262144}
    directory.mkdir()
    (directory / "config.json").write_text(json.dumps({"text_config": text}))
    return directory


@pytest.mark.parametrize(
    ("run", "model", "options"),
    [
        ("s05", "4b", {"prefix_caching": True, "scheduler": "calibrated",
                       "offload_gib": 150.0, "limit": 1048576}),
        ("yarn02", "4b", {"limit": 32768}),
        ("kv27", "27b", {"limit": 32768}),
    ],
)  # fmt: skip
def test_h100_path_reproduces_the_recorded_h100_commands(
    run: str, model: str, options: dict, tmp_path: Path, monkeypatch
) -> None:
    from experiments.release_serving import serve
    from experiments.release_serving.targets import Target

    summary = ROOT / H100_RECORDED[run]
    if not summary.is_file():
        pytest.skip("recorded H100 results are not mounted")
    recorded = json.loads(summary.read_text())["command"]
    checkpoint = native_checkpoint(recorded, tmp_path / "model")
    monkeypatch.setattr(Target, "merged_path", property(lambda _: checkpoint))
    monkeypatch.setattr(serve, "STATE", tmp_path / "state")
    monkeypatch.setattr(serve, "check_offload_memory", lambda gib: None)
    command, env = serve.prepare_h100(
        TARGETS[model], "127.0.0.1", 8010, environ={"PYTHONPATH": "x"}, **options
    )
    from gleipnir.serving.h100_stack import FP8_KERNEL

    got, want = flags(command[1:]), flags(recorded[1:])
    # `-m gleipnir.serving.h100_server serve <model path>`; only the path differs
    assert got[0][:3] == want[0][:3] and len(got[0]) == len(want[0]) == 4
    # The recorded runs predate `--fp8-kernel` and all ran CUTLASS; the 27B now
    # runs torch's rowwise kernel instead (h100_fp8_warm_start_race.md).
    assert got[1].pop("--fp8-kernel") == FP8_KERNEL[model]
    assert got[1] == want[1]
    if options.get("scheduler"):
        assert env["GLEIPNIR_SCHEDULER_POLICY"] == "calibrated"
        assert env["GLEIPNIR_SCHEDULER_LAMBDA"] == "500.0"


def test_h100_prefix_caching_defaults_to_the_protect_scheduler(
    tmp_path: Path, monkeypatch
) -> None:
    from experiments.release_serving import serve

    monkeypatch.setattr(serve, "STATE", tmp_path)
    for options, policy in (
        ({}, None),
        ({"prefix_caching": True}, "protect"),
        ({"prefix_caching": True, "scheduler": "calibrated"}, "calibrated"),
        ({"prefix_caching": True, "scheduler": "fcfs"}, None),
    ):
        command, env = serve.prepare_h100(
            TARGETS["4b"], "0.0.0.0", 8000, native_rope=True, environ={}, **options
        )
        assert env.get("GLEIPNIR_SCHEDULER_POLICY") == policy
        assert ("--scheduler-cls" in command) == (policy is not None)


def test_h100_options_refuse_unvalidated_combinations(
    tmp_path: Path, monkeypatch
) -> None:
    from experiments.release_serving import serve

    monkeypatch.setattr(serve, "STATE", tmp_path)
    for model, options, message in (
        ("4b", {"offload_gib": 8.0}, "need --prefix-caching"),
        ("4b", {"scheduler": "calibrated"}, "need --prefix-caching"),
        ("4b", {"limit": 1048577}, "context limit"),
        ("4b", {"limit": 262145, "native_rope": True}, "context limit"),
    ):
        with pytest.raises(SystemExit, match=message):
            serve.prepare_h100(TARGETS[model], "0.0.0.0", 8000, environ={}, **options)


def test_offload_memory_is_checked_before_loading(tmp_path: Path) -> None:
    from experiments.release_serving import serve

    meminfo = tmp_path / "meminfo"
    meminfo.write_text(f"MemTotal: {200 << 20} kB\nMemAvailable: {100 << 20} kB\n")
    no_cgroup = tmp_path / "none"
    with pytest.raises(SystemExit, match="available host memory"):
        serve.check_offload_memory(120.0, meminfo=meminfo, cgroup=no_cgroup)
    serve.check_offload_memory(64.0, meminfo=meminfo, cgroup=no_cgroup)


def test_auto_offload_leaves_the_reserve(tmp_path: Path, capsys) -> None:
    from experiments.release_serving import serve

    meminfo = tmp_path / "meminfo"
    meminfo.write_text(f"MemTotal: {221 << 20} kB\nMemAvailable: {203 << 20} kB\n")
    no_cgroup = tmp_path / "none"
    assert serve.auto_offload_gib(meminfo=meminfo, cgroup=no_cgroup) == 173
    assert "auto: 173 GiB" in capsys.readouterr().out
    meminfo.write_text(f"MemTotal: {40 << 20} kB\nMemAvailable: {35 << 20} kB\n")
    with pytest.raises(SystemExit, match="at least 8 GiB"):
        serve.auto_offload_gib(meminfo=meminfo, cgroup=no_cgroup)
    assert serve.parse_offload("auto") == "auto"
    assert serve.parse_offload("64") == 64.0


def test_auto_offload_respects_the_container_memory_limit(tmp_path: Path) -> None:
    from experiments.release_serving import serve

    meminfo = tmp_path / "meminfo"
    meminfo.write_text(f"MemTotal: {221 << 20} kB\nMemAvailable: {203 << 20} kB\n")
    cgroup = tmp_path / "cgroup"
    cgroup.mkdir()
    (cgroup / "memory.max").write_text(f"{100 << 30}\n")
    (cgroup / "memory.current").write_text(f"{40 << 30}\n")
    (cgroup / "memory.stat").write_text(f"anon 1\ninactive_file {30 << 30}\n")
    assert serve.auto_offload_gib(meminfo=meminfo, cgroup=cgroup) == 60
    (cgroup / "memory.max").write_text("max\n")
    assert serve.auto_offload_gib(meminfo=meminfo, cgroup=cgroup) == 173


def test_rebuild_checks_keep_only_the_200k_prompt():
    from experiments.release_serving.image import h100_check

    def lengths(case_list):
        return {c.name: c.smoke for c in case_list if c.name.endswith("_default")}

    full = lengths(h100_check.cases(64.0, 300.0))
    rebuild = lengths(h100_check.cases(64.0, 300.0, h100_check.REBUILD_LENGTHS))
    assert all(s[-3:] == ("200000", "512000", "1000000") for s in full.values())
    assert all(s == ("--long-tokens", "200000") for s in rebuild.values())


@pytest.mark.parametrize("key", sorted(TARGETS))
def test_b200_yarn_extends_only_rope_on_the_recorded_command(
    key: str, tmp_path: Path, monkeypatch
) -> None:
    from experiments.release_serving.targets import YARN_CONTEXT, Target
    from gleipnir.serving.h100_stack import yarn_command

    extend_context, target, command = _long_context_case(tmp_path, key)
    extend_context(command, {}, target, YARN_CONTEXT)
    overrides = json.loads(command[command.index("--hf-overrides") + 1])
    text = overrides["text_config"]
    rope = text.get("rope_parameters") or {"rope_type": "default"}
    checkpoint = tmp_path / "model"
    checkpoint.mkdir()
    (checkpoint / "config.json").write_text(
        json.dumps(
            {
                "text_config": {
                    "rope_parameters": rope,
                    "max_position_embeddings": 262144,
                }
            }
        )  # fmt: skip
    )
    monkeypatch.setattr(Target, "merged_path", property(lambda _: checkpoint))
    served = yarn_command(command, target.merged_path)
    changed = [a for a, b in zip(command, served, strict=True) if a != b]
    assert len(changed) == 1  # only --hf-overrides
    after = json.loads(served[served.index("--hf-overrides") + 1])["text_config"]
    assert after["rope_parameters"]["rope_type"] == "yarn"
    assert after["rope_parameters"]["factor"] == 4.0
    assert after["max_position_embeddings"] == YARN_CONTEXT
    assert {k: v for k, v in after.items() if k not in {"rope_parameters",
            "max_position_embeddings"}} == {k: v for k, v in text.items() if k not in
            {"rope_parameters", "max_position_embeddings"}}  # fmt: skip


@pytest.mark.parametrize("key", sorted(TARGETS))
def test_b200_admission_keeps_the_corrected_pooling_scheduler_underneath(
    key: str, tmp_path: Path
) -> None:
    from experiments.release_serving import serve

    _, _, command = _long_context_case(tmp_path, key)
    recorded = command[command.index("--scheduler-cls") + 1]
    assert recorded == "gleipnir.serving.stack.scheduler.Vllm031PoolingScheduler"
    original, env = list(command), {}
    serve.apply_admission(command, env, tmp_path, "fcfs", 0.0, serve.B200_SCHEDULER_CLS)
    assert command == original and env == {}
    serve.apply_admission(
        command, env, tmp_path, "protect", 64.0, serve.B200_SCHEDULER_CLS
    )
    assert command[command.index("--scheduler-cls") + 1] == serve.B200_SCHEDULER_CLS
    assert command.count("--scheduler-cls") == 1
    assert command[command.index("--max-num-seqs") + 1] == "1"
    assert env["GLEIPNIR_SCHEDULER_POLICY"] == "protect"
    config = json.loads(command[command.index("--kv-transfer-config") + 1])
    assert config["kv_connector_extra_config"]["cpu_bytes_to_use"] == 64 << 30


def test_b200_scheduler_runs_the_prefill_policies_over_the_pooling_correction() -> None:
    pytest.importorskip("vllm")
    from gleipnir.serving.pooling_prefill_scheduler import PoolingPrefillScheduler
    from gleipnir.serving.prefill_scheduler import PrefillScheduler
    from gleipnir.serving.stack.scheduler import Vllm031PoolingScheduler

    order = PoolingPrefillScheduler.__mro__
    assert order.index(PrefillScheduler) < order.index(Vllm031PoolingScheduler)
    assert "schedule" not in Vllm031PoolingScheduler.__dict__


def test_admission_defaults_and_refusals() -> None:
    from experiments.release_serving import serve

    assert serve.admission_options(False, None, 0.0) == "fcfs"
    assert serve.admission_options(True, None, 0.0) == "protect"
    assert serve.admission_options(True, "fcfs", 0.0) == "fcfs"
    for prefix, scheduler, gib, message in (
        (False, None, 8.0, "need --prefix-caching"),
        (False, "protect", 0.0, "need --prefix-caching"),
        (True, None, -1.0, "non-negative"),
    ):
        with pytest.raises(SystemExit, match=message):
            serve.admission_options(prefix, scheduler, gib)
