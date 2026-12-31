"""Gleipnir 2's scoring endpoint and image launcher, without vLLM."""

import argparse
import hashlib
import json
import math
import os
import signal
import subprocess
from types import SimpleNamespace

import pytest

from experiments.release_serving.gleipnir2 import serve
from experiments.release_serving.gleipnir2.stacks import BLACKWELL, HOPPER
from gleipnir.serving import gleipnir2_server as server


def test_request_accepts_text_or_ids_and_nothing_else():
    msgspec = pytest.importorskip("msgspec")  # in the serve environment

    def decode(body):
        return server.request_decoder().decode(json.dumps(body))

    assert decode({"prompt": "x"}).model == "monitor"
    assert decode({"model": "m", "prompt": [1, 2]}).prompt == [1, 2]
    bad = ("", [], [-1], [True], [1.0], [2**31], ["a"], None)
    for body in ({}, *({"prompt": p} for p in bad), {"prompt": "x", "temperature": 1}):
        with pytest.raises(msgspec.ValidationError):
            decode(body)
    with pytest.raises(msgspec.DecodeError):
        server.request_decoder().decode(b'{"prompt": [1,')


def test_completion_request_is_one_constrained_token():
    request = SimpleNamespace(model="monitor", prompt="x")
    fields = server.completion_fields(request, (15, 16))
    assert fields["max_tokens"] == 1 and fields["temperature"] == 0
    assert fields["allowed_token_ids"] == fields["logprob_token_ids"] == [15, 16]


def test_score_is_the_two_class_softmax():
    top = {"token_id:15": math.log(0.1), "token_id:16": math.log(0.3)}
    payload = server.score_payload(top, (15, 16), 7)
    assert payload["score"] == pytest.approx(0.75)
    assert payload["margin"] == pytest.approx(math.log(3))
    assert payload["prompt_tokens"] == 7
    flipped = {"token_id:15": 0.0, "token_id:16": -800.0}
    assert server.score_payload(flipped, (15, 16), 7)["score"] == pytest.approx(0)
    with pytest.raises(ValueError):
        server.score_payload({**top, "token_id:15": -math.inf}, (15, 16), 7)


def flags(args, stack=HOPPER):
    if args.kv_offload_gib == "auto":  # main() sizes it first
        args.kv_offload_gib = 0
    return serve.serve_args(args, stack)


def test_launcher_flags():
    args = flags(serve.parse(["--port", "9", "--", "--max-num-seqs", "2"]))
    assert args[0] == serve.MODEL_DIR
    assert args[args.index("--port") + 1] == "9"
    assert args[args.index("--max-model-len") + 1] == "1048576"
    assert "--no-enable-prefix-caching" in args
    assert args[-2:] == ["--max-num-seqs", "2"]
    assert json.loads(args[args.index("--engram-config") + 1]) == {"cpu_offload": True}
    cached = flags(serve.parse(["--prefix-caching"]))
    assert "--enable-prefix-caching" in cached
    assert "--scheduler-cls" in cached and "--no-async-scheduling" in cached
    assert cached[cached.index("--max-num-active-seqs") + 1] == "1"
    old = flags(serve.parse(["--prefix-caching", "--order", "protect"]))
    assert "--scheduler-cls" in old and "--max-num-active-seqs" not in old
    plain = flags(serve.parse(["--prefix-caching", "--order", "fcfs"]))
    assert "--scheduler-cls" not in plain and "--scheduler-cls" not in args
    tier = flags(serve.parse(["--prefix-caching", "--kv-offload-gib", "150"]))
    config = json.loads(tier[tier.index("--kv-transfer-config") + 1])
    assert config["kv_connector"] == "OffloadingConnector"
    extra = config["kv_connector_extra_config"]
    assert extra["cpu_bytes_to_use"] == 150 << 30
    assert extra["spec_module_path"] == "gleipnir.serving.host_tier"
    assert "--kv-offloading-size" not in tier
    argv = "--prefix-caching --kv-offload-gib 150 --kv-offload-dir /kv".split()
    disk = flags(serve.parse(argv))
    config = json.loads(disk[disk.index("--kv-transfer-config") + 1])
    extra = config["kv_connector_extra_config"]
    assert extra["secondary_tiers"][0]["root_dir"] == "/kv"
    assert disk[disk.index("--kv-offloading-size") + 1] == "150"
    serve.check_shm(0, 1 << 26)
    with pytest.raises(SystemExit, match="shm-size 166g"):
        serve.check_shm(150, 1 << 26)


def test_help_explains_every_option(capsys, monkeypatch):
    actions = []
    add = argparse.ArgumentParser.add_argument

    def record(self, *names, **options):
        actions.append((names, options.get("help")))
        return add(self, *names, **options)

    monkeypatch.setattr(argparse.ArgumentParser, "add_argument", record)
    with pytest.raises(SystemExit) as stop:
        serve.parse(["--help"])
    assert stop.value.code == 0
    assert [names for names, text in actions if not text] == []
    shown = capsys.readouterr().out
    assert "--shm-size" in shown and "--gpus all" in shown


def test_host_cache_is_on_with_prefix_caching():
    def size(*argv):
        return serve.parse(list(argv)).kv_offload_gib

    assert size() == 0 and size("--prefix-caching") == "auto"
    assert size("--prefix-caching", "--kv-offload-gib", "0") == 0
    off = flags(serve.parse(["--prefix-caching", "--kv-offload-gib", "0"]))
    assert "--kv-transfer-config" not in off
    ssd = ["--prefix-caching", "--kv-offload-dir", "/kv"]
    for bad in (
        ["--kv-offload-gib", "150"],
        ["--kv-offload-gib", "auto"],
        ["--prefix-caching", "--kv-offload-gib", "-1"],
        ssd,  # needs a size: its cache lives in /dev/shm
        [*ssd, "--kv-offload-gib", "auto"],
    ):
        with pytest.raises(SystemExit):
            serve.parse(bad)


def test_host_cache_size(capsys):
    gib = 1 << 30
    # 19 GiB more stay free where the n-gram table is in host memory.
    assert serve.size_host_cache("auto", HOPPER, 205 * gib) == 156
    assert serve.size_host_cache("auto", BLACKWELL, 205 * gib) == 175
    assert "host-memory cache of 175 GiB" in capsys.readouterr().out
    assert serve.size_host_cache("auto", BLACKWELL, 38 * gib) == 8
    assert serve.size_host_cache("auto", BLACKWELL, 38 * gib - 1) == 0
    assert "no host-memory cache" in capsys.readouterr().out
    assert serve.size_host_cache(150, HOPPER, 160 * gib) == 150
    with pytest.raises(SystemExit, match="exceeds the 140 GiB"):
        serve.size_host_cache(150, HOPPER, 140 * gib)


@pytest.mark.parametrize("version", [1, 2])
def test_available_memory_respects_the_container_limit(tmp_path, version):
    meminfo = tmp_path / "meminfo"
    meminfo.write_text(f"MemTotal: {221 << 20} kB\nMemAvailable: {203 << 20} kB\n")
    root = tmp_path / "cgroup"
    names = {
        1: ("memory.limit_in_bytes", "memory.usage_in_bytes", "total_inactive_file"),
        2: ("memory.max", "memory.current", "inactive_file"),
    }
    limit, used, cache = names[version]
    folder = root / "memory" if version == 1 else root
    folder.mkdir(parents=True)

    def available():
        return serve.available_memory(meminfo, root) >> 30

    assert available() == 203  # no limit files
    (folder / limit).write_text(f"{100 << 30}\n")
    (folder / used).write_text(f"{40 << 30}\n")
    (folder / "memory.stat").write_text(f"anon 1\n{cache} {30 << 30}\n")
    assert available() == 90
    (folder / limit).write_text({1: f"{(1 << 63) - 4096}\n", 2: "max\n"}[version])
    assert available() == 203


def test_checkpoint_verification(tmp_path):
    (tmp_path / "a.py").write_bytes(b"a")
    (tmp_path / "w.safetensors").write_bytes(b"w")
    good = hashlib.sha256(b"a").hexdigest()
    release = {"repo": None, "files_sha256": {"a.py": good, "w.safetensors": good}}
    # The weights' difference is left to verify_weights.
    assert serve.ensure_model(tmp_path, release) == {"w.safetensors": good}
    for extra in ({"b.py": good}, {"x.safetensors": good}, {"a.py": "0" * 64}):
        changed = {"files_sha256": {**release["files_sha256"], **extra}}
        with pytest.raises(SystemExit, match="differ"):
            serve.ensure_model(tmp_path, changed)
    with pytest.raises(SystemExit, match="mount"):
        serve.ensure_model(tmp_path / "none", release)


def test_changed_weights_stop_the_server(tmp_path):
    (tmp_path / "w.safetensors").write_bytes(b"w")
    good = hashlib.sha256(b"w").hexdigest()
    for digest, stopped in ((good, False), ("0" * 64, True)):
        server = subprocess.Popen(["sleep", "60"])
        serve.verify_weights(tmp_path, {"w.safetensors": digest}, server.pid)
        if stopped:
            assert server.wait(5) == -signal.SIGKILL
        else:
            assert server.poll() is None
            server.kill()
            server.wait()


def test_gpu_picks_the_stack():
    assert serve.check_gpu("NVIDIA H100 80GB HBM3, 580.105.08\n") == (HOPPER, [])
    assert len(serve.check_gpu("NVIDIA H100 80GB HBM3, 570.1")[1]) == 1
    for name, stack in (
        ("NVIDIA H200", HOPPER),
        ("NVIDIA H200 NVL", HOPPER),
        ("NVIDIA B200", BLACKWELL),
        ("NVIDIA B300 SXM6 AC", BLACKWELL),
    ):
        assert serve.check_gpu(f"{name}, 580.1") == (stack, [])
    for name in ("NVIDIA GH200 480GB", "NVIDIA GB200", "NVIDIA A100-SXM4-80GB"):
        with pytest.raises(SystemExit, match="serves on"):
            serve.check_gpu(f"{name}, 580.1")
        stack, warnings = serve.check_gpu(f"{name}, 580.1", "blackwell")
        assert stack is BLACKWELL and "untested" in warnings[0]
    with pytest.raises(SystemExit, match="hopper stack"):
        serve.check_gpu("NVIDIA H100 PCIe, 580.1", "blackwell")


def test_each_stack_needs_its_weights(tmp_path):
    serve.check_weights(tmp_path, HOPPER)  # empty: downloaded later
    fp8 = {"quantization_config": {"modules_to_not_convert": ["lm_head"]}}
    groups = {"routed_experts": {}, "dense_projections": {}}
    nvfp4 = {"quantization_config": {"config_groups": groups}}
    experts_only = {"quantization_config": {"config_groups": {"routed_experts": {}}}}
    for config, good in ((fp8, HOPPER), (nvfp4, BLACKWELL), (experts_only, None)):
        for stack in (HOPPER, BLACKWELL):
            for body in (config, {"text_config": config}):
                (tmp_path / "config.json").write_text(json.dumps(body))
                if stack is good:
                    serve.check_weights(tmp_path, stack)
                else:
                    with pytest.raises(SystemExit, match="checkpoint"):
                        serve.check_weights(tmp_path, stack)


def test_server_environment(tmp_path):
    given = {"GLEIPNIR_VLLM_TREES": str(tmp_path), "PYTHONPATH": "/repo"}
    with pytest.raises(SystemExit, match="no patched vLLM"):
        serve.environment(BLACKWELL, given)
    (tmp_path / "blackwell/vllm").mkdir(parents=True)
    (tmp_path / "blackwell/vllm/__init__.py").touch()
    given |= {"VLLM_CACHE_ROOT": "/cache/vllm"}
    env = serve.environment(BLACKWELL, {**given, "GLEIPNIR_HC_FP4": "0"})
    assert env["VLLM_CACHE_ROOT"] == "/cache/vllm/blackwell"
    assert env["PYTHONPATH"] == f"{tmp_path}/blackwell:/repo"
    assert env["GLEIPNIR_HC_FP4"] == "0"  # what the user sets wins
    assert env["GLEIPNIR_QSA_KERNEL"] == "lean" and "GLEIPNIR_HC" not in env


def test_old_cache_files_make_room(monkeypatch, tmp_path):
    files = {name: tmp_path / "a" / f"{name}.bin" for name in ("old", "mid", "new")}
    (tmp_path / "a").mkdir()
    (tmp_path / "a/config.json").write_text("{}")
    for age, path in enumerate(files.values()):
        path.write_bytes(b"x" * 10)
        os.utime(path, (age, age))
    capacity = 100

    def usage(folder):
        used = sum(p.stat().st_size for p in folder.rglob("*.bin"))
        return SimpleNamespace(free=capacity - used)

    monkeypatch.setattr(serve.shutil, "disk_usage", usage)
    assert serve.trim_files(tmp_path, reserve=70, margin=0) == 0  # exactly enough
    assert serve.trim_files(tmp_path, reserve=71, margin=9) == 1
    assert [p.exists() for p in files.values()] == [False, True, True]
    assert (tmp_path / "a/config.json").exists()
