"""Gleipnir 2's scoring endpoint and image launcher, without vLLM."""

import hashlib
import json
import math
import os
import signal
import subprocess
from types import SimpleNamespace

import pytest

from experiments.release_serving.gleipnir2 import serve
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


def test_launcher_flags():
    args = serve.serve_args(serve.parse(["--port", "9", "--", "--max-num-seqs", "2"]))
    assert args[0] == serve.MODEL_DIR
    assert args[args.index("--port") + 1] == "9"
    assert args[args.index("--max-model-len") + 1] == "1048576"
    assert "--no-enable-prefix-caching" in args
    assert args[-2:] == ["--max-num-seqs", "2"]
    assert json.loads(args[args.index("--engram-config") + 1]) == {"cpu_offload": True}
    cached = serve.serve_args(serve.parse(["--prefix-caching"]))
    assert "--enable-prefix-caching" in cached
    assert "--scheduler-cls" in cached and "--no-async-scheduling" in cached
    assert "--max-num-active-seqs" not in cached and cached.count("--max-num-seqs") == 1
    joint = serve.serve_args(serve.parse(["--prefix-caching", "--order", "joint"]))
    assert joint[joint.index("--max-num-active-seqs") + 1] == "1"
    plain = serve.serve_args(serve.parse(["--prefix-caching", "--order", "fcfs"]))
    assert "--scheduler-cls" not in plain and "--scheduler-cls" not in args
    tier = serve.serve_args(
        serve.parse(["--prefix-caching", "--kv-offload-gib", "150"])
    )
    assert tier[tier.index("--kv-offloading-size") + 1] == "150"
    assert "--kv-offloading-size" not in cached
    with pytest.raises(SystemExit):
        serve.parse(["--kv-offload-gib", "150"])
    argv = "--prefix-caching --kv-offload-gib 150 --kv-offload-dir /kv".split()
    disk = serve.serve_args(serve.parse(argv))
    config = json.loads(disk[disk.index("--kv-transfer-config") + 1])
    extra = config["kv_connector_extra_config"]
    assert extra["secondary_tiers"][0]["root_dir"] == "/kv"
    assert "--kv-transfer-config" not in tier
    with pytest.raises(SystemExit):
        serve.parse(["--prefix-caching", "--kv-offload-dir", "/kv"])
    serve.check_shm(0, 1 << 26)
    with pytest.raises(SystemExit, match="shm-size 166g"):
        serve.check_shm(150, 1 << 26)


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


def test_gpu_check():
    assert serve.check_gpu("NVIDIA H100 80GB HBM3, 580.105.08\n", False) == []
    assert len(serve.check_gpu("NVIDIA H100 80GB HBM3, 570.1", False)) == 1
    with pytest.raises(SystemExit):
        serve.check_gpu("NVIDIA B200, 580.1", False)
    assert serve.check_gpu("NVIDIA B200, 580.1", True)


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
