import asyncio
import json
import sys
import time
from pathlib import Path

import httpx
import pytest

from experiments.serving.gleipnir2_h100 import tracelab_replay


def test_arms_are_the_image_options():
    paths = Path("/m"), Path("/o")
    plain = tracelab_replay.docker_command("img", *paths, "fcfs")
    assert plain[plain.index("img") + 1 :] == [
        "--prefix-caching", "--order", "fcfs", "--kv-offload-gib", "0",
    ]  # fmt: skip
    assert not any("GLEIPNIR_SCHEDULER" in x for x in plain)
    tier = tracelab_replay.docker_command("img", *paths, "protect", 150)
    assert tier[tier.index("img") + 1 :] == [
        "--prefix-caching", "--order", "protect", "--kv-offload-gib", "150",
    ]  # fmt: skip
    assert tier[tier.index("--shm-size") + 1] == "166g"
    auto = tracelab_replay.docker_command("img", *paths, "protect", "auto")
    assert auto[-1] == "auto" and auto[auto.index("--shm-size") + 1] == "16g"
    disk = tracelab_replay.docker_command(
        "img", *paths, "protect", 150, disk=Path("/ssd/kv")
    )
    assert "/ssd/kv:/kv" in disk
    assert disk[-2:] == ["--kv-offload-dir", "/kv"]


def test_main_passes_every_option_to_docker(monkeypatch, tmp_path):
    seen = []
    replay = tracelab_replay
    monkeypatch.setattr(replay, "OUT", tmp_path)
    monkeypatch.setattr(replay, "LOGS", tmp_path)
    monkeypatch.setattr(replay, "load_reference_tokenizer", lambda path: None)
    monkeypatch.setattr(replay.tracelab, "fetch", lambda path: path)
    monkeypatch.setattr(replay.tracelab, "load", lambda path: [])
    monkeypatch.setattr(replay.tracelab, "vocabulary", lambda tokenizer: [])
    monkeypatch.setattr(replay.tracelab, "overhead", lambda tokenizer, words: 19)
    monkeypatch.setattr(replay, "wait_ready", lambda: None)
    monkeypatch.setattr(replay, "remove_container", lambda: None)
    monkeypatch.setattr(replay.subprocess, "run", lambda c, **kw: seen.append(c))

    async def passes(out, trace, args):
        assert out.name == "protect_offload150g"

    monkeypatch.setattr(replay, "passes", passes)
    monkeypatch.setattr(replay.token_ids, "build", lambda: None)
    argv = "x --policy protect --image img --offload-gib 150 --source".split()
    monkeypatch.setattr("sys.argv", argv)
    replay.main()
    started = " ".join(seen[0])
    assert "prefill_scheduler.py:ro" in started
    assert "--kv-offload-gib 150" in started


def test_score_checks_the_token_count():
    def handler(request):
        body = json.loads(request.content)
        assert request.url.path == "/v1/monitor/score"
        return httpx.Response(
            200,
            json={"score": 0.5, "margin": 0.0, "prompt_tokens": len(body["prompt"])},
        )

    async def go(tokens):
        transport = httpx.MockTransport(handler)
        async with httpx.AsyncClient(transport=transport, base_url="http://x") as http:
            item = {"prompt": "abc", "prompt_tokens": tokens}
            return await tracelab_replay.score(http, item)

    assert asyncio.run(go(3)) == {"score": 0.5, "margin": 0.0}
    with pytest.raises(ValueError):
        asyncio.run(go(4))


def test_a_local_server_stops_with_its_children(monkeypatch, tmp_path):
    monkeypatch.setattr(tracelab_replay, "SHARED_MEMORY", tmp_path)
    (tmp_path / "vllm_offload_other").touch()
    script = "import subprocess, sys, time; subprocess.Popen(['sleep', '60']); "
    script += "print('up', flush=True); time.sleep(60)"
    log = tmp_path / "logs/server.log"
    server = tracelab_replay.LocalServer([sys.executable, "-c", script], {}, log)
    while "up" not in log.read_text():
        time.sleep(0.05)
    assert server.running() and len(server.members()) == 2
    (tmp_path / "vllm_offload_own.mmap").touch()
    server.stop(seconds=5)
    assert not server.running() and not server.members()
    assert [p.name for p in tmp_path.glob("vllm_*")] == ["vllm_offload_other"]


def test_local_mode_starts_the_entrypoint(monkeypatch, tmp_path):
    replay, seen = tracelab_replay, {}

    class Server:
        def __init__(self, command, env, log):
            seen.update(command=command, env=env)

        running = staticmethod(lambda: True)
        stop = staticmethod(lambda: seen.update(stopped=True))

    async def passes(out, trace, args):
        (args.disk / "cache.bin").write_text("x")

    monkeypatch.setattr(replay, "LocalServer", Server)
    monkeypatch.setattr(replay, "wait_ready", lambda running: None)
    monkeypatch.setattr(replay, "passes", passes)
    monkeypatch.setattr(replay, "load_reference_tokenizer", lambda path: None)
    monkeypatch.setattr(replay.tracelab, "fetch", lambda path: path)
    monkeypatch.setattr(replay.tracelab, "load", lambda path: [])
    monkeypatch.setattr(replay.tracelab, "vocabulary", lambda tokenizer: [])
    monkeypatch.setattr(replay.tracelab, "overhead", lambda tokenizer, words: 19)
    argv = "x --policy short-first --image local --offload-gib 200 --model /m"
    argv += f" --disk {tmp_path}/kv --output {tmp_path}/o --serve-args=--skip-verify"
    monkeypatch.setattr("sys.argv", argv.split())
    replay.main()
    command = seen["command"]
    assert command[1:3] == ["-m", "experiments.release_serving.gleipnir2.serve"]
    assert command[command.index("--kv-offload-dir") + 1] == f"{tmp_path}/kv"
    assert command[-1] == "--skip-verify" and seen["stopped"]
    receipt = seen["env"]["GLEIPNIR_SCHEDULER_RECEIPT"]
    assert receipt == f"{tmp_path}/o/short-first_offload200g_disk/scheduler.json"
    assert not (tmp_path / "kv").exists()
