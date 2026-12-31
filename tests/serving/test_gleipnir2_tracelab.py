import asyncio
import json
from pathlib import Path

import httpx
import pytest

from experiments.serving.gleipnir2_h100 import tracelab_replay


def test_arms_are_the_image_options():
    paths = Path("/m"), Path("/o")
    plain = tracelab_replay.docker_command("img", *paths, "fcfs")
    assert plain[plain.index("img") + 1 :] == ["--prefix-caching", "--order", "fcfs"]
    assert not any("GLEIPNIR_SCHEDULER" in x for x in plain)
    tier = tracelab_replay.docker_command("img", *paths, "protect", 150)
    assert tier[tier.index("img") + 1 :] == [
        "--prefix-caching", "--order", "protect", "--kv-offload-gib", "150",
    ]  # fmt: skip
    assert tier[tier.index("--shm-size") + 1] == "166g"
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
