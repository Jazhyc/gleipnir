import asyncio
import json
from pathlib import Path

import httpx
import pytest

from experiments.serving.gleipnir2_h100 import tracelab_replay


def test_only_the_protect_arm_changes_the_image():
    paths = Path("/m"), Path("/o")
    plain = tracelab_replay.docker_command("img", *paths, "fcfs")
    assert plain[plain.index("img") :] == ["img", "--prefix-caching"]
    assert not any("GLEIPNIR_SCHEDULER" in x for x in plain)
    protect = tracelab_replay.docker_command("img", *paths, "protect")
    assert "GLEIPNIR_SCHEDULER_POLICY=protect" in protect
    assert protect[protect.index("img") + 1 :][:3] == [
        "--prefix-caching", "--", "--scheduler-cls",
    ]  # fmt: skip
    tier = tracelab_replay.docker_command("img", *paths, "fcfs", 150)
    assert tier[tier.index("img") :] == [
        "img", "--prefix-caching", "--", "--kv-offloading-size", "150",
    ]  # fmt: skip
    assert tier[tier.index("--shm-size") + 1] == "166g"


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
