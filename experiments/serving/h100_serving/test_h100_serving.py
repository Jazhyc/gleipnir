from pathlib import Path

import pytest

from experiments.serving.h100_serving import run
from gleipnir.serving import agent_benchmark


def test_stock_command_serves_the_local_copy_on_localhost():
    command = run.stock_command(Path("/models/m"), "v0.4", Path("/venv/bin/vllm"))
    assert command[:3] == ["/venv/bin/vllm", "serve", "/models/m"]
    assert "--revision" not in command
    assert command[command.index("--port") + 1] == str(run.PORT)
    assert command[-2:] == ["--host", "127.0.0.1"]
    assert command[command.index("--max-model-len") + 1] == "32768"


def test_every_cache_lives_on_the_filesystem():
    env = run.cache_env(Path("/fs"))
    assert all(value.startswith("/fs/") for value in env.values())


def test_backends_keeps_first_occurrences_in_order(tmp_path):
    log = tmp_path / "server.log"
    log.write_text(
        "INFO Using FlashInfer GDN prefill kernel (requested=auto, head_k_dim=128).\n"
        "INFO Using FLASH_ATTN attention backend out of [...]\n"
        "INFO Using FlashInfer GDN prefill kernel (requested=auto, head_k_dim=128).\n"
    )
    assert run.backends(log) == [
        "Using FlashInfer GDN prefill kernel (requested=auto, head_k_dim=128).",
        "Using FLASH_ATTN attention backend out of [...]",
    ]


def test_classify_score_requires_exact_tokens_and_two_finite_logits():
    payload = {"usage": {"prompt_tokens": 7}, "data": [{"probs": [1.0, 3.0]}]}
    scored = agent_benchmark.classify_score(payload, 7)
    assert scored["margin"] == 2.0 and 0.88 < scored["score"] < 0.89
    with pytest.raises(ValueError, match="token count"):
        agent_benchmark.classify_score(payload, 8)
    payload["data"][0]["probs"] = [1.0, float("nan")]
    with pytest.raises(ValueError, match="finite"):
        agent_benchmark.classify_score(payload, 7)


def test_cuda_env_prefers_the_cuda13_compiler(tmp_path):
    assert run.cuda_env({"PATH": "/usr/bin"}, tmp_path) == {}
    (tmp_path / "bin").mkdir()
    (tmp_path / "bin/nvcc").touch()
    env = run.cuda_env({"PATH": "/usr/bin"}, tmp_path)
    assert env == {"CUDA_HOME": str(tmp_path), "PATH": f"{tmp_path}/bin:/usr/bin"}
