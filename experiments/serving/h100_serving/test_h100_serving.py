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


def test_fast_command_adds_the_h100_stack_to_the_stock_recipe():
    import json

    command = run.fast_command("27b", Path("/models/m"), Path("/venv/bin/python"))
    assert command[:5] == [
        "/venv/bin/python",
        "-m",
        "gleipnir.serving.h100_server",
        "serve",
        "/models/m",
    ]
    assert command[command.index("--worker-cls") + 1] == run.H100_WORKER
    assert command[command.index("--max-num-batched-tokens") + 1] == "32768"
    assert command[command.index("--quantization") + 1] == "online"
    targets = json.loads(command[command.index("--quantization-config") + 1])
    assert list(targets["targets"].values()) == ["fp8_per_channel"]
    sizes = json.loads(command[command.index("--compilation-config") + 1])
    assert max(sizes["cudagraph_capture_sizes"]) == 2048
    assert command[command.index("--max-num-seqs") + 1] == "128"
    assert command[command.index("--fp8-kernel") + 1] == "torch"
    small = run.fast_command("4b", Path("/models/m"), Path("/venv/bin/python"))
    assert "--max-num-seqs" not in small
    assert small[small.index("--fp8-kernel") + 1] == "cutlass"


def test_fast_env_puts_the_tokenizer_hook_first(tmp_path):
    env = run.fast_env(tmp_path, {"PYTHONPATH": "src:."}, Path("/fs/giga"))
    assert env["PYTHONPATH"].split(":")[:2] == [str(run.TOKENIZER_HOOK), "/fs/giga"]
    assert env["PYTHONPATH"].endswith(":src:.")
    assert env["GLEIPNIR_TOKENIZER_HOOK"] == "1"


def test_fast_receipts_flag_missing_layers(tmp_path):
    import json

    (tmp_path / "h100.json").write_text(
        json.dumps(
            {
                "lean_gdn_calls": 1,
                "fresh_branch_seen": True,
                "projection_methods": {
                    "attention:qkv_proj:Fp8PtpcOnlineLinearMethod": 8,
                    "gdn:in_proj_ba:UnquantizedLinearMethod": 24,
                    "mlp:down_proj:UnquantizedLinearMethod": 32,
                },
                "fp8_kernels": {"ChannelWiseTorchFP8ScaledMMLinearKernel": 8},
            }
        )
    )
    (tmp_path / "tokenizer.json").write_text(json.dumps({"native": 1}))
    checks = run.receipts(tmp_path, "fast", "27b")["checks"]
    assert checks["fp8_projections"] == 8
    assert checks["problems"] == ["a large projection is not FP8"]


def test_fast_receipts_flag_the_racing_cutlass_kernel():
    from gleipnir.serving.h100_stack import receipt_problems

    h100 = {
        "lean_gdn_calls": 1,
        "fresh_branch_seen": True,
        "projection_methods": {"mlp:gate_up_proj:Fp8PtpcOnlineLinearMethod": 2},
        "fp8_kernels": {
            "ChannelWiseTorchFP8ScaledMMLinearKernel": 1,
            "CutlassFP8ScaledMMLinearKernel": 1,
        },
    }
    fp8, problems = receipt_problems("27b", h100, {"native": 1})
    assert fp8 == 2
    assert len(problems) == 1 and "ChannelWiseTorch" in problems[0]
    h100["fp8_kernels"] = {"ChannelWiseTorchFP8ScaledMMLinearKernel": 2}
    assert receipt_problems("27b", h100, {"native": 1}) == (2, [])
    # The 4B serves on CUTLASS, which never drifted and is faster there.
    assert "CutlassFP8" in receipt_problems("4b", h100, {"native": 1})[1][0]
    h100["fp8_kernels"] = {"CutlassFP8ScaledMMLinearKernel": 2}
    assert receipt_problems("4b", h100, {"native": 1}) == (2, [])


def test_server_takes_its_kernel_choice_out_of_vllms_arguments():
    import pytest

    from gleipnir.serving.h100_server import take_kernel_choice

    argv = ["h100_server", "serve", "/m", "--fp8-kernel", "cutlass", "--port", "8"]
    assert take_kernel_choice(argv) == "cutlass"
    assert argv == ["h100_server", "serve", "/m", "--port", "8"]
    assert take_kernel_choice(argv) == "torch"
    with pytest.raises(SystemExit):
        take_kernel_choice(["serve", "--fp8-kernel", "marlin"])


def test_server_disables_the_racing_kernel_and_keeps_others():
    from gleipnir.serving.h100_server import disable_racing_kernel

    env = {"VLLM_DISABLED_KERNELS": "MarlinFP8ScaledMMLinearKernel"}
    disable_racing_kernel(env)
    disable_racing_kernel(env)
    assert env["VLLM_DISABLED_KERNELS"] == (
        "MarlinFP8ScaledMMLinearKernel,CutlassFP8ScaledMMLinearKernel"
    )
    empty = {}
    disable_racing_kernel(empty)
    assert empty["VLLM_DISABLED_KERNELS"] == "CutlassFP8ScaledMMLinearKernel"


def test_yarn_command_extends_the_checkpoint_rope_and_limit(tmp_path):
    import json

    rope = {"rope_type": "default", "rope_theta": 1e7, "mrope_section": [11, 11, 10]}
    config = {
        "text_config": {"rope_parameters": rope, "max_position_embeddings": 262144}
    }
    (tmp_path / "config.json").write_text(json.dumps(config))
    base = run.fast_command("4b", tmp_path, Path("/venv/bin/python"))
    command = run.yarn_command(base, tmp_path)
    assert command[command.index("--max-model-len") + 1] == "32768"
    text = json.loads(command[command.index("--hf-overrides") + 1])["text_config"]
    assert text["max_position_embeddings"] == 1048576
    assert text["rope_parameters"] == {
        **rope,
        "rope_type": "yarn",
        "factor": 4.0,
        "original_max_position_embeddings": 262144,
    }
    assert text["mamba_ssm_dtype"] == "float32"  # other overrides survive
    changed = [i for i, (a, b) in enumerate(zip(base, command, strict=True)) if a != b]
    assert len(changed) == 1  # only the overrides


def test_yarn_command_refuses_an_already_scaled_checkpoint(tmp_path):
    import json

    config = {
        "text_config": {
            "rope_parameters": {"rope_type": "yarn"},
            "max_position_embeddings": 262144,
        }
    }
    (tmp_path / "config.json").write_text(json.dumps(config))
    base = run.fast_command("4b", tmp_path, Path("/venv/bin/python"))
    with pytest.raises(ValueError):
        run.yarn_command(base, tmp_path)


def test_server_warns_below_the_validated_driver(monkeypatch, tmp_path):
    import sys
    import types

    from gleipnir.serving import h100_server

    assert h100_server.driver_warning("580.105.08") is None
    assert h100_server.driver_warning("590.1") is None
    assert h100_server.driver_warning(None) is None
    assert "570.148.08 is older than 580" in h100_server.driver_warning("570.148.08")
    # NVML first; the kernel module's version file when NVML is missing.
    nvml = types.SimpleNamespace(
        nvmlInit=lambda: None,
        nvmlShutdown=lambda: None,
        nvmlSystemGetDriverVersion=lambda: b"570.148.08",
    )
    monkeypatch.setitem(sys.modules, "pynvml", nvml)
    assert h100_server.driver_version() == "570.148.08"
    monkeypatch.setitem(sys.modules, "pynvml", None)
    version = tmp_path / "version"
    version.write_text(
        "NVRM version: NVIDIA UNIX Open Kernel Module for x86_64  580.105.08  "
        "Release Build  (dvs-builder@U22)  Wed Oct 29 22:29:53 UTC 2025\n"
    )
    monkeypatch.setattr(h100_server, "DRIVER_FILE", str(version))
    assert h100_server.driver_version() == "580.105.08"
