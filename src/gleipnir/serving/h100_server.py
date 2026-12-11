"""`vllm` CLI with the native Gigatoken encoder installed (vLLM 0.31).

Run as `python -m gleipnir.serving.h100_server serve <model> ...`. The encoder
takes effect only with `experiments/release_serving/tokenizer_hook` on
`PYTHONPATH` and `GLEIPNIR_TOKENIZER_HOOK=1`, which route vLLM 0.31's
`_tokenize_prompt` through it; the token IDs equal the Transformers ones.

It also serves `/v1/monitor/score` (`gleipnir.serving.monitor_score`), the
release image's scoring endpoint; vLLM's own routes are unchanged.

`FP8_TARGETS` is the H100 precision recipe for `--quantization online`:
per-channel weight and per-token activation scales (vLLM's `fp8_per_channel`)
on attention qkv/o, MLP gate_up/down and GDN in_proj_qkvz/out_proj. Fused
layers match through their shard names. Everything else, including the small
GDN gate projections, conv1d and the classifier head, stays BF16.

`--fp8-kernel {torch,cutlass}` (stripped before vLLM parses its arguments;
default `torch`) picks the GEMM these projections run on. `torch` disables
vLLM's CUTLASS FP8 kernel, so they run on torch's rowwise `_scaled_mm`. On the
27B's MLP gate_up shape CUTLASS gave run-to-run different scores once the
compile and Triton caches were warm; the rowwise kernel is deterministic and as
fast there, but 8% slower on the 4B, which never drifted on CUTLASS
(`docs/findings/serving/h100_fp8_warm_start_race.md`). `h100_stack` chooses
per model.
"""

LARGE_PROJECTION = (
    r"self_attn\.(qkv_proj|q_proj|k_proj|v_proj|o_proj)"
    r"|mlp\.(gate_up_proj|gate_proj|up_proj|down_proj)"
    r"|linear_attn\.(in_proj_qkvz|in_proj_qkv|in_proj_z|out_proj)"
)
FP8_TARGETS = {
    rf"re:.*\.layers\.\d+\.({LARGE_PROJECTION})$": "fp8_per_channel",
}

RACING_FP8_KERNEL = "CutlassFP8ScaledMMLinearKernel"
# `--fp8-kernel` choices and the vLLM kernel class each one runs.
FP8_KERNELS = {
    "torch": "ChannelWiseTorchFP8ScaledMMLinearKernel",
    "cutlass": RACING_FP8_KERNEL,
}
KERNEL_FLAG = "--fp8-kernel"
# Kernel driver branch the stack was validated on. On 570 with CUDA 13's
# forward-compatibility library the 27B's scores differed between restarts
# (docs/findings/serving/h100_fp8_warm_start_race.md); the server warns only.
VALIDATED_DRIVER = 580
DRIVER_FILE = "/proc/driver/nvidia/version"


def disable_racing_kernel(environ) -> None:
    """Add the CUTLASS FP8 kernel to `VLLM_DISABLED_KERNELS`, keeping others."""
    disabled = [k for k in environ.get("VLLM_DISABLED_KERNELS", "").split(",") if k]
    if RACING_FP8_KERNEL not in disabled:
        environ["VLLM_DISABLED_KERNELS"] = ",".join([*disabled, RACING_FP8_KERNEL])


def driver_version() -> str | None:
    """The kernel driver version (CUDA reports the compat library's instead)."""
    try:
        import pynvml

        pynvml.nvmlInit()
        try:
            version = pynvml.nvmlSystemGetDriverVersion()
        finally:
            pynvml.nvmlShutdown()
        return version.decode() if isinstance(version, bytes) else str(version)
    except Exception:
        pass
    try:
        with open(DRIVER_FILE) as handle:
            for word in handle.readline().split():
                if word[:1].isdigit() and "." in word:
                    return word
    except OSError:
        pass
    return None


def driver_warning(version: str | None) -> str | None:
    """A warning for drivers older than the validated branch, else None."""
    try:
        major = int(str(version).split(".")[0])
    except ValueError:
        return None
    if major >= VALIDATED_DRIVER:
        return None
    return (
        f"WARNING: NVIDIA driver {version} is older than {VALIDATED_DRIVER}. "
        f"The H100 stack was validated on driver {VALIDATED_DRIVER}; on driver 570 "
        "the 27B's scores differed by up to about 0.05 between server restarts "
        "(each run was consistent within itself). Use driver "
        f"{VALIDATED_DRIVER} or newer for reproducible scores."
    )


def take_kernel_choice(argv: list[str]) -> str:
    """Remove `--fp8-kernel NAME` from `argv` and return NAME (`torch` if absent)."""
    if KERNEL_FLAG not in argv:
        return "torch"
    index = argv.index(KERNEL_FLAG)
    if index + 1 >= len(argv) or argv[index + 1] not in FP8_KERNELS:
        raise SystemExit(f"{KERNEL_FLAG} takes one of {sorted(FP8_KERNELS)}")
    choice = argv[index + 1]
    del argv[index : index + 2]
    return choice


if __name__ == "__main__":
    import os
    import sys

    if take_kernel_choice(sys.argv) == "torch":
        disable_racing_kernel(os.environ)  # before vLLM reads its environment
    warning = driver_warning(driver_version())
    if warning:
        print(warning, file=sys.stderr, flush=True)

    from vllm.entrypoints.cli.main import main

    from gleipnir.serving.gigatoken import install_native_encoder
    from gleipnir.serving.monitor_score import install_score_api

    install_native_encoder()
    install_score_api()
    main()
