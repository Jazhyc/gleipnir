"""`vllm` CLI with the native Gigatoken encoder installed (vLLM 0.31).

Run as `python -m gleipnir.serving.h100_server serve <model> ...`. The encoder
takes effect only with `experiments/release_serving/tokenizer_hook` on
`PYTHONPATH` and `GLEIPNIR_TOKENIZER_HOOK=1`, which route vLLM 0.31's
`_tokenize_prompt` through it; the token IDs equal the Transformers ones.

It also serves `/v1/monitor/score` (`gleipnir.serving.monitor_score`), the
release image's scoring endpoint; vLLM's own routes are unchanged.

`FP8_TARGETS` is the H100 precision recipe for `--quantization online`:
per-channel weight and per-token activation scales (vLLM's `fp8_per_channel`,
CUTLASS on Hopper) on attention qkv/o, MLP gate_up/down and GDN
in_proj_qkvz/out_proj. Fused layers match through their shard names.
Everything else, including the small GDN gate projections, conv1d and the
classifier head, stays BF16.
"""

LARGE_PROJECTION = (
    r"self_attn\.(qkv_proj|q_proj|k_proj|v_proj|o_proj)"
    r"|mlp\.(gate_up_proj|gate_proj|up_proj|down_proj)"
    r"|linear_attn\.(in_proj_qkvz|in_proj_qkv|in_proj_z|out_proj)"
)
FP8_TARGETS = {
    rf"re:.*\.layers\.\d+\.({LARGE_PROJECTION})$": "fp8_per_channel",
}

if __name__ == "__main__":
    from vllm.entrypoints.cli.main import main

    from gleipnir.serving.gigatoken import install_native_encoder
    from gleipnir.serving.monitor_score import install_score_api

    install_native_encoder()
    install_score_api()
    main()
