"""Apply or revert the latency patches to the pinned vLLM (0.35.0rc1.dev879)
or, where the files allow it, to vLLM 0.36.0.

Each patch edits one installed file whose stock SHA-256 is audited, keeps a
``.stock`` copy beside it, and inserts a call into
``experiments.serving.qwen4_latency.kernels`` (so the repository must be on
``PYTHONPATH``, as for the canonical block selection).

    python -m experiments.serving.qwen4_latency.patches apply [NAME ...]
    python -m experiments.serving.qwen4_latency.patches revert [NAME ...]
"""

from __future__ import annotations

import hashlib
import importlib.util
import sys
import textwrap
from pathlib import Path

PATCHES = {
    # The gated norm's input guard copied the strided gate every GDN layer.
    "gated_norm_strided_gate": {
        "file": "model_executor/layers/layernorm.py",
        "stock_sha256": "4665111402aa69bb0cf1152ab6b4c2225d985c62a3f72316c0fc4d67e2ad7154",  # noqa: E501
        "anchor": (
            "    from vllm.third_party.flash_linear_attention.ops.layernorm_guard import (\n"  # noqa: E501
            "        rmsnorm_fn,\n"
            "    )\n"
            "\n"
            "    return rmsnorm_fn(\n"
        ),
        "insert_before": (
            "    from experiments.serving.qwen4_latency.kernels import gated_norm_grouped\n"  # noqa: E501
            "\n"
            "    done = gated_norm_grouped(\n"
            "        x, z, weight, eps, group_size, norm_before_gate, activation\n"
            "    )\n"
            "    if done is not None:\n"
            "        return done\n"
        ),
    },
}

# vLLM calls FlashInfer's CuTe DSL NVFP4 MoE with its default atomic fused
# finalize, so repeated scores differ; ask for the deterministic two-stage one.
PATCHES["cutedsl_deterministic_finalize"] = {
    "file": "model_executor/layers/fused_moe/experts/flashinfer_cutedsl_moe.py",
    "stock_sha256": "1099280e510b4eaff067c95a151ca0d7d071aaa64194cea47d0293e8069dc520",  # noqa: E501
    "anchor": "            moe_output=output,\n",
    "replace": (
        "            moe_output=output,\n            use_fused_finalize=False,\n"
    ),
}

# FlashInfer QSA prefill groups GROUP_SIZE query rows per route; vLLM tuned 8
# on another model. Grouping changes accumulation order, so not bit-exact.
for _group in (4, 16):
    PATCHES[f"qsa_group_{_group}"] = {
        "file": "models/qwen4_exp/nvidia/ops/qsa_flashinfer.py",
        "stock_sha256": "2eaf1b04870b9b6283b40617e9b23b7904968cb48839bf4bfdb1ab778baf15e1",  # noqa: E501
        "anchor": "GROUP_SIZE = 8\n",
        "replace": f"GROUP_SIZE = {_group}\n",
    }

# vLLM runs FlashInfer's context-parallel GDN prefill from 8,192 tokens; on a
# B300 it costs less per token than the chunked path well below that.
for _tokens in (2048, 4096):
    PATCHES[f"gdn_cp_from_{_tokens}"] = {
        "file": "model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py",
        "stock_sha256": "59eb5bc9e66507cc7495844eeb2ebfce4a08da119545c2d6ed3e54adc2b6b55f",  # noqa: E501
        "anchor": "_FI_GDN_PREFILL_CP_MIN_TOKENS = 8192\n",
        "replace": f"_FI_GDN_PREFILL_CP_MIN_TOKENS = {_tokens}\n",
    }

# The monitor reads one token's logits: after the final layer's attention
# (which still writes every token's K/V), run its MoE block, hyper-connections
# and the final mixer only on each request's last token. Rows come from the
# fixed-size, last-value-padded PLE query_start_loc buffer, so shapes stay
# static under CUDA graphs; padded slots repeat a real row.
_TRIM_SIGNATURE = (
    "        ngram_context: torch.Tensor | None,\n"
    "    ) -> tuple[torch.Tensor, BlockOutput, torch.Tensor]:"
)
_TRIM_COMBINE = (
    "        hidden_states, block_input, injection = mlp_hc.combine_and_mix(\n"
    "            hidden_states, attn_out, injection\n"
    "        )"
)
_TRIM_START = "        last_layer = None\n        if self.start_layer < self.end_layer:"
_TRIM_CALL = (
    "                ngram_context=ngram_context,\n"
    "            )\n"
    "            if deepstack_input_embeds is not None and layer_idx < len("
)
_TRIM_END = (
    "        if self._mtp_hidden_buffer is not None:\n"
    "            # Capture the pre-final-mixer"
)
PATCHES["trim_last_layer"] = {
    "file": "models/qwen4_exp/nvidia/model.py",
    "stock_sha256": "0696300d1293c54bd8842e6a49577c30ddc3370fba0d3082c670c08f75853353",  # noqa: E501
    "edits": [
        (
            _TRIM_SIGNATURE,
            "        ngram_context: torch.Tensor | None,\n"
            "        trim_rows: torch.Tensor | None = None,\n"
            "    ) -> tuple[torch.Tensor, BlockOutput, torch.Tensor]:",
        ),
        (
            _TRIM_COMBINE,
            "        if trim_rows is not None:\n"
            "            hidden_states = hidden_states[trim_rows]\n"
            "            attn_out = attn_out[trim_rows]\n"
            "            if injection is not None:\n"
            "                injection = injection[trim_rows]\n" + _TRIM_COMBINE,
        ),
        (
            _TRIM_START,
            "        trim_rows = None\n"
            "        if (\n"
            "            query_start_loc is not None\n"
            "            and get_pp_group().is_last_rank\n"
            "            and not self.use_hc_sequence_parallel\n"
            "            and self._mtp_hidden_buffer is None\n"
            "            and deepstack_input_embeds is None\n"
            "        ):\n"
            "            trim_rows = (query_start_loc[1:].long() - 1).clamp(\n"
            "                0, full_num_tokens - 1\n"
            "            )\n" + _TRIM_START,
        ),
        (
            _TRIM_CALL,
            "                ngram_context=ngram_context,\n"
            "                trim_rows=trim_rows if layer_idx + 1 == self.end_layer else None,\n"  # noqa: E501
            "            )\n"
            "            if deepstack_input_embeds is not None and layer_idx < len(",
        ),
        (
            _TRIM_END,
            "        if trim_rows is not None:\n"
            "            full = sample_hidden_states.new_zeros(\n"
            "                full_num_tokens, sample_hidden_states.shape[-1]\n"
            "            )\n"
            "            full[trim_rows] = sample_hidden_states\n"
            "            sample_hidden_states = full\n" + _TRIM_END,
        ),
    ],
}

# The final layer's attention, too: the indexer still writes every token's
# K/V and selects blocks for every row, but only each request's last token
# attends and goes through the output projection.
_ATTN_CALL = (
    "            attn_out = self.self_attn(\n"
    "                hidden_states=block_input,\n"
    "                positions=positions,\n"
    "            )"
)
_TRIM_ROWS_OLD = "            attn_out = attn_out[trim_rows]\n"
PATCHES["trim_last_layer_attn"] = {
    "file": PATCHES["trim_last_layer"]["file"],
    "stock_sha256": PATCHES["trim_last_layer"]["stock_sha256"],
    "edits": [
        (
            anchor,
            replacement.replace(
                _TRIM_ROWS_OLD,
                '            if self.layer_type != "indexed_attention":\n'
                "                attn_out = attn_out[trim_rows]\n",
            ),
        )
        for anchor, replacement in PATCHES["trim_last_layer"]["edits"]
    ]
    + [
        (
            _ATTN_CALL,
            "            attn_out = self.self_attn(\n"
            "                hidden_states=block_input,\n"
            "                positions=positions,\n"
            "                trim_rows=trim_rows,\n"
            "            )",
        )
    ],
}
_QSA_RUN_SIGNATURE = (
    "        output_gate: torch.Tensor | None,\n"
    "        qkv: torch.Tensor,\n"
    "    ) -> None:"
)
_QSA_IMPL_CALL = (
    "        assert query is not None and output_gate is not None\n"
    "        self.impl.forward("
)
_QSA_FORWARD = (
    "        positions: torch.Tensor,\n"
    "        hidden_states: torch.Tensor,\n"
    "    ) -> torch.Tensor:\n"
    "        qkv, _ = self.qkv_proj(hidden_states)"
)
_QSA_OUTPUT = (
    "            gate,\n"
    "            qkv,\n"
    "        )\n"
    "        flat_output = attn_output.view(num_tokens, -1)"
)
PATCHES["trim_qsa_rows"] = {
    "file": "models/qwen4_exp/nvidia/qsa.py",
    "stock_sha256": "d0514c69514a326ab3a572275966f9abf14976e70092c1880ad4e170627b940a",  # noqa: E501
    "edits": [
        (
            _QSA_RUN_SIGNATURE,
            "        output_gate: torch.Tensor | None,\n"
            "        qkv: torch.Tensor,\n"
            "        trim_rows: torch.Tensor | None = None,\n"
            "    ) -> None:",
        ),
        (
            _QSA_IMPL_CALL,
            "        if (\n"
            "            trim_rows is not None\n"
            "            and self.impl.is_nvfp4\n"
            "            and self.index_group is None\n"
            '            and getattr(main_metadata, "nvfp4_primts", None) is not None\n'  # noqa: E501
            "            and not current_platform.has_device_capability(110)\n"
            "        ):\n"
            "            assert query is not None and output_gate is not None\n"
            "            from experiments.serving.qwen4_latency.kernels import qsa_last_rows\n"  # noqa: E501
            "\n"
            "            qsa_last_rows(\n"
            "                self, main_metadata, indexer_metadata, query, output_gate,\n"  # noqa: E501
            "                selected, selected_positions, output, trim_rows,\n"
            "            )\n"
            "            return\n" + _QSA_IMPL_CALL,
        ),
        (
            _QSA_FORWARD,
            "        positions: torch.Tensor,\n"
            "        hidden_states: torch.Tensor,\n"
            "        trim_rows: torch.Tensor | None = None,\n"
            "    ) -> torch.Tensor:\n"
            "        qkv, _ = self.qkv_proj(hidden_states)",
        ),
        (
            _QSA_OUTPUT,
            "            gate,\n"
            "            qkv,\n"
            "            trim_rows,\n"
            "        )\n"
            "        if trim_rows is not None:\n"
            "            attn_output = attn_output[trim_rows]\n"
            "        flat_output = attn_output.reshape(attn_output.shape[0], -1)",
        ),
    ],
}

# FlashInfer's NVFP4 QSA kernel attends a group of G query tokens over the
# union of their selected blocks; its policy (fitted on GB300 with base
# Qwen 4 selections) picks G8 for our prefills. Force G16 where it picks G8,
# in case the fine-tuned indexer's neighbours overlap more.
PATCHES["qsa_nvfp4_g16"] = {
    "file": "models/qwen4_exp/nvidia/ops/qsa_nvfp4.py",
    "stock_sha256": "4f7071c0cd864767a8e20ce71c902d788987663ec6541bb4eaf4f851f26e7968",  # noqa: E501
    "anchor": (
        "    # Empty requests and padded rows do not have request-aligned query"
        " groups.\n"
    ),
    "insert_before": "    if group == 8:\n        group = 16\n",
}

# QSA prefill of a single request on FA4 (training's kernel) up to
# GLEIPNIR_QSA_FA4_MAX keys, on top of trim_qsa_rows (one patch per file).
# The builder records the request's key length on the host.
_QSA_BUILDER = (
    "            seq_lens=cm.seq_lens[: cm.num_reqs],\n"
    "        )\n"
    "        if self.is_nvfp4 and cm.num_actual_tokens:"
)
_QSA_FA4_BRANCH = (
    '        kv_len = getattr(main_metadata, "gleipnir_kv_len", 0)\n'
    "        if (\n"
    "            trim_rows is None\n"
    "            and kv_len\n"
    "            and self.impl.is_nvfp4\n"
    "            and self.index_group is None\n"
    "            and main_metadata.max_query_len > self._max_decode_query_len\n"
    "        ):\n"
    "            from experiments.serving.qwen4_latency import qsa_fa4\n"
    "\n"
    "            if kv_len <= qsa_fa4.max_kv():\n"
    "                assert query is not None and output_gate is not None\n"
    "                qsa_fa4.qsa_fa4_prefill(\n"
    "                    self, main_metadata, query, output_gate, selected,\n"
    "                    selected_positions, output, num_tokens, kv_len,\n"
    "                )\n"
    "                return\n"
)
PATCHES["trim_qsa_rows_fa4"] = {
    "file": PATCHES["trim_qsa_rows"]["file"],
    "stock_sha256": PATCHES["trim_qsa_rows"]["stock_sha256"],
    "edits": [
        (
            anchor,
            replacement.replace(_QSA_IMPL_CALL, _QSA_FA4_BRANCH + _QSA_IMPL_CALL)
            if anchor == _QSA_IMPL_CALL
            else replacement,
        )
        for anchor, replacement in PATCHES["trim_qsa_rows"]["edits"]
    ]
    + [
        (
            _QSA_BUILDER,
            "            seq_lens=cm.seq_lens[: cm.num_reqs],\n"
            "        )\n"
            "        metadata.gleipnir_kv_len = (\n"
            "            cm.max_seq_len if cm.num_reqs == 1 else 0\n"
            "        )\n"
            "        if self.is_nvfp4 and cm.num_actual_tokens:",
        )
    ],
}

# Hopper: one request's prefill on our grouped kernel (16 rows over the union of
# their selected blocks) instead of FlashInfer's one-row generic kernel.
PATCHES["qsa_grouped_hopper"] = {
    "file": PATCHES["trim_qsa_rows"]["file"],
    "stock_sha256": PATCHES["trim_qsa_rows"]["stock_sha256"],
    "edits": [
        (
            _QSA_BUILDER,
            "            seq_lens=cm.seq_lens[: cm.num_reqs],\n"
            "        )\n"
            "        metadata.gleipnir_kv_len = (\n"
            "            cm.max_seq_len if cm.num_reqs == 1 else 0\n"
            "        )\n"
            "        if self.is_nvfp4 and cm.num_actual_tokens:",
        ),
        (
            "            qsa_nvfp4_paged_attention(\n                query,\n",
            '            kv_len = getattr(attn_metadata, "gleipnir_kv_len", 0)\n'
            "            if kv_len and use_prefill_config:\n"
            "                from experiments.serving.gleipnir2_h100 import qsa_grouped\n"  # noqa: E501
            "\n"
            "                if qsa_grouped.usable(num_tokens, kv_len):\n"
            "                    qsa_grouped.attend(\n"
            "                        query, key_cache, value_cache, block_indices,\n"
            "                        attn_metadata.block_table[0], positions, kv_len,\n"  # noqa: E501
            "                        out, output_gate,\n"
            "                    )\n"
            "                    return output\n"
            "            qsa_nvfp4_paged_attention(\n                query,\n",
        ),
    ],
}

# FP8 queries (unit scale, as vLLM's FP8-cache path) on the NVFP4 cache:
# FlashInfer's sparse kernel then converts the NVFP4 K/V to FP8 (instead of
# exact BF16) and runs QK and PV on FP8 tensor cores.
PATCHES["qsa_fp8_query"] = {
    "file": "models/qwen4_exp/nvidia/ops/qsa_prepare.py",
    "stock_sha256": "a13ef933b5fd1ae8b0b19247b4c5cb5206ac4322b220ba2ff497546d9c00f863",  # noqa: E501
    "anchor": (
        "    main_q_dtype = torch.bfloat16 if main_nvfp4 else main_kv_cache.dtype\n"
    ),
    "replace": (
        "    main_q_dtype = torch.float8_e4m3fn if main_nvfp4 else main_kv_cache.dtype\n"  # noqa: E501
    ),
}

# FlashInfer's direct sparse-attention kernel, forked (qsa_direct.py). It carries
# qsa_nvfp4_g16 (same file). The gate may arrive as a strided view of QKV.
PATCHES["qsa_direct"] = {
    "file": PATCHES["qsa_nvfp4_g16"]["file"],
    "stock_sha256": PATCHES["qsa_nvfp4_g16"]["stock_sha256"],
    "edits": [
        (
            PATCHES["qsa_nvfp4_g16"]["anchor"],
            PATCHES["qsa_nvfp4_g16"]["insert_before"]
            + PATCHES["qsa_nvfp4_g16"]["anchor"],
        ),
        (
            "    k_hnd, v_hnd = k.transpose(1, 2), v.transpose(1, 2)\n",
            "    from experiments.serving.qwen4_latency.qsa_direct import prefill_direct\n"  # noqa: E501
            "\n"
            "    if prefill_direct(\n"
            "        q, k, v, block_ids, table, token_to_req, positions, metadata,\n"
            "        1 if force_single_query else metadata.group, compress_ratio,\n"
            "        is_prefill, out, gate,\n"
            "    ):\n"
            "        return\n"
            "    gate = gate.contiguous()\n"
            "    k_hnd, v_hnd = k.transpose(1, 2), v.transpose(1, 2)\n",
        ),
        (  # Its scratch and offsets must exist before a graph captures them.
            "    return QSAPrimTSMetadata(\n"
            "        group,\n"
            "        routes,\n"
            "        offsets,\n"
            "        query_layout,\n"
            "        eager_plan_limit,\n"
            "        prefill_plan_limit,\n"
            "        max_seq_len,\n"
            "        device,\n"
            "        workspace_buffer,\n"
            "        cache_group,\n"
            "    )\n",
            "    from experiments.serving.qwen4_latency.qsa_direct import prepare_direct\n"  # noqa: E501
            "\n"
            "    return prepare_direct(QSAPrimTSMetadata(\n"
            "        group, routes, offsets, query_layout, eager_plan_limit,\n"
            "        prefill_plan_limit, max_seq_len, device, workspace_buffer,\n"
            "        cache_group,\n"
            "    ))\n",
        ),
    ],
}

# The same, with the batch's attention metadata built when first read.
PATCHES["qsa_direct_late"] = {
    **PATCHES["qsa_direct"],
    "edits": [
        *PATCHES["qsa_direct"]["edits"],
        (
            "def build_qsa_nvfp4_primts_metadata(\n",
            "from experiments.serving.qwen4_latency.qsa_direct import late_metadata  # noqa: E402\n"  # noqa: E501
            "\n\n"
            "@late_metadata\n"
            "def build_qsa_nvfp4_primts_metadata(\n",
        ),
    ],
}

# Prepare hands on the gate as a view of QKV instead of copying it; only
# qsa_direct reads such a view without a copy.
_QSA_GATE_VIEW = [
    (
        "            gate = tl.load(src + MAIN_D + dims)\n"
        "            tl.store(main_gate_out_ptr + out + dims, gate)\n",
        "",
    ),
    (
        "    main_gate_out = main_qkv.new_empty(num_tokens, num_main_q_heads, main_head_dim)\n",  # noqa: E501
        "    main_gate_out = main_qkv[\n"
        "        :num_tokens, : 2 * num_main_q_heads * main_head_dim\n"
        "    ].unflatten(1, (num_main_q_heads, 2, main_head_dim))[:, :, 1]\n",
    ),
    (
        "    main_q_out = torch.empty_like(main_gate_out, dtype=main_q_dtype)\n",
        "    main_q_out = torch.empty(\n"
        "        main_gate_out.shape, dtype=main_q_dtype, device=main_qkv.device\n"
        "    )\n",
    ),
]
PATCHES["qsa_gate_view"] = {  # BF16 queries
    "file": PATCHES["qsa_fp8_query"]["file"],
    "stock_sha256": PATCHES["qsa_fp8_query"]["stock_sha256"],
    "edits": _QSA_GATE_VIEW,
}
PATCHES["qsa_fp8_query_gate_view"] = {
    "file": PATCHES["qsa_fp8_query"]["file"],
    "stock_sha256": PATCHES["qsa_fp8_query"]["stock_sha256"],
    "edits": [
        (PATCHES["qsa_fp8_query"]["anchor"], PATCHES["qsa_fp8_query"]["replace"]),
        *_QSA_GATE_VIEW,
    ],
}

# GDN prefill on FlashInfer's cuDNN backend (cuDNN's fused SM100 linear
# attention) wherever the call needs no state checkpoints and no separate
# write rows, which that backend lacks; FlashInfer's own kernels otherwise.
PATCHES["gdn_cudnn"] = {
    "file": "model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py",
    "stock_sha256": "59eb5bc9e66507cc7495844eeb2ebfce4a08da119545c2d6ed3e54adc2b6b55f",  # noqa: E501
    "edits": [
        (
            "    result = chunk_gated_delta_rule_fi(\n",
            "    gleipnir_cudnn = (\n"
            "        state_checkpoints is None\n"
            "        and output_state_indices is None\n"
            "        and q.shape[0] >= 64\n"
            "    )\n"
            "    result = chunk_gated_delta_rule_fi(\n",
        ),
        (
            "        use_cp=use_cp,\n"
            "        state_indices=state_indices,\n"
            '        backend="flashinfer",\n',
            "        use_cp=False if gleipnir_cudnn else use_cp,\n"
            "        state_indices=state_indices,\n"
            '        backend="cudnn" if gleipnir_cudnn else "flashinfer",\n',
        ),
        (
            # Take the route that reads and writes each sequence's own slot
            # (zeroed when fresh) from 64 tokens, not 8,192: cuDNN supports
            # it, not separate write rows; the cuDNN call itself runs non-CP.
            "        use_cp = (\n"
            "            attn_metadata.num_prefill_tokens >= _FI_GDN_PREFILL_CP_MIN_TOKENS\n",  # noqa: E501
            "        use_cp = (\n            attn_metadata.num_prefill_tokens >= 64\n",
        ),
    ],
}

# Qwen 4's tokenizer is tiktoken behind a slow Transformers tokenizer, whose
# __call__ (what vLLM's renderer uses) splits and maps tokens in Python: 7.1
# ms per benchmark prompt against 1.4 ms for the same ids from tiktoken. Plain
# text prompts go straight to the tokenizer's own tiktoken encoding, as its
# encode() does, or to Gigatoken when GLEIPNIR_GIGATOKEN_JSON names the
# checked tokenizer.json of gigatoken_json.py; anything else (offsets, pairs,
# batches) keeps the slow path.
PATCHES["qwen4_fast_tokenize"] = {
    "file": "tokenizers/hf.py",
    "stock_sha256": "ace67fc3e51f57519c886a759779ce238598e70eb1eaefec7bc14b876545649c",  # noqa: E501
    "edits": [
        (
            "        def __reduce__(self):\n"
            "            return get_cached_tokenizer, (tokenizer,)\n",
            '        if hasattr(tokenizer, "_encode_text_piece"):\n'
            "\n"
            # GLEIPNIR_GIGATOKEN_JSON: Gigatoken on gigatoken_json.py's file.
            '            _gleipnir_json = __import__("os").environ.get(\n'
            '                "GLEIPNIR_GIGATOKEN_JSON"\n'
            "            )\n"
            "            _gleipnir_fast = (\n"
            '                __import__("gigatoken").Tokenizer(_gleipnir_json)\n'
            "                if _gleipnir_json\n"
            "                else None\n"
            "            )\n"
            "\n"
            "            def __call__(self, text=None, *args, **kwargs):\n"
            "                plain = {\n"
            '                    "truncation", "max_length", "add_special_tokens"\n'
            "                }\n"
            "                if args or set(kwargs) - plain or type(text) is not str:\n"
            "                    return super().__call__(text, *args, **kwargs)\n"
            "                from transformers import BatchEncoding\n"
            "\n"
            "                if self._gleipnir_fast is not None:\n"
            "                    ids = self._gleipnir_fast.encode(text).tolist()\n"
            "                else:\n"
            "                    piece = self._encode_text_piece\n"
            "                    ids = piece(text, allow_special=True)\n"
            '                if kwargs.get("add_special_tokens", True):\n'
            "                    ids = self.build_inputs_with_special_tokens(ids)\n"
            '                limit = kwargs.get("max_length")\n'
            '                cut = kwargs.get("truncation") and limit\n'
            "                if cut and len(ids) > limit:\n"
            '                    left = self.truncation_side == "left"\n'
            "                    ids = ids[-limit:] if left else ids[:limit]\n"
            "                return BatchEncoding(\n"
            '                    {"input_ids": ids, "attention_mask": [1] * len(ids)}\n'
            "                )\n"
            "\n"
            "        def __reduce__(self):\n"
            "            return get_cached_tokenizer, (tokenizer,)\n",
        ),
    ],
}

# ---- Toward 200K tokens/s (2026-12-23): kernels of csrc/, built by build.sh ----

# Hyper-connection sublayers of long prefills over E4M3 normalized streams.
PATCHES["hc_fp8"] = {
    "file": "models/qwen4_exp/nvidia/hyperconnection.py",
    "stock_sha256": "8d1910dea9354fe5bae42dec1c0bc0faa2cd1799af95e7b744701953c77eaec4",  # noqa: E501
    "anchor": "        hidden_states, xn = hc_combine_norm(\n",
    "insert_before": (
        "        from experiments.serving.qwen4_latency.hc_fp8 import (\n"
        "            combine_and_mix_fp8,\n"
        "        )\n"
        "\n"
        "        done = combine_and_mix_fp8(\n"
        "            self, hidden_states, prev_block_output, prev_injection\n"
        "        )\n"
        "        if done is not None:\n"
        "            return done\n"
    ),
}

# With GLEIPNIR_HC_FP4=1, take a block input's NVFP4 copy from the hc_fp8 mix
# that made it instead of quantizing it again (same arithmetic).
PATCHES["nvfp4_from_mix"] = {
    "file": "_custom_ops.py",
    "stock_sha256": "94283c832be80dc9d45b5d9e63ba775471c5199f3832b913580105856ebf188b",  # noqa: E501
    "anchor": (
        "    if use_8x4_sf_layout:\n"
        "        output, output_scale = flashinfer_quant_nvfp4_8x4_sf_layout(\n"
    ),
    "insert_before": (
        "    if not use_8x4_sf_layout:\n"
        "        from experiments.serving.qwen4_latency.hc_fp8 import lookup_nvfp4\n"
        "\n"
        "        ready = lookup_nvfp4(\n"
        "            input, input_global_scale, is_sf_swizzled_layout, padded_n\n"
        "        )\n"
        "        if ready is not None:\n"
        "            return ready\n"
    ),
}

# QSA prefill selection in one kernel (scores, top 512, ties to the lower block).
PATCHES["qsa_fused_select"] = {
    "file": "models/qwen4_exp/nvidia/qsa_indexer.py",
    "stock_sha256": "36099fd07515359669518fbbbefc0bd59de7afe3ac382e76d020f699d4516202",  # noqa: E501
    "anchor": "            prefill_slice = slice(num_decode_tokens, num_tokens)\n",
    "insert_before": (
        "            from experiments.serving.qwen4_latency.qsa_select import (\n"
        "                select_fused,\n"
        "            )\n"
        "\n"
        "            if select_fused(\n"
        "                q,\n"
        "                compressed_key_cache,\n"
        "                compressed_metadata,\n"
        "                visible_blocks,\n"
        "                block_indices,\n"
        "            ):\n"
        "                return out, main_outputs\n"
    ),
}

# The shared expert as expert 256 of the routed kernel; both patches together
# (each also carries the adopted patch of its file).
PATCHES["cutedsl_fold_shared"] = {
    "file": PATCHES["cutedsl_deterministic_finalize"]["file"],
    "stock_sha256": PATCHES["cutedsl_deterministic_finalize"]["stock_sha256"],
    "edits": [
        (
            PATCHES["cutedsl_deterministic_finalize"]["anchor"],
            PATCHES["cutedsl_deterministic_finalize"]["replace"],
        ),
        (
            "        per_token_kwargs = (\n",
            "        from experiments.serving.qwen4_latency.shared_fold import (\n"
            "            append_shared,\n"
            "        )\n"
            "\n"
            "        topk_ids, topk_weights = append_shared(self, topk_ids, topk_weights)\n"  # noqa: E501
            "        per_token_kwargs = (\n",
        ),
    ],
}
_FOLD_CALL = (
    "            return super().forward(hidden_states, already_sequence_parallel)\n"
    "\n"
    "        stream = self._shared_stream\n"
)
PATCHES["trim_last_layer_attn_fold_shared"] = {
    "file": PATCHES["trim_last_layer_attn"]["file"],
    "stock_sha256": PATCHES["trim_last_layer_attn"]["stock_sha256"],
    "edits": [
        *PATCHES["trim_last_layer_attn"]["edits"],
        (
            _FOLD_CALL,
            "            return super().forward(hidden_states, already_sequence_parallel)\n"  # noqa: E501
            "\n"
            "        from experiments.serving.qwen4_latency.shared_fold import folded_moe\n"  # noqa: E501
            "\n"
            "        folded = folded_moe(self, hidden_states)\n"
            "        if folded is not None:\n"
            "            return folded\n"
            "        stream = self._shared_stream\n",
        ),
    ],
}


# With prefix caching, a prompt that saves a checkpoint made every GDN layer
# group rebuild the same metadata; share it (prefix_metadata.py).
PATCHES["share_checkpoint_metadata"] = {
    "file": "v1/worker/gpu/attn_utils.py",
    "stock_sha256": "0ea3652e334080061fb130035ef7de621e84c2bb09526b8a251fbb77fab3f6ab",  # noqa: E501
    "edits": [
        (
            "            if reuse_key in cached_metadata:\n",
            "            shared = None\n"
            "            if common_attn_metadata.mamba_prefill_checkpoints is not None:\n"  # noqa: E501
            "                from experiments.serving.qwen4_latency import prefix_metadata\n"  # noqa: E501
            "\n"
            "                if attn_metadata_builder.supports_update_block_table:\n"
            "                    shared = prefix_metadata.share(\n"
            "                        cached_metadata, attn_group, attn_metadata_builder,\n"  # noqa: E501
            "                        common_attn_metadata, slot_mapping,\n"
            "                    )\n"
            "            if shared is not None:\n"
            "                metadata = shared\n"
            "            elif reuse_key in cached_metadata:\n",
        ),
        (
            "            if reuse_key is not None and reuse_key not in cached_metadata:\n",  # noqa: E501
            "            if common_attn_metadata.mamba_prefill_checkpoints is not None:\n"  # noqa: E501
            "                cached_metadata.setdefault(\n"
            "                    prefix_metadata.key(attn_group, attn_metadata_builder),\n"  # noqa: E501
            "                    metadata,\n"
            "                )\n"
            "            if reuse_key is not None and reuse_key not in cached_metadata:\n",  # noqa: E501
        ),
    ],
}

# Per-token tables for vLLM's Triton convolution, built and uploaded for every
# prefill, although the fused prefill convolution never reads them. Batches
# that also decode still build them; so does the Triton path if it is reached.
PATCHES["lazy_conv_tables"] = {
    "file": "v1/attention/backends/gdn_attn.py",
    "stock_sha256": "d8d2003c8c9fef268d1cdfad7dbe0b4ab703463a0479a36962435f6a32366017",  # noqa: E501
    "edits": [
        (
            "            nums_dict, batch_ptr, token_chunk_offset_ptr = (\n"
            "                compute_causal_conv1d_metadata(\n"
            "                    non_spec_query_start_loc_cpu,\n"
            "                    device=query_start_loc.device,\n"
            "                )\n"
            "            )\n",
            "            if (\n"
            '                self.gdn_prefill_backend != "flashinfer"\n'
            "                or spec_sequence_masks is not None\n"
            "                or num_decodes > 0\n"
            "            ):\n"
            "                nums_dict, batch_ptr, token_chunk_offset_ptr = (\n"
            "                    compute_causal_conv1d_metadata(\n"
            "                        non_spec_query_start_loc_cpu,\n"
            "                        device=query_start_loc.device,\n"
            "                    )\n"
            "                )\n",
        )
    ],
}
PATCHES["lazy_conv_tables_fallback"] = {
    "file": "model_executor/layers/mamba/ops/causal_conv1d.py",
    "stock_sha256": "cdb56a56fbe1ef8a642d767937c312374ad5d100d86fe5a64750ad963886838b",  # noqa: E501
    "edits": [
        (
            "    if metadata is not None:\n        nums_dict = metadata.nums_dict\n",
            "    if metadata is not None and metadata.nums_dict is not None:\n"
            "        nums_dict = metadata.nums_dict\n",
        )
    ],
}


# Leave a layer's attention residual unwritten; its MLP combine redoes the sum
# bit for bit (hc_fp8.DeferredResidual). Not in the last, trimmed layer.
PATCHES["defer_residual"] = {
    "file": PATCHES["trim_last_layer_attn_fold_shared"]["file"],
    "stock_sha256": PATCHES["trim_last_layer_attn_fold_shared"]["stock_sha256"],
    "edits": [
        *PATCHES["trim_last_layer_attn_fold_shared"]["edits"],
        (
            "            hidden_states, block_input, injection = attn_hc.combine_and_mix(\n",  # noqa: E501
            "            attn_hc._gleipnir_defer = trim_rows is None\n"
            "            hidden_states, block_input, injection = attn_hc.combine_and_mix(\n",  # noqa: E501
        ),
    ],
}


# The request path of one request at a time, and its preparation (README, "Round
# 4"). None changes a kernel's input, so scores must be bit-identical.
_CORE = "bc64bb46d392b0769e6fcf98ee604f9b71d0bd2f6825281b3a1c316cb1a1eb7e"
_IO = "from experiments.serving.qwen4_latency.engine_io import "
PATCHES["engine_direct_io"] = {
    "file": "v1/engine/core.py",
    "stock_sha256": _CORE,
    "edits": [
        (
            "        self.output_queue = queue.Queue[tuple[int, EngineCoreOutputs] | bytes]()\n",  # noqa: E501
            f"        {_IO}InputHandoff, OutputQueue\n"
            "\n"
            "        self.output_queue = OutputQueue()\n"
            "        self.input_handoff = InputHandoff()\n",
        ),
        (
            "                    req = self.input_queue.get(block=block)\n",
            "                    req = self.input_handoff.get(self.input_queue, block)\n",  # noqa: E501
        ),
        (  # The loop bodies become functions either thread can call.
            "            while True:\n"
            "                for input_socket, _ in poller.poll():\n",
            "            def receive(ready):\n"
            "                for input_socket, _ in ready:\n",
        ),
        (
            "                    # Push to input queue for core busy loop.\n"
            "                    self.input_queue.put_nowait((request_type, request))\n",  # noqa: E501
            "                    # Push to input queue for core busy loop.\n"
            "                    self.input_queue.put_nowait((request_type, request))\n"  # noqa: E501
            "\n"
            "            self.input_handoff.serve(poller, receive)\n",
        ),
        (
            "            while True:\n"
            "                output = self.output_queue.get()\n",
            "            def send(items):\n              for output in items:\n",
        ),
        (
            "                elif len(reuse_buffers) < max_reuse_bufs:\n"
            "                    # Limit the number of buffers to reuse.\n"
            "                    reuse_buffers.append(buffer)\n",
            "                elif len(reuse_buffers) < max_reuse_bufs:\n"
            "                    # Limit the number of buffers to reuse.\n"
            "                    reuse_buffers.append(buffer)\n"
            "\n"
            "            self.output_queue.serve(send, EngineCoreProc.ENGINE_CORE_DEAD)\n",  # noqa: E501
        ),
    ],
}
# Poll for the answer's copy instead of sleeping until the GPU's interrupt.
PATCHES["output_event_spin"] = {
    "file": "v1/worker/gpu/async_utils.py",
    "stock_sha256": "19d993f393b3c5f54d89484889116d457711f52a769ae3367609932b710fba44",
    "edits": [
        (
            "        # Blocking (sleep) event to avoid busy-polling the accelerator driver lock.\n"  # noqa: E501
            "        self.copy_event = torch.Event(blocking=True)\n"
            "        self._has_fault: torch.Tensor | None = None\n",
            "        self.copy_event = torch.Event(blocking=False)\n"
            "        self._has_fault: torch.Tensor | None = None\n",
        )
    ],
}
# Hash a block's tokens as int32 bytes: the same cache keys up to renaming,
# without a Python integer per token.
PATCHES["hash_packed_tokens"] = {
    "file": "v1/core/kv_cache_utils.py",
    "stock_sha256": "ffac984988ac0d2d250d4536c01bf4344c193130ad702ff2c0f34fde4907a88d",
    "edits": [
        (
            "    curr_block_token_ids_tuple = tuple(curr_block_token_ids)\n"
            "    return BlockHash(\n"
            "        hash_function((parent_block_hash, curr_block_token_ids_tuple, extra_keys))\n"  # noqa: E501
            "    )\n",
            "    from array import array\n"
            "\n"
            "    packed = curr_block_token_ids\n"
            "    if not (isinstance(packed, array) and packed.typecode == 'i'):\n"
            "        packed = array('i', packed)\n"
            "    return BlockHash(\n"
            "        hash_function((parent_block_hash, packed.tobytes(), extra_keys))\n"  # noqa: E501
            "    )\n",
        )
    ],
}
# Upload a new request's sampling settings after the forward is launched.
PATCHES["late_sampler_writes"] = {
    "file": "v1/worker/gpu/model_runner.py",
    "stock_sha256": "25ff673eff36c8fb7cf6cebd25a28596cf408b6db9c18fc461299bfb595f0bb2",
    "edits": [
        (
            "            self.model_state.apply_staged_writes()\n"
            "            if self.sampler is not None:\n"
            "                self.sampler.apply_staged_writes()\n",
            "            self.model_state.apply_staged_writes()\n"
            "            self.sampler_writes_staged = self.sampler is not None\n",
        ),
        (
            "        sampler_output, num_sampled, num_rejected = self.sample(\n",
            "        if getattr(self, 'sampler_writes_staged', False):\n"
            "            self.sampler_writes_staged = False\n"
            "            self.sampler.apply_staged_writes()\n"
            "        sampler_output, num_sampled, num_rejected = self.sample(\n",
        ),
    ],
}

# Check and pack a prompt's token ids once, not with a Python loop for each.
PATCHES["pack_ids_once_check"] = {
    "file": "renderers/base.py",
    "stock_sha256": "46c234105f038749dbf979a6df42ff5d08da40c08ea7820f110a38951321e7e3",
    "edits": [
        (
            "        max_input_id = max(token_ids)\n"
            "        min_input_id = min(token_ids)\n",
            f"        {_IO}id_range\n"
            "\n"
            "        max_input_id, min_input_id = id_range(token_ids)\n",
        )
    ],
}
PATCHES["pack_ids_once_send"] = {
    "file": "v1/engine/core_client.py",
    "stock_sha256": "2371606978022ff93852d38c525eb040c077fb527aebb2bb3e240d8904a7ec31",
    "edits": [
        (
            '    packed = np.frombuffer(array("i", request.prompt_token_ids), dtype=np.int32)\n',  # noqa: E501
            f"    {_IO}pack_ids\n\n    packed = pack_ids(request.prompt_token_ids)\n",
        )
    ],
}
# Shorter Triton launches in the engine's process (triton_launch.py).
PATCHES["triton_short_launch"] = {
    "file": "v1/worker/gpu_worker.py",
    "stock_sha256": "e0599b36caba10e4cac077af1b02b2609f62cc9535fbb9d6d9912a705643ff15",
    "edits": [
        (
            "logger = init_logger(__name__)\n",
            "logger = init_logger(__name__)\n"
            "from experiments.serving.qwen4_latency.triton_launch import install  # noqa: E402\n"  # noqa: E501
            "\n"
            "install()\n",
        )
    ],
}


# ---- Gleipnir 2 on an H100: stable vLLM 0.36.0 ----

# The same edits fit these files of 0.36.0; their differences from the audited
# build are elsewhere in each file.
STOCK_0_36 = {
    "_custom_ops.py": "17adad4f9f2a521dfb1ea332edead58d70fe4e389b13ce0299727b3eab09b340",  # noqa: E501
    "model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py": "4ff04722b98889e08d8d54d74534e25257de1b33be26906579f3b979345328e4",  # noqa: E501
    "model_executor/layers/mamba/ops/causal_conv1d.py": "20a07656627581e435db08b2409569f79d7dc29fd6e43baed5e8ff729cd4ecb1",  # noqa: E501
    "models/qwen4_exp/nvidia/ops/qsa_prepare.py": "f436170c0ed7a24b42364a2897ba585365e60eafc1dc34d85b22558fd78156f0",  # noqa: E501
    "renderers/base.py": "8386d54134eea50929929f56fc8ae31a5fef5196a76b90d5a8fc82769686b853",  # noqa: E501
    "v1/attention/backends/gdn_attn.py": "a95cf55832363b99b746af84ef731366ed51d78213fd4375320fe8ccf178e195",  # noqa: E501
    "v1/core/kv_cache_utils.py": "9b2b1974bb8bd8b34b522e5a29b20d10e1d49110c12e105c3d107980e2f02d38",  # noqa: E501
    "v1/engine/core.py": "97a0f146fd8011002daccd4a12bf6d4f5395c72d9d9ec48d3c091420b9022e02",  # noqa: E501
    "v1/worker/gpu/attn_utils.py": "e220fb93b58ce6910c5571620bc5992a104d4ab59baabe491dc170666bec7b8f",  # noqa: E501
    "v1/worker/gpu/model_runner.py": "bcb66d547d0fa58497fc430c3df484de9ebff3e04f0b999d43ee5eb8571bbf51",  # noqa: E501
    "v1/worker/gpu_worker.py": "b71ee2a6305f29c5fc38837c6fd8918a84f555f8193c711dc0f2d10e66a7103b",  # noqa: E501
}

# lazy_conv_tables, whose anchor 0.36.0 rewrote.
_CONV_TABLES = (
    "            nums_dict, batch_ptr, token_chunk_offset_ptr = (\n"
    "                compute_causal_conv1d_metadata(\n"
    "                    prefill_query_start_loc_cpu\n"
    "                    if convolve_decodes_separately\n"
    "                    else non_spec_query_start_loc_cpu,\n"
    "                    device=query_start_loc.device,\n"
    "                )\n"
    "            )\n"
)
PATCHES["lazy_conv_tables_0_36"] = {
    "file": PATCHES["lazy_conv_tables"]["file"],
    "stock_sha256": STOCK_0_36[PATCHES["lazy_conv_tables"]["file"]],
    "edits": [
        (
            _CONV_TABLES,
            "            if (\n"
            '                self.gdn_prefill_backend != "flashinfer"\n'
            "                or spec_sequence_masks is not None\n"
            "                or num_decodes > 0\n"
            "            ):\n" + textwrap.indent(_CONV_TABLES, "    "),
        )
    ],
}

# The hyper-connection sublayers of long prefills on Hopper (hc_hopper.py), and
# the deferred attention residual that needs them.
PATCHES["hc_hopper"] = {
    "file": PATCHES["hc_fp8"]["file"],
    "stock_sha256": PATCHES["hc_fp8"]["stock_sha256"],
    "anchor": PATCHES["hc_fp8"]["anchor"],
    "insert_before": (
        "        from experiments.serving.gleipnir2_h100 import hc_hopper\n"
        "\n"
        "        done = hc_hopper.combine_and_mix(\n"
        "            self, hidden_states, prev_block_output, prev_injection\n"
        "        )\n"
        "        if done is not None:\n"
        "            return done\n"
    ),
}
PATCHES["trim_last_layer_defer_residual"] = {
    "file": PATCHES["trim_last_layer"]["file"],
    "stock_sha256": PATCHES["trim_last_layer"]["stock_sha256"],
    "edits": [
        *PATCHES["trim_last_layer"]["edits"],
        PATCHES["defer_residual"]["edits"][-1],
    ],
}

# The same with the shared expert folded into the FP8 routed kernel
# (gleipnir2_h100/shared_fold.py).
PATCHES["trim_last_layer_defer_residual_hopper_fold_shared"] = {
    **PATCHES["trim_last_layer_defer_residual"],
    "edits": [
        *PATCHES["trim_last_layer_defer_residual"]["edits"],
        (
            _FOLD_CALL,
            "            return super().forward(hidden_states, already_sequence_parallel)\n"  # noqa: E501
            "\n"
            "        from experiments.serving.gleipnir2_h100 import shared_fold\n"
            "\n"
            "        return shared_fold.folded_moe(self, hidden_states)\n"
            "        stream = self._shared_stream\n",
        ),
    ],
}

# Long contexts: block selection from tile maxima (threshold_select.py).
PATCHES["qsa_threshold_select"] = {
    "file": PATCHES["qsa_fused_select"]["file"],
    "stock_sha256": PATCHES["qsa_fused_select"]["stock_sha256"],
    "anchor": PATCHES["qsa_fused_select"]["anchor"],
    "insert_before": (
        "            from experiments.serving.gleipnir2_h100 import threshold_select\n"
        "\n"
        "            if threshold_select.select_prefill(\n"
        "                self,\n"
        "                q,\n"
        "                compressed_key_cache,\n"
        "                compressed_metadata,\n"
        "                visible_blocks,\n"
        "                block_indices,\n"
        "            ):\n"
        "                return out, main_outputs\n"
    ),
}


def audited(patch: dict, digest: str) -> bool:
    """Whether a stock file is one the patch was checked against."""
    return digest in (patch["stock_sha256"], STOCK_0_36.get(patch["file"]))


def patched(source: str, patch: dict) -> str:
    """Apply a patch's edits: ``edits`` [(anchor, replacement)], or one
    ``anchor`` with ``replace`` or ``insert_before``."""
    if "edits" in patch:
        edits = patch["edits"]
    elif "replace" in patch:
        edits = [(patch["anchor"], patch["replace"])]
    else:
        edits = [(patch["anchor"], patch["insert_before"] + patch["anchor"])]
    for anchor, replacement in edits:
        if source.count(anchor) != 1:
            raise ValueError(f"{patch['file']}: anchor differs from the audited build")
        source = source.replace(anchor, replacement)
    return source


def main() -> None:
    mode, names = sys.argv[1], sys.argv[2:] or list(PATCHES)
    root = Path(importlib.util.find_spec("vllm").origin).parent
    for name in names:
        patch = PATCHES[name]
        path = root / patch["file"]
        stock = path.with_name(path.name + ".stock")
        original = (stock if stock.is_file() else path).read_bytes()
        if not audited(patch, hashlib.sha256(original).hexdigest()):
            raise ValueError(f"{patch['file']} is not the audited file")
        if mode == "revert":
            path.write_bytes(original)
            print(f"{name}: stock restored")
        elif mode == "apply":
            stock.write_bytes(original)
            path.write_text(patched(original.decode(), patch))
            print(f"{name}: applied {hashlib.sha256(path.read_bytes()).hexdigest()}")
        else:
            raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
