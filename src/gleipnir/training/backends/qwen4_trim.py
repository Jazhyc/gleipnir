"""Run Qwen 4's final decoder layer only where the loss reads it.

The monitoring loss reads one hidden state per packed sequence, at its last
token (the decision position). Qwen 4's final layer is a sparse-attention (QSA)
layer, so it must still produce keys, values and the indexer's compressed keys
for every token; everything else (the query projection, the indexer's query
and top-k selection, attention, the output projection, both hyper-connection
writes, the MoE block and its hyper-connection read) runs only at the decision
positions. Other rows of the layer output are zero; the LM head reads only
decision positions (``logits_to_keep``), so they never reach the loss.

The selection reproduces Transformers' packed ``select_compression_indices``
for the decision rows, and attention runs the decision queries over every key
with SDPA, masked to each query's selection. Gradients are mathematically unchanged;
arithmetic differs only by kernel shape. The trimmed layer stores its
activations instead of joining gradient checkpointing (they are a few hundred
MB at 29K tokens, against the full layer's several GB).
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch
import torch.nn.functional as F

from gleipnir.training.packing import host_cuts

ATTRIBUTE = "_gleipnir_last_layer_trim"
# Decision rows run padded to a multiple of this (repeats of the last one):
# cuBLAS, not cuBLASLt, takes single-row GEMMs, which the training runtime's
# strict BF16 reductions refuse, and runs few-row GEMMs far below peak. The
# repeated rows are dropped before the output, so they get no gradient.
ROWS = 64


def _decoder_layers(model: Any) -> list[Any]:
    from transformers.models.qwen4_moe import modeling_qwen4_moe as module

    decoders = [
        m
        for m in model.modules()
        if isinstance(getattr(m, "layers", None), torch.nn.ModuleList)
        and any(isinstance(x, module.Qwen4MoeTextDecoderLayer) for x in m.layers)
    ]
    if len(decoders) != 1:
        raise ValueError(f"expected one Qwen 4 decoder, found {len(decoders)}")
    return list(decoders[0].layers)


def decision_rows(
    mask: torch.Tensor, positions: torch.Tensor, tokens: int, group_size: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``(query_counts, first_group, complete_groups)`` of the decision rows,
    each ``[1, n, 1]``: Transformers' packed selection bookkeeping, computed
    over every row as it does and then read at the decision rows."""
    counts = torch.atleast_2d(mask)[:, -(tokens + 1) :]
    increments = counts.diff(dim=1)
    query_counts = counts[:, 1:].masked_fill(increments == 0, 0)
    starts = torch.where(increments > 1, query_counts - 1, 0).cummax(dim=1)[0]
    query_counts = query_counts.index_select(1, positions)[..., None]
    first_group = starts.index_select(1, positions)[..., None] // group_size
    return query_counts, first_group, query_counts // group_size


@torch.no_grad()
def decision_indices(
    indexer: Any,
    hidden_states: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor],
    mask: torch.Tensor,
    positions: torch.Tensor,
) -> torch.Tensor:
    """KV indices ``[1, n, budget + group_size - 1]`` the decision queries
    attend to (-1 for none), as ``Qwen4MoeTextQSAIndexer`` selects them."""
    from transformers.models.qwen4_moe import modeling_qwen4_moe as module

    from gleipnir.kernels import qwen4_indexer

    tokens = hidden_states.shape[1]
    selected = positions.shape[0]
    head_dim = indexer.index_head_dim
    group_size = indexer.compress_ratio
    budget = indexer.token_budget
    cos, sin = position_embeddings
    # The projection runs on every row, as in the untrimmed layer, so the keys
    # are bit-identical; only the decision rows' queries are kept.
    qk = indexer.index_qk_proj(hidden_states)
    q, k = torch.split(
        qk,
        [
            indexer.index_n_heads * head_dim,
            indexer.index_kv_heads * head_dim,
        ],
        dim=-1,
    )
    q = indexer.q_layernorm(
        q.index_select(1, positions).reshape(1, selected, -1, head_dim)
    )
    q = module.apply_rotary_pos_emb(
        q,
        cos=cos.index_select(1, positions),
        sin=sin.index_select(1, positions),
        unsqueeze_dim=2,
    )
    k = k.reshape(1, tokens, -1, head_dim).squeeze(2)
    rope_dim = cos.shape[-1]
    states = torch.cat((k, cos.expand(1, -1, -1), sin.expand(1, -1, -1)), dim=-1)
    groups, _ = module.prepare_compression_groups(
        states, mask, group_size=group_size, tail=None
    )
    keys, cos_groups, sin_groups = groups.split([head_dim, rope_dim, rope_dim], dim=-1)
    k = indexer.k_layernorm(keys.float().mean(dim=2).to(k.dtype))
    k = module.apply_rotary_pos_emb(
        k.unsqueeze(2),
        cos=cos_groups[:, :, 0],
        sin=sin_groups[:, :, 0],
        unsqueeze_dim=2,
    ).squeeze(2)
    if q.dtype is torch.bfloat16 and k.dtype is torch.bfloat16:
        scores = qwen4_indexer.relu_head_sum_scores(q, k)
    else:
        scores = qwen4_indexer.reference_scores(q, k)

    query_counts, first_group, complete_groups = decision_rows(
        mask, positions, tokens, group_size
    )
    candidates = torch.arange(scores.shape[-1], device=scores.device)
    invalid = (candidates < first_group) | (candidates >= complete_groups)
    scores = scores.masked_fill(invalid, float("-inf"))
    chosen = qwen4_indexer.select_topk_indices(scores, budget // group_size)
    offsets = torch.arange(group_size, device=scores.device)
    indices = (chosen[..., None] * group_size + offsets).flatten(-2).clamp_min(-1)
    if indices.shape[-1] < budget:
        indices = F.pad(indices, (0, budget - indices.shape[-1]), value=-1)
    tail = complete_groups * group_size + offsets[:-1]
    indices = torch.cat((indices, tail.masked_fill(tail >= query_counts, -1)), dim=-1)
    counts = torch.atleast_2d(mask)
    return qwen4_indexer.count_positions(counts, indices) - 1 + counts[0, 0]


def decision_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    indices: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    """The decision queries over every key, masked to each one's selection.

    ``query [1, H, n, D]``, ``key``/``value [1, KV, T, D]``, ``indices
    [1, n, S]``; returns ``[1, n, H * D]``. Masked dense attention for a few
    queries costs little, and its backward is dense; gathering the selected
    keys instead made the backward a scatter-add, slow on repeated rows.
    """
    tokens = key.shape[2]
    index = indices[0].long()
    index = torch.where((index >= 0) & (index < tokens), index, tokens)
    mask = torch.zeros(
        index.shape[0], tokens + 1, dtype=torch.bool, device=index.device
    ).scatter_(1, index, True)[:, :tokens]
    output = F.scaled_dot_product_attention(
        query,
        key,
        value,
        attn_mask=mask[None, None],
        scale=scale,
        enable_gqa=True,
    )
    return output.transpose(1, 2).reshape(1, index.shape[0], -1)


def _write(stream: torch.Tensor, block: torch.Tensor, weights: torch.Tensor):
    return stream + (block.unsqueeze(-2) * weights.unsqueeze(-1)).flatten(-2)


def trimmed_layer_forward(
    layer: Any,
    hidden_states: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor],
    attention_mask: torch.Tensor | None = None,
    conv_mask: Any = None,
    cache: Any = None,
    ple_input_ids: Any = None,
    **kwargs: Any,
) -> torch.Tensor:
    from transformers.models.qwen4_moe import modeling_qwen4_moe as module

    cumulative = kwargs.get("cu_seq_lens_q")
    if (
        cumulative is None
        or cache is not None
        or hidden_states.shape[0] != 1
        or not isinstance(attention_mask, torch.Tensor)
    ):
        raise ValueError("Qwen 4 last-layer trim requires the packed training path")
    tokens = hidden_states.shape[1]
    if host_cuts(cumulative)[-1] != tokens:
        raise ValueError("packed boundaries do not cover the final layer input")
    decisions = cumulative[1:].long() - 1
    count = decisions.shape[0]
    positions = torch.cat((decisions, decisions[-1:].expand(-count % ROWS)))
    selected = positions.shape[0]
    attn = layer.self_attn
    head_dim = attn.head_dim

    mixed, stream, weights = layer.attn_hyper_connection(hidden_states)
    decision = mixed.index_select(1, positions)
    query, gate = torch.chunk(
        attn.q_proj(decision).view(1, selected, -1, head_dim * 2), 2, dim=-1
    )
    gate = gate.reshape(1, selected, -1)
    query = attn.q_norm(query).transpose(1, 2)
    key = attn.k_norm(attn.k_proj(mixed).view(1, tokens, -1, head_dim)).transpose(1, 2)
    value = attn.v_proj(mixed).view(1, tokens, -1, head_dim).transpose(1, 2)
    cos, sin = position_embeddings
    query = module.apply_rotary_pos_emb(
        query, cos=cos.index_select(1, positions), sin=sin.index_select(1, positions)
    )
    key = module.apply_rotary_pos_emb(key, cos=cos, sin=sin)
    indices = decision_indices(
        attn.indexer, mixed, position_embeddings, attention_mask, positions
    )
    width = None
    if (token_gate := kwargs.get("token_gate")) is not None:
        # TokenGate: the score bias and temperature as extra head channels.
        from gleipnir.training.token_gate import gate_channels

        module_gate, scores, cool = token_gate
        gain, temperature = module_gate(cool.index_select(0, positions))
        width = query.shape[-1]
        query, key, value = gate_channels(
            query, key, value, attn.scaling, gain, scores, temperature
        )
    output = decision_attention(query, key, value, indices, attn.scaling)
    if width is not None:
        output = output.view(1, selected, query.shape[1], -1)[..., :width].flatten(2)
    output = attn.o_proj(output * torch.sigmoid(gate))
    hidden = _write(
        stream.index_select(1, positions), output, weights.index_select(1, positions)
    )
    mixed, stream, weights = layer.mlp_hyper_connection(hidden)
    hidden = _write(stream, layer.mlp(mixed), weights)[:, :count]
    return hidden.new_zeros(hidden_states.shape).index_copy(1, decisions, hidden)


class Qwen4LastLayerTrim:
    """Switchable wrapper; disabled (or unpacked) calls run the full layer.

    Same interface as :class:`gleipnir.training.last_layer_trim.LastLayerTrim`,
    so its gradient-parity canary applies.
    """

    def __init__(self, model: Any) -> None:
        layers = _decoder_layers(model)
        self.layer_index = len(layers) - 1
        self.layer = layers[-1]
        if self.layer.layer_type == "linear_attention" or not hasattr(
            self.layer, "self_attn"
        ):
            raise ValueError("Qwen 4 last-layer trim needs a QSA final layer")
        if self.layer.ple is not None:
            raise ValueError("Qwen 4 last-layer trim does not cover a PLE layer")
        if getattr(self.layer, ATTRIBUTE, None) is not None:
            raise ValueError("last-layer trim is already installed")
        self.original: Callable[..., torch.Tensor] = self.layer.forward
        self.enabled = True
        self.calls = 0
        self.unpacked_calls = 0

        def forward(*args: Any, **kwargs: Any) -> torch.Tensor:
            if not self.enabled:
                return self.original(*args, **kwargs)
            if kwargs.get("cu_seq_lens_q") is None or kwargs.get("cache") is not None:
                # Unpacked diagnostics and cached decoding stay exact.
                self.unpacked_calls += 1
                return self.original(*args, **kwargs)
            self.calls += 1
            return trimmed_layer_forward(self.layer, *args, **kwargs)

        self.layer.forward = forward
        setattr(self.layer, ATTRIBUTE, self)

    def remove(self) -> None:
        del self.layer.forward
        delattr(self.layer, ATTRIBUTE)

    def metadata(self) -> dict:
        return {
            "enabled": self.enabled,
            "layer_index": self.layer_index,
            "trimmed_calls": self.calls,
            "unpacked_untrimmed_calls": self.unpacked_calls,
            "attention": "decision-query QSA selection, masked SDPA",
            "compiled": False,
            "gradient_checkpointing": "stored (trimmed layer bypasses checkpointing)",
        }
