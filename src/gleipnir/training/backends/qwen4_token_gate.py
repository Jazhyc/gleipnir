"""Packed Qwen 4 forwards with a TokenGate, on one device or split by layer.

The gate sits between the mixer and the MLP of decoder layer ``L``. Everything
up to there (the prefix) runs once per pack. Two branches then start from it:
the *full* branch keeps every token, the *pruned* branch keeps the selected
blocks, and both run layer ``L``'s MLP and all later layers. A branch gathers
all hyper-connection streams of its tokens and keeps their original rotary
positions; its Gated DeltaNet layers start from an empty state.

Every sparse-attention layer above the gate multiplies its queries by a
temperature and adds the block scores to its logits. The frozen indexer that
picks the keys does not see the scores.

A :class:`GatedStage` holds a contiguous range of layers, so the same code
runs the whole model or half of it (see
:mod:`gleipnir.training.gated_pipeline`).
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any

import torch
from torch import nn

from gleipnir.training.packing import _HEAD_ROWS, _HOST_CUTS, PackedSequenceLayout
from gleipnir.training.token_gate import (
    AttentionGate,
    BlockScorer,
    GatedLayout,
    KeepPolicy,
    cooling,
    gate_channels,
    reference_gated_attention,
    trajectory_span,
)

OPEN, CLOSE = "<agent_trajectory>\n", "</agent_trajectory>"
_ROUTED: ContextVar[bool] = ContextVar("gleipnir_token_gate_attention", default=False)


def prunable_span(tokenizer: Any, prompt: str, ids: Sequence[int]) -> tuple[int, int]:
    """The trajectory's token span in a rendered direct-decision prompt.

    ``tokenizer`` is Qwen's reference tokenizer. A prompt without the
    trajectory envelope raises: guessing would risk pruning the instruction.
    """
    from gleipnir.training.backends.qwen4_tokenizer import render_ids

    opening, closing = prompt.find(OPEN), prompt.rfind(CLOSE)
    if opening < 0 or closing < opening + len(OPEN):
        raise ValueError("the prompt has no agent_trajectory envelope")
    empty = render_ids(tokenizer, "")
    marked = render_ids(tokenizer, "x")
    wrap = next(
        i for i, (a, b) in enumerate(zip(empty, marked, strict=False)) if a != b
    )
    head = render_ids(tokenizer, prompt[: opening + len(OPEN)])
    tail = render_ids(tokenizer, prompt[closing:])
    return trajectory_span(ids, head[: len(head) - (len(empty) - wrap)], tail[wrap:])


def decoder(model: Any) -> Any:
    from transformers.models.qwen4_moe import modeling_qwen4_moe as module

    found = [m for m in model.modules() if isinstance(m, module.Qwen4MoeTextModel)]
    if len(found) != 1:
        raise ValueError(f"expected one Qwen 4 text decoder, found {len(found)}")
    return found[0]


def _causal_lm(model: Any) -> Any:
    from transformers.models.qwen4_moe import modeling_qwen4_moe as module

    found = [m for m in model.modules() if isinstance(m, module.Qwen4MoeForCausalLM)]
    if len(found) != 1:
        raise ValueError(f"expected one Qwen 4 causal LM, found {len(found)}")
    return found[0]


def _base_weight(linear: Any) -> torch.Tensor:
    return getattr(linear, "base_layer", linear).weight


class Qwen4TokenGate(nn.Module):
    """The block scorer and one :class:`AttentionGate` per attention layer
    above gate layer ``layer`` (zero-based). FP32; build it before splitting."""

    def __init__(self, model: Any, layer: int) -> None:
        super().__init__()
        text = decoder(model)
        layers, config = text.layers, text.config
        if not 0 <= layer < len(layers) - 1:
            raise ValueError("the gate needs a layer with others above it")
        if any(getattr(x, "ple", None) is not None for x in layers[layer + 1 :]):
            raise ValueError("the gate must not sit below an n-gram embedding layer")
        self.layer = layer
        shared = layers[layer].mlp.shared_expert
        self.scorer = BlockScorer.from_mlp(
            _base_weight(shared.gate_proj), _base_weight(shared.up_proj)
        )
        self.attention = nn.ModuleDict()
        for index in range(layer + 1, len(layers)):
            if layers[index].layer_type == "linear_attention":
                continue
            attention = layers[index].self_attn
            # The spread of q.k / sqrt(d) for unit-RMS q and k under the norms.
            gains = (1 + attention.q_norm.weight.float()) * (
                1 + attention.k_norm.weight.float()
            )
            self.attention[str(index)] = AttentionGate(
                config.num_attention_heads,
                float(gains.norm()) * attention.scaling,
            ).to(gains.device)
        if not self.attention:
            raise ValueError("no attention layer above the gate would train it")

    def keep_layers(self, layers: range) -> None:
        """Drop the parts that another stage owns."""
        if self.layer not in layers:
            self.scorer = None
        for name in list(self.attention):
            if int(name) not in layers:
                del self.attention[name]


def channel_attention(
    sparse: Callable[..., torch.Tensor],
) -> Callable[..., torch.Tensor]:
    """A gated kernel from an ungated one, ``sparse(query, key, value,
    indices, scale) -> [1, S, H, D]`` (see :func:`gate_channels`)."""

    def kernel(query, key, value, indices, scale, gain, scores, temperature):
        width = query.shape[-1]
        wide = gate_channels(query, key, value, scale, gain, scores, temperature)
        return sparse(*wide, indices, scale)[..., :width].contiguous()

    return kernel


@contextmanager
def gated_attention(
    kernel: Callable[..., torch.Tensor] = reference_gated_attention,
) -> Iterator[dict[str, int]]:
    """Send attention calls that carry a gate to ``kernel``; others keep the
    active interface. Must stay open through the backward (recompute).
    :func:`channel_attention` makes a kernel for long rows from a sparse one."""
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    original = ALL_ATTENTION_FUNCTIONS["sdpa"]
    stats = {"gated_calls": 0}

    def interface(attention, query, key, value, attention_mask, **kwargs):
        gate = kwargs.pop("token_gate", None)
        if gate is None:
            return original(attention, query, key, value, attention_mask, **kwargs)
        if kwargs.get("dropout", 0.0):
            raise ValueError("gated attention runs without dropout")
        stats["gated_calls"] += 1
        module, scores, cool = gate
        gain, temperature = module(cool)
        return (
            kernel(
                query,
                key,
                value,
                kwargs["indices"],
                kwargs["scaling"],
                gain,
                scores,
                temperature,
            ),
            None,
        )

    interface.__wrapped__ = original
    ALL_ATTENTION_FUNCTIONS.register("sdpa", interface)
    token = _ROUTED.set(True)
    try:
        yield stats
    finally:
        _ROUTED.reset(token)
        ALL_ATTENTION_FUNCTIONS.register("sdpa", original)


@dataclass
class Boundary:
    """The prefix's output for one pack: the tensors every branch reads.

    ``tensors`` keep the prefix graph; ``leaves`` are detached copies that
    collect the branches' gradients, so branches can run and free their
    activations one after the other. ``backward`` then runs the prefix once.
    """

    tensors: tuple[torch.Tensor, ...]
    leaves: tuple[torch.Tensor, ...]

    @classmethod
    def of(cls, *tensors: torch.Tensor) -> Boundary:
        grad = torch.is_grad_enabled()
        return cls(tensors, tuple(t.detach().requires_grad_(grad) for t in tensors))

    def backward(self) -> None:
        pairs = [
            (t, leaf.grad)
            for t, leaf in zip(self.tensors, self.leaves, strict=True)
            if t.requires_grad and leaf.grad is not None
        ]
        if pairs:
            torch.autograd.backward([t for t, _ in pairs], [g for _, g in pairs])
        self.tensors = self.leaves = ()


@dataclass
class Branch:
    """Where one pass's tokens come from: row lengths after pruning, and each
    token's position in the unpruned pack (``None`` when nothing is pruned)."""

    lengths: tuple[int, ...]
    kept: torch.Tensor | None = None


def full_branch(layout: GatedLayout) -> Branch:
    return Branch(layout.lengths)


def pruned_branch(
    layout: GatedLayout, scores: torch.Tensor, policies: Sequence[KeepPolicy]
) -> Branch:
    """Select blocks by score. Under keep rates the lengths come from the host."""
    keep = layout.select_blocks(scores, policies)
    if all(p.rate is not None for p in policies):
        lengths = layout.kept_lengths(policies)
        return Branch(lengths, layout.kept_tokens(keep, count=sum(lengths)))
    kept = layout.kept_tokens(keep)
    ends = torch.tensor(layout.lengths).cumsum(0)
    rows = torch.bucketize(kept.cpu(), ends, right=True)
    counts = torch.bincount(rows, minlength=len(layout.lengths))
    return Branch(tuple(counts.tolist()), kept)


class GatedStage:
    """Layers ``[start, stop)`` of a packed Qwen 4, with or without a gate.

    The first stage embeds the tokens and owns the gate layer; the last one
    reads the decision logits.
    """

    def __init__(
        self,
        model: Any,
        gate: Qwen4TokenGate | None = None,
        layers: range | None = None,
    ) -> None:
        self.model = model
        self.gate = gate
        self.text = decoder(model)
        self.lm = _causal_lm(model)
        total = len(self.text.layers)
        self.layers = range(total) if layers is None else layers
        if self.layers.step != 1 or not 0 <= self.layers.start < self.layers.stop:
            raise ValueError("a stage needs a contiguous, nonempty layer range")
        if self.layers.stop > total:
            raise ValueError("the stage ends past the model's last layer")
        self.first = self.layers.start == 0
        self.last = self.layers.stop == total
        if gate is not None and self.first and gate.layer not in self.layers:
            raise ValueError("the first stage must hold the gate layer")

    def parameters(self) -> list[tuple[str, nn.Parameter]]:
        """Named trainable parameters, the gate's prefixed ``token_gate.``."""
        named = [(n, p) for n, p in self.model.named_parameters() if p.requires_grad]
        if self.gate is not None:
            named += [
                (f"token_gate.{n}", p)
                for n, p in self.gate.named_parameters()
                if p.requires_grad
            ]
        return named

    def _pass_kwargs(
        self, hidden: torch.Tensor, branch: Branch, layout: GatedLayout
    ) -> dict[str, Any]:
        """Packing metadata of a branch, as the text model would build it."""
        from transformers.models.qwen4_moe import modeling_qwen4_moe as module

        from gleipnir.training.backends import qwen4

        if not qwen4.packing_active():
            raise ValueError("the gated forward requires the Qwen 4 packing runtime")
        packed = PackedSequenceLayout(branch.lengths)
        kwargs = packed.kernel_kwargs(hidden.device)
        ranks = kwargs.pop("position_ids")
        kwargs.pop("use_cache")
        positions = ranks
        if branch.kept is not None:
            original = PackedSequenceLayout(layout.lengths).kernel_kwargs(hidden.device)
            positions = original["position_ids"][:, branch.kept]
        mask = module.create_compression_mask(
            config=self.text.config,
            inputs_embeds=hidden,
            attention_mask=None,
            cache=None,
            **kwargs,
        )
        return {
            "layer": {
                "position_embeddings": self.text.rotary_emb(
                    hidden, positions[None].expand(3, -1, -1)
                ),
                "attention_mask": mask,
                "conv_mask": None,
                "cache": None,
                **kwargs,
            },
            "cooling": cooling(ranks[0], positions[0], self.text.config.indexer_budget),
            "cuts": (kwargs["cu_seq_lens_q"], packed.offsets),
        }

    def _checkpoint(self, layer: Any, function: Callable, *args: Any) -> Any:
        if layer.gradient_checkpointing and layer.training and torch.is_grad_enabled():
            return layer._gradient_checkpointing_func(function, *args)
        return function(*args)

    @staticmethod
    def _write(hyper, output, weights):
        return hyper + (output.unsqueeze(-2) * weights.unsqueeze(-1)).flatten(-2)

    def _run(
        self,
        hidden: torch.Tensor,
        layers: range,
        info: dict[str, Any],
        scores: torch.Tensor | None,
        input_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        for index in layers:
            kwargs = dict(info["layer"])
            if scores is not None and str(index) in self.gate.attention:
                kwargs["token_gate"] = (
                    self.gate.attention[str(index)],
                    scores,
                    info["cooling"],
                )
            hidden = self.text.layers[index](hidden, ple_input_ids=input_ids, **kwargs)
        return hidden

    def _embed(self, input_ids: torch.Tensor, layout: GatedLayout) -> torch.Tensor:
        if input_ids.shape != (1, layout.tokens):
            raise ValueError("packed input shape disagrees with the row lengths")
        embedded = self.text.embed_tokens(input_ids)
        return embedded.repeat(1, 1, self.text.config.hc_count)

    def prefix(self, input_ids: torch.Tensor, layout: GatedLayout) -> Boundary:
        """Embed and run up to the gate layer's MLP input; score the blocks.
        The leaves are ``(mlp input, streams, write weights, block scores)``."""
        if self.gate is None or not self.first:
            raise ValueError("only a gated first stage has a prefix")
        if not _ROUTED.get():
            raise ValueError("the gated forward requires gated_attention()")
        hidden = self._embed(input_ids, layout)
        info = self._pass_kwargs(hidden, full_branch(layout), layout)
        gate_layer = self.text.layers[self.gate.layer]
        layer_kwargs = info["layer"]

        def mixer(hidden):
            if gate_layer.ple is not None:
                hidden = hidden + gate_layer.ple(
                    hidden,
                    input_ids,
                    None,
                    **{
                        k: v
                        for k, v in layer_kwargs.items()
                        if k not in ("position_embeddings", "attention_mask", "cache")
                    },
                )
            mixed, hyper, weights = gate_layer.attn_hyper_connection(hidden)
            if gate_layer.layer_type == "linear_attention":
                extra = {
                    k: v
                    for k, v in layer_kwargs.items()
                    if k not in ("position_embeddings", "attention_mask", "conv_mask")
                }
                output = gate_layer.linear_attn(mixed, attention_mask=None, **extra)
            else:
                extra = {k: v for k, v in layer_kwargs.items() if k != "conv_mask"}
                output, _ = gate_layer.self_attn(mixed, **extra)
            hidden = self._write(hyper, output, weights)
            return gate_layer.mlp_hyper_connection(hidden)

        token = _HOST_CUTS.set(info["cuts"])
        try:
            hidden = self._run(hidden, range(self.gate.layer), info, None, input_ids)
            mixed, hyper, weights = self._checkpoint(gate_layer, mixer, hidden)
        finally:
            _HOST_CUTS.reset(token)
        scorer = self.gate.scorer
        # A frozen scorer must not train the layers below it either.
        trained = any(p.requires_grad for p in scorer.parameters())
        with torch.set_grad_enabled(torch.is_grad_enabled() and trained):
            scores = scorer(mixed[0], layout)
        return Boundary.of(mixed, hyper, weights, scores)

    def start(
        self,
        source: Boundary | torch.Tensor,
        layout: GatedLayout,
        branch: Branch,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Run a branch from the prefix (or, without a gate, from the token
        ids) to the stage's end: ``(hidden, token scores)``."""
        if self.gate is None:
            hidden, scores = self._embed(source, layout), None
            info = self._pass_kwargs(hidden, branch, layout)
            layers, ids = self.layers, source
        else:
            mixed, hyper, weights, scores = source.leaves
            scores = layout.token_scores(scores) * self.gate.scorer.strength
            if branch.kept is not None:
                mixed, hyper, weights = (
                    x.index_select(1, branch.kept) for x in (mixed, hyper, weights)
                )
                scores = scores.index_select(0, branch.kept)
            gate_layer = self.text.layers[self.gate.layer]

            def mlp(mixed, hyper, weights):
                return self._write(hyper, gate_layer.mlp(mixed), weights)

            hidden = self._checkpoint(gate_layer, mlp, mixed, hyper, weights)
            info = self._pass_kwargs(hidden, branch, layout)
            layers, ids = range(self.gate.layer + 1, self.layers.stop), None
        return self._cuts_run(hidden, layers, info, scores, ids), scores

    def resume(
        self,
        hidden: torch.Tensor,
        scores: torch.Tensor | None,
        layout: GatedLayout,
        branch: Branch,
    ) -> torch.Tensor:
        """Continue a branch that an earlier stage started."""
        if scores is not None and not _ROUTED.get():
            raise ValueError("the gated forward requires gated_attention()")
        info = self._pass_kwargs(hidden, branch, layout)
        return self._cuts_run(hidden, self.layers, info, scores, None)

    def _cuts_run(self, hidden, layers, info, scores, ids):
        token = _HOST_CUTS.set(info["cuts"])
        try:
            return self._run(hidden, layers, info, scores, ids)
        finally:
            _HOST_CUTS.reset(token)

    def readout(self, hidden: torch.Tensor, branch: Branch) -> torch.Tensor:
        """Every row's logits at its last token (always protected)."""
        return self.decide(hidden, branch)[0]

    def decide(
        self, hidden: torch.Tensor, branch: Branch
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Every row's logits at its last token, and the states ``[1, n, D]``
        they are read from (rows first, then padding)."""
        if not self.last:
            raise ValueError("only the last stage reads logits")
        ends = PackedSequenceLayout(branch.lengths).decision_positions(hidden.device)
        rows = len(ends)
        # Few-row LM-head GEMMs run far below peak; see packing._HEAD_ROWS.
        padded = torch.cat((ends, ends[-1:].expand(-rows % _HEAD_ROWS)))
        mixed = self.text.hyper_connection_mixer(hidden)
        states = mixed[:, padded]
        return self.lm.lm_head(states)[0, :rows], states


def gated_logits(
    stage: GatedStage,
    input_ids: torch.Tensor,
    layout: GatedLayout,
    policies: Sequence[Sequence[KeepPolicy] | None],
) -> list[torch.Tensor]:
    """Decision logits of an unsplit model, one tensor per entry of
    ``policies`` (``None`` keeps everything); the prefix runs once. Use it to
    score a sweep of keep settings. Forward only."""
    with torch.no_grad():
        boundary = stage.prefix(input_ids, layout)
        out = []
        for policy in policies:
            branch = (
                full_branch(layout)
                if policy is None
                else pruned_branch(layout, boundary.leaves[-1], policy)
            )
            hidden, _ = stage.start(boundary, layout, branch)
            out.append(stage.readout(hidden, branch))
        return out


def split_model(model: Any, layers: range) -> None:
    """Drop everything outside ``layers`` in place, keeping layer indices, so
    adapter names stay those of the whole model."""
    text, lm = decoder(model), _causal_lm(model)
    total = len(text.layers)
    for index in range(total):
        if index not in layers:
            text.layers[index] = nn.Identity()
    if layers.start != 0:
        text.embed_tokens = nn.Identity()
    if layers.stop != total:
        text.hyper_connection_mixer = nn.Identity()
        lm.lm_head = nn.Identity()
