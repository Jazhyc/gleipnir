"""Keep the activations of as many Qwen 4 layers as memory allows.

Every decoder layer is checkpointed by default, so each pack runs its forward
twice. ``training.stored_layers`` plans, before each pack's forward, which
layers keep their activations instead: it predicts the pack's peak as

    allocated at forward start + tokens * (base + Σ stored layer cost)

and stores layers in priority order (the layer holding the per-layer n-gram
embedding, whose recompute repeats the table lookup; then the sparse-attention
layers; then the Gated DeltaNet layers) while the prediction stays below the
device's memory minus ``reserve_gib``. ``base`` is the measured per-token
growth of a fully checkpointed pack (the first pack runs fully checkpointed)
and never falls below ``base_bytes_per_token``. A pack whose peak exceeds its
prediction raises the per-layer costs by the excess for every later pack. A
pack's peak is read when its backward reaches the first decoder layer (an
identity on that layer's output marks the point; the peak of a backward comes
at its start, when every kept activation is still alive), so resets of the
peak counter between packs do not hide it. A forward without that backward
teaches nothing, and neither does one shorter than ``learn_min_tokens``.

``lean_experts`` (needs ``expert_lora_application: fused_concat``) makes the
routed experts of stored layers save a quarter of their activations and rebuild
the rest in backward (:class:`gleipnir.kernels.qwen4_experts.ExpertsLoRACat`).

Which layers are stored changes no result: a stored layer's backward sees the
same tensors its recompute would have produced.

``ngram_table: host`` keeps the per-layer n-gram embedding table (38 GiB in
Qwen4-35B-A3B, frozen) in pinned host memory, and a GPU kernel gathers the
rows each pack needs over the host link (about 2 ms for a 16K pack), with no
synchronizing lookup on the host.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch

from gleipnir.kernels import host_gather

# Bytes per token, measured on one B200 with the round-3 options (BF16
# stream, fused dense LoRA, compiled hyper-connections, FA4 QSA, cuDNN GDN,
# concatenated experts); see experiments/systems/qwen4_training_profile.
DEFAULTS: dict[str, Any] = {
    "reserve_gib": 10.0,
    "base_bytes_per_token": 1.05e6,
    "layer_bytes_per_token": {
        "linear_attention": 2.4e5,
        "indexed_attention": 2.0e5,
    },
    "lean_layer_bytes_per_token": {
        "linear_attention": 1.75e5,
        "indexed_attention": 1.4e5,
    },
    "lean_experts": True,
    "learn_min_tokens": 2048,
}
KEYS = frozenset(DEFAULTS)


def stored_layers(training: Mapping[str, Any]) -> dict[str, Any] | None:
    """The resolved ``stored_layers`` options, or None when every layer is
    checkpointed."""
    value = training.get("stored_layers")
    if value is None or value is False:
        return None
    if value is True:
        value = {}
    if not isinstance(value, Mapping):
        raise ValueError("training.stored_layers must be a mapping or true")
    unknown = set(value) - KEYS
    if unknown:
        raise ValueError(f"unknown training.stored_layers keys: {sorted(unknown)}")
    options = {**DEFAULTS, **value}
    for key in ("layer_bytes_per_token", "lean_layer_bytes_per_token"):
        options[key] = {**DEFAULTS[key], **dict(options[key])}
    return options


NGRAM_TABLES = frozenset({"gpu", "host"})


def ngram_table(training: Mapping[str, Any]) -> str:
    return str(training.get("ngram_table", "gpu"))


def failures(training: Mapping[str, Any]) -> list[str]:
    if ngram_table(training) not in NGRAM_TABLES:
        return [f"training.ngram_table={ngram_table(training)!r}"]
    try:
        options = stored_layers(training)
    except ValueError as error:
        return [str(error)]
    if options is None:
        return []
    found = []
    if training.get("gradient_checkpointing") is not True:
        found.append("training.stored_layers needs gradient_checkpointing")
    application = training.get("expert_lora_application")
    if options["lean_experts"] and application != "fused_concat":
        found.append(
            "training.stored_layers.lean_experts needs "
            "expert_lora_application='fused_concat'"
        )
    return found


class StoredLayerPlanner:
    """Sets each decoder layer's ``gradient_checkpointing`` before a pack."""

    def __init__(
        self,
        layers: list[Any],
        options: Mapping[str, Any],
        capacity_bytes: int,
        memory: Any,
    ) -> None:
        self.layers = layers
        self.options = options
        self.cap = capacity_bytes - options["reserve_gib"] * 2**30
        self.memory = memory  # allocated(), peak(), reset_peak()
        lean = options["lean_experts"]
        costs = options[
            "lean_layer_bytes_per_token" if lean else "layer_bytes_per_token"
        ]
        self.cost = [float(costs[_kind(layer)]) for layer in layers]
        rank = {"ple": 0, "indexed_attention": 1, "linear_attention": 2}
        self.order = sorted(
            range(len(layers)),
            key=lambda i: (
                rank[
                    "ple"
                    if getattr(layers[i], "ple", None) is not None
                    else _kind(layers[i])
                ],
                i,
            ),
        )
        self.base = float(options["base_bytes_per_token"])
        self.measured_base = False
        self.scale = 1.0
        self.pending: dict[str, Any] | None = None
        self.stats: dict[str, Any] = {
            "packs": 0,
            "stored_layers": [],
            # Per planned forward: tokens, GiB at start, stored layers,
            # predicted and actual peak GiB.
            "records": [],
            "max_peak_bytes": 0,
            "max_predicted_bytes": 0,
            "cap_bytes": int(self.cap),
            "scale": 1.0,
        }

    def _settle(self) -> None:
        pending, self.pending = self.pending, None
        if pending is None:
            return
        peak = self.memory.peak()
        tokens = pending["tokens"]
        growth = peak - pending["start"]
        if tokens < self.options["learn_min_tokens"]:
            pass
        elif not pending["stored"]:
            if not self.measured_base or growth / tokens > self.base:
                self.base = max(self.base, growth / tokens)
            self.measured_base = True
        elif peak > pending["predicted"] and pending["stored_bytes"] > 0:
            excess = peak - pending["predicted"]
            self.scale *= 1.0 + excess / pending["stored_bytes"]
        self.stats["max_peak_bytes"] = max(self.stats["max_peak_bytes"], int(peak))
        self.stats["scale"] = self.scale
        self.stats["records"].append(
            [
                tokens,
                round(pending["start"] / 2**30, 2),
                pending["stored"],
                round(pending["predicted"] / 2**30, 2),
                round(peak / 2**30, 2),
            ]
        )

    def backward_done(self) -> None:
        """The pack's backward has passed the whole decoder: read its peak."""
        self._settle()

    def plan(self, tokens: int) -> list[int]:
        """Choose and apply the stored layers for a pack of ``tokens``."""
        self.pending = None  # a forward whose backward never came
        start = self.memory.allocated()
        stored: list[int] = []
        used = 0.0
        if self.measured_base:
            budget = self.cap - start - self.base * tokens
            for i in self.order:
                cost = self.scale * self.cost[i] * tokens
                if used + cost <= budget:
                    stored.append(i)
                    used += cost
        chosen = set(stored)
        for i, layer in enumerate(self.layers):
            layer.gradient_checkpointing = i not in chosen
            experts = _experts(layer)
            if experts is not None:
                experts._gleipnir_lean = self.options["lean_experts"] and i in chosen
        predicted = start + self.base * tokens + used
        self.pending = {
            "tokens": tokens,
            "start": start,
            "stored": len(stored),
            "stored_bytes": used,
            "predicted": predicted,
        }
        self.memory.reset_peak()
        self.stats["packs"] += 1
        self.stats["stored_layers"].append(len(stored))
        self.stats["max_predicted_bytes"] = max(
            self.stats["max_predicted_bytes"], int(predicted)
        )
        return stored


def _kind(layer: Any) -> str:
    return (
        "linear_attention"
        if layer.layer_type == "linear_attention"
        else "indexed_attention"
    )


def _experts(layer: Any) -> Any:
    mlp = getattr(layer, "mlp", None)
    experts = getattr(mlp, "experts", None)
    while experts is not None and hasattr(experts, "base_layer"):
        experts = experts.base_layer
    return experts


class _CudaMemory:
    def __init__(self, device: Any) -> None:
        self.device = device

    def allocated(self) -> int:
        import torch

        return torch.cuda.memory_allocated(self.device)

    def peak(self) -> int:
        import torch

        return torch.cuda.max_memory_allocated(self.device)

    def reset_peak(self) -> None:
        import torch

        torch.cuda.reset_peak_memory_stats(self.device)


def install_stored_layer_planner(
    model: Any, options: Mapping[str, Any], *, memory: Any = None, capacity: int = 0
) -> dict[str, Any]:
    """Plan stored layers before every training forward of ``model``'s decoder;
    returns the planner's live statistics."""
    import torch
    from transformers.models.qwen4_moe import modeling_qwen4_moe as module

    decoders = [
        m
        for m in model.modules()
        if isinstance(getattr(m, "layers", None), torch.nn.ModuleList)
        and any(isinstance(x, module.Qwen4MoeTextDecoderLayer) for x in m.layers)
    ]
    if len(decoders) != 1:
        raise ValueError(f"expected one Qwen 4 decoder, found {len(decoders)}")
    (decoder,) = decoders
    layers = [
        x for x in decoder.layers if isinstance(x, module.Qwen4MoeTextDecoderLayer)
    ]
    if memory is None:
        # The model may still be on the host here; training runs on this device.
        device = torch.device("cuda", torch.cuda.current_device())
        memory = _CudaMemory(device)
        capacity = torch.cuda.get_device_properties(device).total_memory
    planner = StoredLayerPlanner(layers, options, capacity, memory)

    class BackwardEnd(torch.autograd.Function):
        """Identity whose backward tells the planner the pack's backward is done."""

        @staticmethod
        def forward(ctx, x):
            return x.view_as(x)

        @staticmethod
        def backward(ctx, grad):
            planner.backward_done()
            return grad

    marker: dict[str, Any] = {}

    def before(module_, args, kwargs):
        if not (module_.training and torch.is_grad_enabled()):
            return None
        ids = kwargs.get("input_ids", args[0] if args else None)
        if ids is None:
            ids = kwargs["inputs_embeds"]
        planner.plan(int(ids.shape[0] * ids.shape[1]))
        marker["armed"] = True
        return None

    def after_first_layer(module_, args, output):
        if not marker.pop("armed", False):
            return None
        hidden = output[0] if isinstance(output, tuple) else output
        if not hidden.requires_grad:
            return None
        marked = BackwardEnd.apply(hidden)
        return (marked, *output[1:]) if isinstance(output, tuple) else marked

    decoder.register_forward_pre_hook(before, with_kwargs=True)
    layers[0].register_forward_hook(after_first_layer)
    decoder._gleipnir_stored_layer_planner = planner
    return planner.stats


def install_host_ngram_table(model: Any) -> int:
    """Replace each n-gram table with :class:`HostTableEmbedding`; returns the
    number of tables."""
    from transformers.models.qwen4_moe import modeling_qwen4_moe as module

    tables = [
        m for m in model.modules() if isinstance(m, module.Qwen4MoeTextNGramEmbedding)
    ]
    for table in tables:
        if not isinstance(table.ngram_embedding, HostTableEmbedding):
            table.ngram_embedding = HostTableEmbedding(table.ngram_embedding)
    return len(tables)


class HostTableEmbedding(torch.nn.Module):
    """A frozen embedding whose table lives in pinned host memory.

    ``weight`` is an empty placeholder that follows the module's device, so
    Transformers' n-gram module keeps the ids on the GPU, and a device move by
    the trainer leaves the table where it is. Lookups gather rows from host
    memory in a GPU kernel (:mod:`gleipnir.kernels.host_gather`).
    """

    def __init__(self, embedding: torch.nn.Embedding) -> None:
        super().__init__()
        table = embedding.weight.detach()
        device = table.device
        table = table.to("cpu")
        if torch.cuda.is_available():
            table = table.pin_memory()
        self.table = table  # neither a parameter nor a buffer: never moved
        self.embedding_dim = table.shape[1]
        self.weight = torch.nn.Parameter(
            torch.empty(0, table.shape[1], dtype=table.dtype, device=device),
            requires_grad=False,
        )

    def forward(self, index: torch.Tensor) -> torch.Tensor:
        return host_gather.gather_rows(self.table, index)
