"""Prefill checkpoint metadata shared between recurrent layer groups.

With prefix caching, vLLM splits the GDN layers into groups that differ only in
their state slots. It shares one build between them, except when a prompt saves
a checkpoint: then every group rebuilds and re-uploads all of it (30 more
uploads and about 1.8 ms of idle GPU per prompt). Only the slots differ there
too, so this re-gathers the live slots and uploads the group's checkpoint slots.
"""

from __future__ import annotations

from dataclasses import replace

NULL_BLOCK_ID = 0  # vllm.v1.attention.backends.utils


def checkpoint_rows(checkpoints: dict, num_reqs: int) -> tuple[list[int], list[int]]:
    """Per request, the checkpoint's offset and state slot (0: none), as
    vLLM's ``MambaPrefillCheckpointBuilder`` lays them out."""
    offsets, slots = [0] * num_reqs, [NULL_BLOCK_ID] * num_reqs
    for row, (offset, slot) in checkpoints.items():
        offsets[row], slots[row] = offset, slot
    return offsets, slots


def key(group, builder) -> tuple:
    return ("gleipnir_checkpoint", group.kv_cache_spec, type(builder))


def reusable(metadata, offsets: list[int]) -> bool:
    """Whether ``metadata`` holds a plain FlashInfer prefill with the same
    checkpoint offsets. Anything else keeps vLLM's own build."""
    checkpoint = getattr(metadata, "checkpoint", None)
    return (
        checkpoint is not None
        and metadata.flashinfer_checkpoint_plan is not None
        and metadata.num_decodes == 0
        and metadata.num_spec_decodes == 0
        and metadata.spec_sequence_masks_cpu is None
        and checkpoint.offsets == offsets
    )


def share(cached: dict, group, builder, common, slot_mapping):
    """Another group's metadata with this group's slots, or None to build."""
    first = cached.get(key(group, builder))
    if first is None:
        return None
    offsets, slots = checkpoint_rows(common.mamba_prefill_checkpoints, common.num_reqs)
    if not reusable(first, offsets):
        return None
    import torch
    from vllm.utils.torch_utils import async_tensor_h2d

    checkpoint = first.checkpoint
    metadata = builder.update_block_table(
        replace(first, checkpoint=None), common.block_table_tensor, slot_mapping
    )
    return replace(
        metadata,
        checkpoint=replace(
            checkpoint,
            state_indices=async_tensor_h2d(
                slots, dtype=torch.int32, device=checkpoint.state_indices.device
            ),
        ),
    )
