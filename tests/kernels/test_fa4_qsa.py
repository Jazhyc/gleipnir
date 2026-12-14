"""CPU checks of the FA4 QSA selection tables (the kernel itself needs SM90+)."""

import pytest
import torch

from gleipnir.kernels import fa4_qsa


def _bits(words: torch.Tensor) -> torch.Tensor:
    unsigned = words.long() & 0xFFFFFFFF
    return ((unsigned.unsqueeze(-1) >> torch.arange(32)) & 1).flatten(-2).bool()


@pytest.mark.parametrize(
    ("queries", "keys", "topk"), [(300, 300, 37), (257, 390, 200), (128, 128, 128)]
)
def test_packed_table_holds_the_selected_set(queries, keys, topk):
    torch.manual_seed(0)
    # Negative, out-of-range and repeated positions are all present.
    indices = torch.randint(-5, keys + 5, (2, queries, topk))
    expected = torch.zeros(2, queries, keys, dtype=torch.bool)
    for b in range(2):
        for q in range(queries):
            row = indices[b, q]
            expected[b, q, row[(row >= 0) & (row < keys)]] = True

    words = fa4_qsa.packed_table(indices, keys)
    bits = _bits(words)

    assert words.dtype == torch.int32
    assert words.shape[-1] % 4 == 0  # whole 128-key tiles
    assert torch.equal(bits[..., :keys], expected)
    assert not bits[..., keys:].any()
    assert torch.equal(fa4_qsa.membership_table(indices, keys).bool(), expected)


@pytest.mark.parametrize("block_keys", [128, 256])
def test_packed_block_kinds_match_the_byte_table(block_keys):
    torch.manual_seed(1)
    keys = 390
    indices = torch.randint(0, keys, (1, 300, 150))
    indices[0, :128] = torch.arange(keys)[:150]  # one block row fully selected
    words = fa4_qsa.packed_table(indices, keys)
    membership = fa4_qsa.membership_table(indices, keys)

    assert torch.equal(
        fa4_qsa.packed_block_kinds(words, block_keys),
        fa4_qsa.block_kinds(membership, block_keys),
    )


def test_block_kinds_mark_full_partial_and_absent_tiles():
    keys = torch.arange(256).expand(1, 128, 256).clone()
    keys[:, :, 128:] = 0  # the second key tile selected by no query
    keys[0, 5, :128] = 0  # one query drops part of the first tile
    kinds = fa4_qsa.packed_block_kinds(fa4_qsa.packed_table(keys, 256), 128)
    assert kinds.tolist() == [[[1, 0]]]
    every = fa4_qsa.packed_table(torch.arange(256).expand(1, 128, 256), 256)
    assert fa4_qsa.packed_block_kinds(every, 128).tolist() == [[[2, 2]]]


def test_compact_blocks_lists_columns_in_order():
    kinds = torch.tensor([[[2, 0, 1, 1], [0, 0, 0, 2]]], dtype=torch.int32)
    pc, pi, fc, fi = fa4_qsa.compact_blocks(kinds)
    assert pc.tolist() == [[[2, 0]]]
    assert pi[0, 0, 0, :2].tolist() == [2, 3]
    assert fc.tolist() == [[[1, 1]]]
    assert fi[0, 0, 0, :1].tolist() == [0]
    assert fi[0, 0, 1, :1].tolist() == [3]


def test_packed_blocks_must_be_whole_words_of_tiles():
    words = fa4_qsa.packed_table(torch.zeros(1, 4, 1, dtype=torch.long), 128)
    with pytest.raises(ValueError):
        fa4_qsa.packed_block_kinds(words, 80)
