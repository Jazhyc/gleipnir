import torch

from gleipnir.kernels import qsa_qblock as QB


def _indices(length, selected, seed=0):
    torch.manual_seed(seed)
    idx = torch.randint(-2, length + 3, (1, length, selected), dtype=torch.int32)
    idx[0, 5, 3] = idx[0, 5, 1]  # a repeated key selects it once
    return idx


def _membership(idx, length):
    want = torch.zeros(1, idx.shape[1], length + 1, dtype=torch.bool)
    clean = torch.where((idx < 0) | (idx >= length), length, idx).long()
    want.scatter_(-1, clean, True)
    return want[..., :length]


def test_query_blocks_hold_each_querys_selection_exactly():
    idx = _indices(70, 9)
    blocks = QB.build_blocks(idx, 70, queries=16)
    rec = torch.zeros(1, 80, 70, dtype=torch.bool)
    for b in range(blocks["counts"].shape[1]):
        keys = blocks["keys"][0, b, : int(blocks["counts"][0, b])]
        assert torch.all(keys[1:] > keys[:-1])  # ascending, distinct
        masks = blocks["masks"][0, b, : int(blocks["counts"][0, b])]
        for key, mask in zip(keys.tolist(), masks.tolist(), strict=True):
            for q in range(16):
                if mask >> q & 1:
                    rec[0, b * 16 + q, key] = True
    assert torch.equal(rec[:, :70], _membership(idx, 70))
    assert not rec[:, 70:].any()
    assert blocks["keys"].shape[-1] % QB.KEY_TILE == 0


def test_key_blocks_hold_each_querys_selection_exactly():
    idx = _indices(300, 12, seed=1)
    for size in (64, 128):
        blocks = QB.build_key_blocks(idx, 300, size)
        rec = torch.zeros(1, 300, 300, dtype=torch.bool)
        for kb in range(blocks["counts"].shape[1]):
            n = int(blocks["counts"][0, kb])
            queries = blocks["queries"][0, kb, :n]
            assert torch.all(queries[1:] > queries[:-1])
            for j, query in enumerate(queries.tolist()):
                for w in range(size // 64):
                    word = int(blocks["masks"][0, kb, j, w])
                    for bit in range(64):
                        if (word >> bit) & 1:
                            rec[0, query, kb * size + 64 * w + bit] = True
        assert torch.equal(rec, _membership(idx, 300))


def test_reference_attends_only_to_selected_keys():
    torch.manual_seed(0)
    q = torch.randn(1, 6, 4, 8)
    k = torch.randn(1, 6, 2, 8)
    v = torch.randn(1, 6, 2, 8)
    idx = torch.tensor(
        [[[0, -1], [1, 0], [2, 2], [0, 3], [4, 9], [5, 1]]], dtype=torch.int32
    )
    out = QB.reference(q, k, v, idx, 0.5)
    # Query 0 sees key 0 only: its output is that key's value for every head.
    torch.testing.assert_close(out[0, 0], v[0, 0].repeat_interleave(2, dim=0))
    # Changing an unselected key leaves query 2 (which selects key 2 only) alone.
    k2 = k.clone()
    k2[0, 5] += 10
    torch.testing.assert_close(QB.reference(q, k2, v, idx, 0.5)[0, 2], out[0, 2])


def test_qblock_qsa_falls_back_to_the_reference_off_cuda():
    torch.manual_seed(0)
    q = torch.randn(1, 20, 16, 16, requires_grad=True)
    k = torch.randn(1, 20, 2, 16, requires_grad=True)
    v = torch.randn(1, 20, 2, 16, requires_grad=True)
    idx = _indices(20, 5)
    out = QB.qblock_qsa(q, k, v, idx, 0.25)
    torch.testing.assert_close(out, QB.reference(q, k, v, idx, 0.25))
    out.sum().backward()
    assert all(t.grad is not None and torch.isfinite(t.grad).all() for t in (q, k, v))
