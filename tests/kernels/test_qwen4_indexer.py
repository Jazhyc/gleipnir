import torch


def test_count_positions_equals_searchsorted():
    from gleipnir.kernels.qwen4_indexer import count_positions

    torch.manual_seed(0)
    for _ in range(5):
        steps = (torch.rand(2, 300) > 0.2).long()  # padding leaves repeats
        counts = steps.cumsum(-1)
        indices = torch.randint(-3, 320, (2, 50, 7))
        want = torch.searchsorted(
            counts, indices.flatten(1), right=True, out_int32=True
        ).reshape_as(indices)
        assert torch.equal(count_positions(counts, indices), want)
