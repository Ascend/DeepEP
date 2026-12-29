"""Check the EP partition and the chunked prefill schedule without an NPU."""

import pytest
import torch

from verify_prefill import BATCHES, E, K, chunks, routes


@pytest.mark.parametrize("world", (8, 32))
@pytest.mark.parametrize("batch", BATCHES)
def test_balanced_routes(world, batch):
    spans = chunks(batch, 8192)
    assert len(spans) == (batch + 8191) // 8192
    assert spans[0][0] == 0 and spans[-1][1] == batch
    assert all(a[1] == b[0] for a, b in zip(spans, spans[1:]))
    n, rem = divmod(world * batch * K, E)
    for rank in (0, world - 1):
        ids, prob, counts = routes(rank, world, batch)
        assert ids.shape == (batch, K)
        assert ids.min() >= 0 and ids.max() < E
        assert torch.all(ids.sort(1).values.diff(dim=1) > 0)
        torch.testing.assert_close(prob.sum(1), torch.ones(batch))
        local = E // world
        assert counts.tolist() == [n + int(i < rem) for i in range(rank * local, (rank + 1) * local)]


def test_prefill_defaults():
    assert BATCHES == (160, 400, 560, 8192, 16384, 32768)
    assert [len(chunks(bs, 8192)) for bs in BATCHES] == [1, 1, 1, 1, 2, 4]


def test_prefill_tail():
    assert chunks(8193, 8192) == [(0, 8192), (8192, 8193)]
    with pytest.raises(ValueError):
        chunks(16384, 16384)
