# Copyright (c) 2026, Lu Lu

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from experiments.megamoe.tests.w8a8.run_flexbal_training import regression_routes  # noqa: E402


@pytest.mark.parametrize("mode", ["rank-balanced-random", "rank-balanced-empty", "rank-balanced-tails"])
def test_regression_routes_fit_receive_allocation_and_keep_input_bits(mode):
    args = SimpleNamespace(topk=2, expert_per_rank=8, seq=512, seed=77, routing_mode=mode, max_recv_tokens=1024)
    x = torch.arange(1024 * 32, dtype=torch.float32).reshape(1024, 32)
    p = torch.arange(2048, dtype=torch.float32).reshape(1024, 2)
    inputs = regression_routes(dict(x=x.clone(), p=p.clone()), args, 2)
    assert torch.equal(inputs["x"], x) and torch.equal(inputs["p"], p)
    owners = inputs["ids"].long().div(8, rounding_mode="floor").sort(1).values
    assert torch.equal(owners, torch.tensor([0, 1]).expand(1024, 2))
    counts = inputs["all_counts"].reshape(2, 8)
    assert counts.sum(1).tolist() == [1024, 1024]
    assert inputs["source_to_destination_rows"].tolist() == [[512, 512], [512, 512]]
    assert torch.equal(inputs["ids"], regression_routes({}, args, 2)["ids"])
    if mode == "rank-balanced-empty":
        assert counts[:, 7].tolist() == [0, 0]
    elif mode == "rank-balanced-tails":
        assert counts.tolist() == [[0, 1, 31, 32, 63, 64, 127, 706]] * 2
    else:
        assert bool((counts % 64 != 0).any())


def test_regression_rejects_an_insufficient_receive_allocation():
    args = SimpleNamespace(
        topk=2, expert_per_rank=8, seq=512, seed=77, routing_mode="rank-balanced-random", max_recv_tokens=1023
    )
    with pytest.raises(ValueError, match="receive allocation"):
        regression_routes({}, args, 2)
