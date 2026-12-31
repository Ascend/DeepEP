# Copyright (c) 2026, Lu Lu
"""BF16 forward-only shared operands through the public APIs, with a CPU native double."""

from contextlib import nullcontext
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
from ascend_deepep._store import StoreGroup  # noqa: E402
from deep_ep_experimental.megamoe import _balanced_autograd, _bf16, api, balancing  # noqa: E402


@pytest.fixture
def make_buffer(monkeypatch):
    calls = []

    class Plan:
        def __init__(self, address, capacity, rank, world, like, before, ranks_per_node):
            self.before = before

        def prepare(self, *args):
            self.mode = args[-2]

        def forward(
            self, y, x, ids, p, w1, w2, capacity, limit, mode, timer, save_x, descriptor=None, shared=(), **kwargs
        ):
            assert self.mode == mode == "none"
            calls.append((self.before, shared))
            y.copy_(x)
            if len(shared) == 5:
                shared[4].copy_(shared[0])
            return SimpleNamespace(
                counts=torch.ones(len(w1), dtype=torch.int32),
                saved_state=torch.empty(0),
                planner_min_status=0,
                planner_has_replicas=False,
            )

    def check(group, stage, error, signature=None):
        if error:
            raise ValueError(error)

    extension = SimpleNamespace(
        BF16Plan=Plan,
        bf16_enabled=True,
        bf16_buffer_size=lambda *args: 1 << 21,
        balance_protocol=4,
        bf16_balance_buffer_size=lambda *args: 0,
        rank_window_size=lambda *args: 0,
        BalancePlan=lambda *args: SimpleNamespace(
            aic_workers=2,
            enable_rank_planner=lambda: None,
            rank_outputs=lambda ids: (
                ids.clone(),
                torch.tensor([[0, 1, -1, -1], [2, 3, -1, -1]], dtype=torch.int32),
                torch.zeros(16, dtype=torch.int32),
            ),
            make_forward_descriptor=lambda *a, **kw: torch.zeros(10, dtype=torch.int64),
            close=lambda: None,
        ),
    )
    runtime = SimpleNamespace(
        rank=0,
        world_size=2,
        native=SimpleNamespace(capacity=1 << 21),
        _bf16_context=None,
        closed=True,
        ensure_alive=lambda: None,
        use_bf16_caller_stream=lambda: None,
        barrier=lambda: None,
        close=lambda: None,
    )
    native = SimpleNamespace(megamoe_workspace_address=lambda _: 4096)
    monkeypatch.setattr(api, "_extension", lambda: extension)
    monkeypatch.setattr(api, "_MegaRuntime", lambda *args, **kwargs: runtime)
    monkeypatch.setattr(api, "npu_api", lambda: SimpleNamespace(current_device=lambda: 0))
    monkeypatch.setattr(torch.Tensor, "record_stream", lambda *args: None)
    for module in (api, balancing, _balanced_autograd):
        monkeypatch.setattr(module, "collective_check", check)
    for module in (_bf16, balancing):
        monkeypatch.setattr(module, "require_native", lambda _: native)
    monkeypatch.setattr(balancing, "_gather", lambda group, value, stage: [value, value])

    def create(path, count):
        group = StoreGroup(None, 0, 2, prefix="test")
        params = dict(num_shared_experts=count, max_recv_tokens=8)
        cpu = torch.device("cpu")
        with monkeypatch.context() as patch:
            patch.setattr(torch, "device", lambda name: cpu)
            if path == "flex":
                buf = balancing.BalancedBF16Buffer(
                    group, 4, 2, 1, 256, 256, replica_slots=2, symmetric_weight_layers=0, **params
                )
            else:
                buf = api.SymmBuffer(
                    group, 4, 2, 1, 256, 256, mma_type="bf16xbf16", need_grad=path != "inference", **params
                )
        buf.x.fill_(3)
        buf.topk_idx.copy_(torch.tensor([[0], [2]], dtype=torch.int32))
        buf.topk_weights.fill_(0.5)
        return buf, calls

    return create


@pytest.mark.parametrize("path", ["inference", "native", "flex"])
@pytest.mark.parametrize(
    "count,f,legacy,separate_x,separate_y",
    [
        (1, 256, False, False, False),
        (1, 64, True, True, False),  # H_shared == 2F, infer orientation from both weights.
        (2, 96, False, True, False),
        (3, 64, False, True, True),
        (4, 96, False, False, True),
        (5, 64, True, False, False),
        (6, 96, True, True, False),
        (7, 64, True, True, True),
        (8, 96, True, False, True),
    ],
)
def test_shared_forward_operands(make_buffer, path, count, f, legacy, separate_x, separate_y):
    """Native inference stays postweighted, both training buffers retain preweighting under no_grad."""
    buf, calls = make_buffer(path, count)
    x = buf.x
    h = 128 if separate_x else x.shape[1]
    sx = x.new_full((2, h), 5) if separate_x else None
    sy = x.new_empty((2, h)) if separate_y else None
    gate = torch.arange(count, dtype=x.dtype)[:, None, None].expand(count, f, h)
    up = gate + 10
    down = (gate + 20).mT.contiguous()
    sw1, sw2 = torch.cat((gate, up), dim=1), down
    if legacy:
        sw1, sw2 = sw1.mT.contiguous(), sw2.mT.contiguous()
    w1, w2 = x.new_empty((2, 512, 256)), x.new_empty((2, 256, 256))
    if path != "inference":
        sw1.requires_grad_()
    options = dict(shared_l1_weights=sw1, shared_l2_weights=sw2, shared_x=sx, shared_out=sy)
    y = torch.empty_like(x)
    with torch.no_grad() if path != "inference" else nullcontext():
        if path == "flex":
            result = balancing.fast_bf16_mega_moe(x, buf.topk_idx, buf.topk_weights, w1, w2, buf, out=y, **options)
            if not (separate_x or separate_y):
                assert result is y
        elif path == "inference":
            result = api.mega_moe(x, buf.topk_idx, buf.topk_weights, w1, w2, buf, out=y, **options)
            if not (separate_x or separate_y):
                assert result[0] is y and result[1].shape == (2,)
        else:
            result = api.bf16_mega_moe(y, w1, w2, buf, **options)
            if not (separate_x or separate_y):
                assert result is None
    ((before, shared),) = calls
    assert before == (path != "inference")
    assert torch.equal(y, x) and not y.requires_grad
    assert len(shared) == (5 if separate_x or separate_y else 4)
    source, first, second, scratch = shared[:4]
    assert source.data_ptr() == (sx if separate_x else x).data_ptr()
    assert scratch.shape == (2, len(x), count * f)
    if count == 1 and (not legacy or path == "flex"):
        assert first is sw1 and second is sw2
        if legacy:
            first, second = first.mT, second.mT
    assert torch.equal(first[0], torch.cat([*gate, *up]))
    assert torch.equal(second[0], torch.cat(list(down), dim=1))
    if separate_x or separate_y:
        assert result[0] is y and result[1] is shared[4] and torch.equal(result[1], source)
        if separate_y:
            assert result[1] is sy
    buf.destroy()
