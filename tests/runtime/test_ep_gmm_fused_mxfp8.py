"""CPU checks of the MXFP8 Python API and collective route validation."""

from datetime import timedelta
import json
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

torch = pytest.importorskip("torch")
LOCAL = [1, 1, 0, 1]
TOPOLOGY = dict(ep_size=2, expert_num=4)


def _source_api(monkeypatch):
    # Leave installed wheel imports and other packages' version lookups untouched.
    name = "experiments.ep_gmm_fused.python.deep_ep_experimental.ep_gmm_fused"
    monkeypatch.setitem(sys.modules, name + "._version", SimpleNamespace(__version__="0.0.0"))
    from experiments.ep_gmm_fused.python.deep_ep_experimental import ep_gmm_fused
    from experiments.ep_gmm_fused.python.deep_ep_experimental.ep_gmm_fused import ops

    config = SimpleNamespace(world_size=2, members=(0, 1), device="cpu")
    monkeypatch.setattr(ops, "get_udma_config", lambda: config)
    return ep_gmm_fused


@pytest.fixture
def api(monkeypatch):
    return _source_api(monkeypatch)


def _route_worker(rank, store):
    dist = torch.distributed
    dist.init_process_group("gloo", init_method=store, rank=rank, world_size=2, timeout=timedelta(seconds=30))
    try:
        with pytest.MonkeyPatch.context() as patch:
            api = _source_api(patch)
            # Both sources send to rank zero, rank one still participates.
            send = torch.tensor([1 + rank, 2 - rank, 0, 0])
            recv = [0] * 4 if rank else [1, 2, 2, 1]

            def check(local=send, received=recv, m=3, r=sum(recv), experts=4):
                api.validate_mxfp8_routes(
                    local, received, group=dist.group.WORLD, expert_num=experts, output_rows=m, received_rows=r
                )

            check()
            # Each bad input is local to one rank. All peers must reject it.
            with pytest.raises(ValueError, match="invalid MXFP8"):
                check(r=0 if rank else 5)
            with pytest.raises(ValueError, match="invalid MXFP8"):
                check(m=2 if rank else 3)
            with pytest.raises(ValueError, match="invalid MXFP8"):
                check(local=[-1, 4, 0, 0] if rank else send)
            with pytest.raises(ValueError, match="invalid MXFP8"):
                check(local=send[:2] if rank else send)
            for invalid in (send.to_sparse(), send.to("meta")):
                with pytest.raises(ValueError, match="invalid MXFP8"):
                    check(local=invalid if rank else send)
            with pytest.raises(ValueError, match="invalid MXFP8"):
                # Each rank's tables are locally valid, but their sizes differ.
                if rank:
                    check(local=[1, 2, 0, 0, 0, 0], received=[0] * 6, experts=6)
                else:
                    check()
            with pytest.raises(ValueError, match="equal on all ranks"):
                check(local=[1, 1, 0, 0] if rank else send, m=2 if rank else 3)
            with pytest.raises(ValueError, match="disagree across ranks"):
                check(received=recv if rank else [1, 2, 1, 2])
            check()
    finally:
        dist.destroy_process_group()


def test_collective_route_validation(run_gloo_pair):
    run_gloo_pair(_route_worker)


def test_mxfp8_accuracy_plan(tmp_path):
    from experiments.ep_gmm_fused.tests.framework.cases import load_cases
    from experiments.ep_gmm_fused.tests.reference.golden import route_matrix
    from experiments.ep_gmm_fused.tests.run import main

    args = ["--suite", "mxfp8", "--output", str(tmp_path), "--run-id", "mx", "--dry-run"]
    assert main(["accuracy", *args]) == 0
    cases = load_cases(tmp_path / "mx" / "cases.json")
    plan = json.loads((tmp_path / "mx" / "plan.json").read_text())
    assert len(cases) == 8 and all(case.ep_size == 4 for case in cases)
    for case in cases:
        if case.m == 131072:
            assert len({tuple(row) for row in route_matrix(case)}) == case.ep_size
    assert [item["case_id"] for item in plan["selections"]] == [case.case_id for case in cases]
    assert all("--golden-backend" not in cmd for cmd in plan["commands"])
    assert {(case.operator, case.k, case.n) for case in cases if case.m == 131072} == {
        ("mxfp8_alltoallv_gmm", 3584, 3072),
        ("mxfp8_alltoallv_gmm", 3584, 6144),
        ("mxfp8_gmm_alltoallv", 3072, 3584),
        ("mxfp8_gmm_alltoallv", 6144, 3584),
    }
    for mode in ("bench", "profile"):
        with pytest.raises(SystemExit) as error:
            main([mode, *args])
        assert error.value.code == 2


def test_mxfp8_boundary_detects_stale_rows():
    from experiments.ep_gmm_fused.tests.framework.cases import generate
    from experiments.ep_gmm_fused.tests.framework.mxfp8 import _boundary

    case = generate("mxfp8")[0]
    expert = torch.full((case.ep_size * case.m,), case.local_experts - 1)
    x, sx, w, _, _, reference, _ = _boundary(case, slice(0, case.local_experts), expert)
    assert not torch.equal(w[0], w[1])
    # Reusing stage zero after wraparound used to pass all three comparisons.
    for data in (x, sx, reference):
        assert (data[2560:2689] != data[:129]).any(dim=1).all()


def _inputs(m=3, k=256, n=512):
    def quantized(*prefix):
        raw = torch.randint(256, (*prefix, k), dtype=torch.uint8)
        scale = torch.randint(256, (*prefix, k // 64, 2), dtype=torch.uint8)
        return raw.view(torch.float8_e4m3fn), scale

    return *quantized(m), *quantized(2, n)


def _check_payload(packed, data, scale):
    k = data.shape[-1]
    assert packed.shape == (*data.shape[:-1], k + 256)
    assert packed.dtype == torch.uint8 and packed.is_contiguous()
    assert torch.equal(packed[..., :k], data.view(torch.uint8))
    assert torch.equal(packed[..., k : k + k // 32], scale.flatten(-2))
    assert not packed[..., k + k // 32 :].count_nonzero()


@pytest.mark.parametrize("k", [256, 3584, 8192])
@pytest.mark.parametrize("indices,counts", [([], [0, 0, 0, 0]), ([2], [0, 1, 0, 0]), ([0, 2, 1, 0], [1, 1, 2, 0])])
def test_dispatch_preserves_bytes_and_separate_storage(api, monkeypatch, k, indices, counts):
    x, scale, weight, weight_scale = _inputs(k=k)
    # Include signed zero, NaNs and extreme E8M0 encodings. No arithmetic is
    # permitted on the exported bytes, including for single-row allocations.
    x.view(torch.uint8)[:, :256] = torch.arange(256, dtype=torch.uint8)
    scale[:, 0] = torch.tensor([0, 255], dtype=torch.uint8)
    output = torch.empty((len(indices), weight.shape[1]), dtype=torch.bfloat16)
    exports = []

    def dispatch(packed_x, packed_weight, local, received, ep_size, expert_num, received_rows):
        _check_payload(packed_x, x, scale)
        _check_payload(packed_weight, weight, weight_scale)
        assert local.tolist() == LOCAL and received.tolist() == counts
        assert (ep_size, expert_num, received_rows) == (2, 4, len(indices))
        exports.append(packed_x[indices])
        return output, exports[0]

    monkeypatch.setattr(torch.ops.deep_ep_ep_gmm_fused, "mxfp8_alltoallv_gmm", dispatch, raising=False)
    y, rows, scales = api.mxfp8_alltoallv_gmm(x, scale, weight, weight_scale, LOCAL, torch.tensor(counts), **TOPOLOGY)
    assert y is output
    assert rows.dtype == torch.float8_e4m3fn and scales.dtype == torch.uint8
    assert rows.is_contiguous() and scales.is_contiguous()
    assert rows.shape == (len(indices), k) and scales.shape == (len(indices), k // 64, 2)
    exports[0].zero_()
    assert torch.equal(rows.view(torch.uint8), x.view(torch.uint8)[indices])
    assert torch.equal(scales, scale[indices])
    if indices:
        assert rows.untyped_storage().data_ptr() != scales.untyped_storage().data_ptr()


@pytest.mark.parametrize("counts", [[0, 0, 0, 0], [1, 1, 2, 0]])
@pytest.mark.parametrize("explicit", [False, True])
def test_combine_keeps_original_tables_and_participates_when_empty(api, monkeypatch, counts, explicit):
    inputs = _inputs(m=sum(counts))
    combine = Mock(return_value=torch.empty((3, 512), dtype=torch.bfloat16))
    monkeypatch.setattr(torch.ops.deep_ep_ep_gmm_fused, "mxfp8_gmm_alltoallv", combine, raising=False)
    native_cat = torch.cat

    def cat_nonempty(tensors, **kwargs):
        assert all(t.numel() for t in tensors)
        return native_cat(tensors, **kwargs)

    monkeypatch.setattr(torch, "cat", cat_nonempty)
    output = api.mxfp8_gmm_alltoallv(
        *inputs, torch.tensor(LOCAL), counts, **TOPOLOGY, output_rows=3 if explicit else None
    )
    assert output is combine.return_value
    combine.assert_called_once()
    packed_x, packed_weight, local, received, ep_size, expert_num, output_rows = combine.call_args.args
    _check_payload(packed_x, *inputs[:2])
    _check_payload(packed_weight, *inputs[2:])
    assert local.tolist() == LOCAL and received.tolist() == counts
    assert (ep_size, expert_num, output_rows) == (2, 4, 3)


def test_known_sizes_need_no_route_readback(api, monkeypatch):
    # Meta tensors would fail if the facade called item() on the device routes.
    x, xs, w, ws = [t.to("meta") for t in _inputs()]
    counts = torch.empty((2, 2), dtype=torch.int64, device="meta")
    ns = torch.ops.deep_ep_ep_gmm_fused
    y = torch.empty((4, 512), dtype=torch.bfloat16, device="meta")
    packed = torch.empty((4, 512), dtype=torch.uint8, device="meta")
    dispatch = Mock(return_value=(y, packed))
    combine = Mock(return_value=y.new_empty((3, 512)))
    monkeypatch.setattr(ns, "mxfp8_alltoallv_gmm", dispatch, raising=False)
    monkeypatch.setattr(ns, "mxfp8_gmm_alltoallv", combine, raising=False)
    monkeypatch.setattr(torch.distributed, "all_gather", Mock(side_effect=AssertionError("unexpected route check")))
    out, data, scale = api.mxfp8_alltoallv_gmm(x, xs, w, ws, counts, counts, **TOPOLOGY, received_rows=4)
    assert out is y and data.shape == (4, 256) and scale.shape == (4, 4, 2)
    result = api.mxfp8_gmm_alltoallv(data, scale, w, ws, counts, counts, **TOPOLOGY, output_rows=3)
    assert result.shape == (3, 512)
    for op, rows in ((dispatch, 4), (combine, 3)):
        assert op.call_args.args[2].shape == op.call_args.args[3].shape == (4,)
        assert op.call_args.args[-1] == rows


@pytest.mark.parametrize(
    "index,change,error,match",
    [
        (0, lambda t: t.view(torch.uint8), TypeError, "x must be float8"),
        (1, lambda t: t.to(torch.int32), TypeError, "x_scale must be uint8"),
        (2, lambda t: t.bfloat16(), TypeError, "weight must be float8"),
        (3, lambda t: t.float(), TypeError, "weight_scale must be uint8"),
        (0, lambda t: t[0], ValueError, "x must have shape"),
        (1, lambda t: t.flatten(-2), ValueError, "x_scale must match"),
        (2, lambda t: t.transpose(-1, -2), ValueError, "weight must have shape"),
        (2, lambda t: t[:1], ValueError, "weight must have shape"),
        (3, lambda t: t[:, :, :1], ValueError, "weight_scale must match"),
        (3, lambda t: t.to("meta"), ValueError, "same device"),
        (1, lambda t: t.mT.contiguous().mT, ValueError, "contiguous"),
    ],
)
def test_reject_bad_operands(api, index, change, error, match):
    inputs = list(_inputs())
    inputs[index] = change(inputs[index])
    for op in (api.mxfp8_alltoallv_gmm, api.mxfp8_gmm_alltoallv):
        with pytest.raises(error, match=match):
            op(*inputs, LOCAL, LOCAL, **TOPOLOGY)


@pytest.mark.parametrize("k,n", [(128, 256), (8448, 256), (256, 320), (256, 8448)])
def test_invalid_dimensions(api, k, n):
    args = _inputs(k=k, n=n)
    for op in (api.mxfp8_alltoallv_gmm, api.mxfp8_gmm_alltoallv):
        with pytest.raises(ValueError, match="multiples of 256"):
            op(*args, LOCAL, LOCAL, **TOPOLOGY)


def test_reject_invalid_routing_and_capacity(api):
    args = _inputs()
    with pytest.raises(ValueError, match="world_size"):
        api.mxfp8_alltoallv_gmm(*args, LOCAL, LOCAL, ep_size=4, expert_num=4)
    with pytest.raises(ValueError, match="32 local experts"):
        api.mxfp8_alltoallv_gmm(*args, LOCAL, LOCAL, ep_size=2, expert_num=66)
    with pytest.raises(ValueError, match="must contain"):
        api.mxfp8_alltoallv_gmm(*args, LOCAL[:2], LOCAL, **TOPOLOGY)
    with pytest.raises(ValueError, match="non-negative"):
        api.mxfp8_alltoallv_gmm(*args, LOCAL, [1, 1, -1, 2], **TOPOLOGY)
    with pytest.raises(ValueError, match="received_rows"):
        api.mxfp8_alltoallv_gmm(*args, LOCAL, LOCAL, received_rows=2, **TOPOLOGY)
    with pytest.raises(ValueError, match="global_tokens_per_local_expert"):
        api.mxfp8_gmm_alltoallv(*args, LOCAL, [0] * 4, **TOPOLOGY)
    with pytest.raises(ValueError, match="output_rows"):
        api.mxfp8_gmm_alltoallv(*args, LOCAL, LOCAL, output_rows=1, **TOPOLOGY)
    with pytest.raises(TypeError, match="output_rows"):
        api.mxfp8_gmm_alltoallv(*args, LOCAL, LOCAL, output_rows=True, **TOPOLOGY)
