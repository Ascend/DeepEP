# Copyright (c) 2026, Lu Lu
# Modified by Joyce_An 2026

"""Compare declarations with the offline, platform-adapted API contract."""

import copy
import importlib
import inspect
import json
from pathlib import Path

import pytest

import ascend_deepep


BASELINE = json.loads(Path(__file__).with_name("api_contract.json").read_text(encoding="utf-8"))
METHODS = [
    (name, method, spec)
    for name, object_spec in BASELINE["objects"].items()
    for method, spec in object_spec["methods"].items()
]


def test_public_exports_and_type_identity():
    # The offline contract covers communication objects; the local operators
    # are project extensions and do not require a communication runtime.
    assert ascend_deepep.__all__ == BASELINE["exports"] + ["permute", "unpermute"]
    from ascend_deepep import token_layout

    assert ascend_deepep.permute is token_layout.permute
    assert ascend_deepep.unpermute is token_layout.unpermute
    for name, spec in BASELINE["objects"].items():
        assert getattr(ascend_deepep, name) is getattr(importlib.import_module(spec["module"]), name)
    from ascend_deepep.buffers import Buffer, ElasticBuffer, EPHandle
    from ascend_deepep.utils import EventHandle, EventOverlap

    assert (Buffer, ElasticBuffer, EPHandle) == (
        ascend_deepep.Buffer,
        ascend_deepep.ElasticBuffer,
        ascend_deepep.EPHandle,
    )
    assert (EventHandle, EventOverlap) == (ascend_deepep.EventHandle, ascend_deepep.EventOverlap)


@pytest.mark.parametrize("name,spec", BASELINE["objects"].items())
def test_public_methods_have_no_undeclared_aliases(name, spec):
    public = {
        key
        for key, value in inspect.getmembers(getattr(ascend_deepep, name))
        if not key.startswith("_") and (callable(value) or isinstance(value, staticmethod))
    }
    assert public == {key for key in spec["methods"] if not key.startswith("_")}


@pytest.mark.parametrize("name,method,spec", METHODS, ids=[f"{n}.{m}" for n, m, _ in METHODS])
def test_signature_matches_project_contract(name, method, spec):
    expected = copy.deepcopy(spec["parameters"])
    for deviation in BASELINE["deviations"]:
        if deviation["symbol"] == f"{name}.{method}":
            parameter = next(p for p in expected if p["name"] == deviation["parameter"])
            assert parameter["default"] == deviation["upstream_default"]
            parameter["default"] = deviation["project_default"]
    cls = getattr(ascend_deepep, name)
    actual = []
    for parameter in inspect.signature(getattr(cls, method)).parameters.values():
        value = {"name": parameter.name, "kind": parameter.kind.name}
        if parameter.default is not inspect.Parameter.empty:
            value["default"] = parameter.default
        actual.append(value)
    assert actual == expected
    assert isinstance(inspect.getattr_static(cls, method), staticmethod) == (spec["kind"] == "staticmethod")


def test_snapshot_pins_sources_and_partial_implementation():
    assert BASELINE["schema_version"] == 3
    assert "not an exact upstream signature snapshot" in BASELINE["contract"]
    assert set(BASELINE["platform_naming"]) == {
        "scaleup",
        "scaleout",
        "memory_transport",
        "qps",
        "compute_units",
        "device",
        "aligned_col_major_sf",
        "compatibility",
    }
    assert BASELINE["upstream"]["revision"] == "a56d6156febcd9976e55adc85b5155bfac9f28f8"
    assert all(len(digest) == 64 for digest in BASELINE["upstream"]["sources"].values())
    assert BASELINE["implementation_status"] == "partial_native"
    assert set(BASELINE["exports"]) == set(BASELINE["objects"])


def test_no_variadic_escape_hatch_for_unknown_arguments():
    with pytest.raises(TypeError, match="unexpected keyword"):
        ascend_deepep.ElasticBuffer.dispatch(object(), object(), made_up_option=True)
    with pytest.raises(TypeError, match="missing"):
        ascend_deepep.ElasticBuffer.combine(object(), object())


@pytest.mark.parametrize(
    "operation,old,new",
    [
        (ascend_deepep.Config, "num_max_rdma_chunked_send_tokens", "num_max_scaleout_chunked_send_tokens"),
        (ascend_deepep.Config, "num_max_rdma_chunked_recv_tokens", "num_max_scaleout_chunked_recv_tokens"),
        (ascend_deepep.Buffer, "num_rdma_bytes", "num_scaleout_bytes"),
        (ascend_deepep.Buffer, "allow_nvlink_for_low_latency_mode", "allow_memory_transport_for_low_latency_mode"),
        (ascend_deepep.Buffer, "allow_mnnvl", "allow_multinode_memory_transport"),
        (ascend_deepep.Buffer.dispatch, "num_tokens_per_rdma_rank", "num_tokens_per_scaleout_rank"),
        (ascend_deepep.ElasticBuffer.get_theoretical_num_compute_units, "rdma_gbs", "scaleout_gbs"),
    ],
)
def test_signature_publishes_upstream_name_not_compatibility_alias(operation, old, new):
    signature = inspect.signature(operation)
    value = object()
    assert signature.bind_partial(**{old: value}).arguments[old] is value
    with pytest.raises(TypeError, match="unexpected keyword"):
        signature.bind_partial(**{new: value})


@pytest.mark.parametrize(
    "cls,old,new",
    [
        (ascend_deepep.Config, "get_rdma_buffer_size_hint", "get_scaleout_buffer_size_hint"),
        (ascend_deepep.Buffer, "get_low_latency_rdma_size_hint", "get_low_latency_scaleout_size_hint"),
    ],
)
def test_size_hint_aliases_are_the_same_operation(cls, old, new):
    assert callable(getattr(cls, new))
    assert getattr(cls, old) is getattr(cls, new)


@pytest.mark.parametrize("cached", [False, True])
@pytest.mark.parametrize("mode", [None, False, True])
def test_v2_caller_shapes_bind_without_executing(cached, mode):
    arguments = dict(
        x=object(),
        num_experts=64,
        allocate_on_comm_stream=True,
        previous_event=object(),
        topk_weights=object(),
    )
    if cached:
        arguments["handle"] = object()
    else:
        arguments["topk_idx"] = object()
    if mode is not None:
        arguments["do_expand"] = mode
    bound = inspect.signature(ascend_deepep.ElasticBuffer.dispatch).bind(object(), **arguments)
    bound.apply_defaults()
    assert bound.arguments["do_expand"] is mode
    assert bound.arguments["allocate_on_comm_stream"] is True


def test_v2_output_and_event_annotations_remain_documented():
    dispatch = str(inspect.signature(ascend_deepep.ElasticBuffer.dispatch).return_annotation)
    combine = str(inspect.signature(ascend_deepep.ElasticBuffer.combine).return_annotation)
    assert "EPHandle" in dispatch and "EventOverlap" in dispatch
    assert "EventOverlap" in combine
