# Copyright (c) 2026, Lu Lu
# Modified by zhu-mingzhe71 2026
"""Stable Python facade for CatCCOS UDMA operators."""

import struct
from numbers import Integral
from typing import Mapping, Optional, Sequence, Tuple, Union

import torch

from .runtime import _control_device, get_udma_config
from ._tiling import TILING_FIELDS, validate_tiling


RouteInput = Union[torch.Tensor, Sequence[int]]


def _tiling_arguments(operator, tiling, x, weight, ep_size, output_all_to_allv=False):
    if tiling is None:
        return {}
    profile = validate_tiling(
        operator,
        tiling,
        output_all_to_allv=output_all_to_allv,
        m=x.shape[0],
        n=weight.shape[2],
        k=x.shape[1],
        world_size=ep_size,
    )
    return {"tiling": [profile[name] for name in TILING_FIELDS[operator]]}


_MOE_ROUTE_MAX_RANKS = 8
_MOE_ROUTE_MAX_LOCAL_EXPERTS = 64
_MOE_ROUTE_MAX_SEGMENTS = _MOE_ROUTE_MAX_RANKS * _MOE_ROUTE_MAX_LOCAL_EXPERTS
_MOE_ROUTE_HEADER_SIZE = 4 * 4
_MOE_ROUTE_PEER_ROWS_OFFSET = _MOE_ROUTE_HEADER_SIZE
_MOE_ROUTE_EXPERT_ROWS_OFFSET = _MOE_ROUTE_PEER_ROWS_OFFSET + _MOE_ROUTE_MAX_RANKS * 8
_MOE_ROUTE_SEGMENTS_OFFSET = _MOE_ROUTE_EXPERT_ROWS_OFFSET + _MOE_ROUTE_MAX_LOCAL_EXPERTS * 8
_MOE_ROUTE_SEGMENT_SIZE = 24
_MOE_ROUTE_METADATA_SIZE = _MOE_ROUTE_SEGMENTS_OFFSET + _MOE_ROUTE_MAX_SEGMENTS * _MOE_ROUTE_SEGMENT_SIZE


def _host_route_values(route: RouteInput, name: str):
    if torch.is_tensor(route):
        if route.device.type != "cpu":
            return None
        if route.dtype != torch.int64:
            raise TypeError("{} CPU tensor must have dtype torch.int64".format(name))
        values = route.reshape(-1).tolist()
    else:
        if isinstance(route, (str, bytes)):
            raise TypeError("{} must be a Tensor or a sequence of integers".format(name))
        try:
            values = list(route)
        except TypeError as error:
            raise TypeError("{} must be a Tensor or a sequence of integers".format(name)) from error

    normalized = []
    for index, value in enumerate(values):
        if isinstance(value, bool) or not isinstance(value, Integral):
            raise TypeError("{}[{}] must be an integer".format(name, index))
        value = int(value)
        if value < 0:
            raise ValueError("{}[{}] must be non-negative".format(name, index))
        normalized.append(value)
    return normalized


def _normalize_route(
    route: RouteInput,
    name: str,
    x: torch.Tensor,
    expected_elements: int,
):
    host_values = _host_route_values(route, name)
    if host_values is not None:
        if len(host_values) != expected_elements:
            raise ValueError("{} must contain {} elements".format(name, expected_elements))
        return (
            torch.tensor(host_values, dtype=torch.int64, device=x.device),
            host_values,
        )

    if route.dtype != torch.int64:
        raise TypeError("{} NPU tensor must have dtype torch.int64".format(name))
    if route.device != x.device:
        raise ValueError("{} and x must be on the same NPU".format(name))
    route = route.reshape(-1).contiguous()
    if route.numel() != expected_elements:
        raise ValueError("{} must contain {} elements".format(name, expected_elements))
    return route, None


def _normalize_received_rows(
    received_rows: Optional[int],
    global_route: torch.Tensor,
    global_host_values,
    max_rows: int,
) -> int:
    host_sum = sum(global_host_values) if global_host_values is not None else None
    if received_rows is None:
        received_rows = host_sum if host_sum is not None else int(global_route.sum().item())
    elif isinstance(received_rows, bool) or not isinstance(received_rows, Integral):
        raise TypeError("received_rows must be an integer")
    else:
        received_rows = int(received_rows)

    if received_rows < 0 or received_rows > max_rows:
        raise ValueError("received_rows must be in [0, ep_size * x.shape[0]]")
    if host_sum is not None and received_rows != host_sum:
        raise ValueError("received_rows does not match sum(global_tokens_per_local_expert)")
    return received_rows


def _build_route_metadata(
    global_host_values,
    ep_size: int,
    expert_num: int,
    device,
) -> torch.Tensor:
    """Pack CatCCOS route prefixes on the host and copy them to the NPU."""
    local_expert_num = expert_num // ep_size
    if ep_size > _MOE_ROUTE_MAX_RANKS:
        raise ValueError("route metadata supports at most 8 EP ranks")
    if local_expert_num > _MOE_ROUTE_MAX_LOCAL_EXPERTS:
        raise ValueError("route metadata supports at most 64 local experts")

    segment_count = ep_size * local_expert_num
    metadata = bytearray(_MOE_ROUTE_METADATA_SIZE)
    struct.pack_into(
        "<IIII",
        metadata,
        0,
        ep_size,
        local_expert_num,
        segment_count,
        0,
    )
    source_offsets = [0] * ep_size
    peer_rows = [0] * ep_size
    expert_rows = [0] * local_expert_num
    output_offset = 0
    segment_index = 0
    for local_expert in range(local_expert_num):
        for source_rank in range(ep_size):
            rows = global_host_values[source_rank * local_expert_num + local_expert]
            if rows > 0xFFFFFFFF:
                raise ValueError("global_tokens_per_local_expert values must fit uint32")
            struct.pack_into(
                "<QQIHH",
                metadata,
                _MOE_ROUTE_SEGMENTS_OFFSET + segment_index * _MOE_ROUTE_SEGMENT_SIZE,
                source_offsets[source_rank],
                output_offset,
                rows,
                source_rank,
                local_expert,
            )
            source_offsets[source_rank] += rows
            peer_rows[source_rank] += rows
            expert_rows[local_expert] += rows
            output_offset += rows
            segment_index += 1

    for source_rank, rows in enumerate(peer_rows):
        struct.pack_into("<Q", metadata, _MOE_ROUTE_PEER_ROWS_OFFSET + source_rank * 8, rows)
    for local_expert, rows in enumerate(expert_rows):
        struct.pack_into(
            "<Q",
            metadata,
            _MOE_ROUTE_EXPERT_ROWS_OFFSET + local_expert * 8,
            rows,
        )

    # frombuffer avoids converting the 12.6-KiB descriptor into Python ints.
    # The following .to() is the one additional H2D accepted by the host-route
    # convenience path.
    return torch.frombuffer(metadata, dtype=torch.uint8).to(device=device)


def alltoallv_gmm(
    x: torch.Tensor,
    weight: torch.Tensor,
    local_tokens_per_expert: RouteInput,
    global_tokens_per_local_expert: RouteInput,
    *,
    ep_size: int,
    expert_num: int,
    received_rows: Optional[int] = None,
    out: Optional[torch.Tensor] = None,
    output_all_to_allv: bool = False,
    all_to_allv_out: Optional[torch.Tensor] = None,
    tiling: Optional[Mapping[str, int]] = None,
) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
    """Dispatch tokens with UDMA and apply the destination rank's grouped matmuls.

    ``x`` is ordered by global expert according to ``local_tokens_per_expert``.
    Route inputs may be flat int64 tensors or host integer sequences with
    ``expert_num`` elements. The global table is laid out by source rank and
    then local expert.
    It is a regular contiguous BF16 NPU tensor; UDMA reads it directly as the
    local source of remote PUT operations, without symmetric-input staging.
    The output has exact shape ``[received_rows, n]``, where ``received_rows``
    equals the sum of the global route table. Pass the host-known value to avoid
    a device-to-host synchronization when the global route is an NPU tensor.
    Host routes are a convenience path that performs a small host-to-device copy
    on every call. When exporting AllToAllV, a host global route additionally
    builds and copies CatCCOS route-prefix metadata so the kernel can select its
    optimized metadata path. Reuse device route tensors for performance-critical
    loops; their export path avoids D2H and uses the compatible kernel fallback.

    When ``output_all_to_allv=True``, the call returns ``(output,
    all_to_allv_output)``. The second tensor is the exact BF16 activation consumed
    by grouped matmul, ordered by local expert first and source rank second, with
    shape ``[sum(global_tokens_per_local_expert), k]``. The default path selects
    the original kernel variant and performs no export copy.

    ``tiling`` overrides the built-in shape profile with a measured search
    result. Every rank must pass the same configuration for this collective.
    Load it once with :func:`load_tiling_config` outside the hot loop.
    """
    config = get_udma_config()
    if ep_size != config.world_size:
        raise ValueError("TP=1 requires ep_size == UDMA world_size")
    if expert_num <= 0 or expert_num % ep_size:
        raise ValueError("expert_num must be positive and divisible by ep_size")
    tiling_arguments = _tiling_arguments(
        "all_to_allv_grouped_mat_mul",
        tiling,
        x,
        weight,
        ep_size,
        output_all_to_allv,
    )
    local_tokens_per_expert, local_host_values = _normalize_route(
        local_tokens_per_expert,
        "local_tokens_per_expert",
        x,
        expert_num,
    )
    global_tokens_per_local_expert, global_host_values = _normalize_route(
        global_tokens_per_local_expert,
        "global_tokens_per_local_expert",
        x,
        expert_num,
    )
    if local_host_values is not None and sum(local_host_values) != x.shape[0]:
        raise ValueError("sum(local_tokens_per_expert) must equal x.shape[0]")
    received_rows = _normalize_received_rows(
        received_rows,
        global_tokens_per_local_expert,
        global_host_values,
        ep_size * x.shape[0],
    )
    arguments = (
        x,
        weight,
        local_tokens_per_expert,
        global_tokens_per_local_expert,
        ep_size,
        expert_num,
        received_rows,
    )
    if all_to_allv_out is not None and not output_all_to_allv:
        raise ValueError("all_to_allv_out requires output_all_to_allv=True")
    if not output_all_to_allv:
        if out is None:
            return torch.ops.deep_ep_ep_gmm_fused.all_to_allv_grouped_mat_mul_udma(*arguments, **tiling_arguments)
        return torch.ops.deep_ep_ep_gmm_fused.all_to_allv_grouped_mat_mul_udma_out(*arguments, out, **tiling_arguments)

    if all_to_allv_out is None:
        all_to_allv_out = torch.empty((received_rows, x.shape[1]), dtype=x.dtype, device=x.device)
    elif tuple(all_to_allv_out.shape) != (received_rows, x.shape[1]):
        raise ValueError("all_to_allv_out must have shape [sum(global_tokens_per_local_expert), x.shape[1]]")
    route_metadata = (
        _build_route_metadata(global_host_values, ep_size, expert_num, x.device)
        if global_host_values is not None
        else None
    )
    if out is None:
        return torch.ops.deep_ep_ep_gmm_fused.all_to_allv_grouped_mat_mul_udma_export(
            *arguments, route_metadata, all_to_allv_out, **tiling_arguments
        )
    return torch.ops.deep_ep_ep_gmm_fused.all_to_allv_grouped_mat_mul_udma_out_export(
        *arguments, route_metadata, out, all_to_allv_out, **tiling_arguments
    )


def gmm_alltoallv(
    x: torch.Tensor,
    weight: torch.Tensor,
    local_tokens_per_expert: RouteInput,
    global_tokens_per_local_expert: RouteInput,
    *,
    ep_size: int,
    expert_num: int,
    out: Optional[torch.Tensor] = None,
    tiling: Optional[Mapping[str, int]] = None,
) -> torch.Tensor:
    """Apply local grouped matmuls and return tokens with UDMA AllToAllV.

    ``x`` is a regular contiguous BF16 NPU tensor grouped by this rank's local
    experts and has ``sum(global_tokens_per_local_expert)`` rows. The result has
    shape ``[sum(local_tokens_per_expert), n]`` and resides in regular NPU memory.
    Route inputs may be flat int64 tensors or host integer sequences with
    ``expert_num`` elements. The global table is laid out by source rank and
    then local expert. Host routes are copied to the same NPU as ``x`` on every
    call. When ``local_tokens_per_expert`` is host-resident, its known sum is
    used to allocate the exact output without a route-count D2H synchronization.
    UDMA GET writes directly to that local allocation, so a reusable ``out`` can
    be created with :func:`torch.empty` and no symmetric-output staging or D2D
    copy is required.

    ``tiling`` accepts a search result loaded with :func:`load_tiling_config`.
    Meta/FakeTensor and ``torch.compile`` require ``out`` with shape
    ``[sum(local_tokens_per_expert), weight.shape[2]]``; that row count cannot
    be inferred from the input shape under imbalanced routing.
    All ranks in the collective must use the same configuration.
    """
    config = get_udma_config()
    if ep_size != config.world_size:
        raise ValueError("TP=1 requires ep_size == UDMA world_size")
    if expert_num <= 0 or expert_num % ep_size:
        raise ValueError("expert_num must be positive and divisible by ep_size")
    tiling_arguments = _tiling_arguments(
        "grouped_mat_mul_all_to_allv",
        tiling,
        x,
        weight,
        ep_size,
    )
    local_tokens_per_expert, local_host_values = _normalize_route(
        local_tokens_per_expert,
        "local_tokens_per_expert",
        x,
        expert_num,
    )
    global_tokens_per_local_expert, global_host_values = _normalize_route(
        global_tokens_per_local_expert,
        "global_tokens_per_local_expert",
        x,
        expert_num,
    )
    if global_host_values is not None and sum(global_host_values) != x.shape[0]:
        raise ValueError("sum(global_tokens_per_local_expert) must equal x.shape[0]")
    if local_host_values is not None:
        output_rows = sum(local_host_values)
        expected_output_shape = (output_rows, weight.shape[2])
        if out is None:
            out = torch.empty(expected_output_shape, dtype=x.dtype, device=x.device)
        elif tuple(out.shape) != expected_output_shape:
            raise ValueError("out must have shape [sum(local_tokens_per_expert), n]")
    arguments = (
        x,
        weight,
        local_tokens_per_expert,
        global_tokens_per_local_expert,
        ep_size,
        expert_num,
    )
    if out is None:
        return torch.ops.deep_ep_ep_gmm_fused.grouped_mat_mul_all_to_allv_udma(*arguments, **tiling_arguments)
    return torch.ops.deep_ep_ep_gmm_fused.grouped_mat_mul_all_to_allv_udma_out(*arguments, out, **tiling_arguments)


_MX_TRAILER_BYTES = 256
_MX_MAX_LOCAL_EXPERTS = 32


def validate_mxfp8_routes(
    local_tokens_per_expert: RouteInput,
    global_tokens_per_local_expert: RouteInput,
    *,
    group: torch.distributed.ProcessGroup,
    expert_num: int,
    output_rows: int,
    received_rows: int,
) -> None:
    """Debug a route collectively before dispatch or combine, outside the hot path.

    All ranks must call in the same order with the EP group passed to udma_group.
    output_rows is the dispatch input size M and received_rows is the local GMM
    size R. This diagnostic reads back device counts and synchronizes all peers.
    """
    config = get_udma_config()
    dist = torch.distributed
    if group is None or tuple(dist.get_process_group_ranks(group)) != config.members:
        raise ValueError("group must match the EP group used to initialize UDMA")
    size = config.world_size

    def counts(route, name):
        if torch.is_tensor(route):
            if route.layout != torch.strided or route.is_nested or str(route.device) not in ("cpu", config.device):
                raise ValueError(f"{name} must be a dense CPU or local NPU tensor")
            route = route.cpu()
        return _host_route_values(route, name)

    # A fixed-size record lets all ranks reject even a malformed table or a
    # different expert count. A zero header signals a local validation error.
    record = torch.zeros(1 + 2 * size * _MX_MAX_LOCAL_EXPERTS, dtype=torch.int64, device="cpu")
    try:
        send = counts(local_tokens_per_expert, "local_tokens_per_expert")
        recv = counts(global_tokens_per_local_expert, "global_tokens_per_local_expert")
        experts, m, r = counts([expert_num, output_rows, received_rows], "expert and row counts")
    except (TypeError, ValueError):
        experts = 0
    if (
        0 < experts <= size * _MX_MAX_LOCAL_EXPERTS
        and experts % size == 0
        and len(send) == len(recv) == experts
        and 0 < m == sum(send) < 1 << 32
        and r == sum(recv) < 1 << 32
    ):
        record[: 1 + 2 * experts] = torch.tensor([experts, *send, *recv], device="cpu")
    record = record.to(_control_device(group, config.device))
    peers = [torch.empty_like(record) for _ in range(size)]
    dist.all_gather(peers, record, group=group)
    routes = torch.stack([peer.cpu() for peer in peers])
    if not routes[0, 0] or not torch.all(routes[:, 0] == routes[0, 0]):
        raise ValueError("invalid MXFP8 route counts, row totals or expert topology on one or more ranks")
    send, recv = routes[:, 1 : 1 + 2 * experts].reshape(size, 2, size, -1).unbind(1)
    if not torch.all(send.sum((1, 2)) == send[0].sum()):
        raise ValueError("output_rows must be equal on all ranks")
    if not torch.equal(send, recv.transpose(0, 1)):
        raise ValueError("send and receive counts disagree across ranks")


def _pack_mxfp8(data: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    # Keep the E4M3FN and E8M0 bytes in the same UDMA row. The kernel reads
    # K // 32 bytes of scale from a fixed-size, zero-padded trailer.
    if data.shape[0] == 0:
        return scale.new_empty((0, data.shape[-1] + _MX_TRAILER_BYTES))
    payload = data.view(torch.uint8)
    scales = scale.flatten(-2)
    padding = _MX_TRAILER_BYTES - scales.shape[-1]
    if padding:
        zeros = scales.new_zeros((*scales.shape[:-1], padding))
        return torch.cat((payload, scales, zeros), dim=-1)
    return torch.cat((payload, scales), dim=-1)


def _mxfp8_inputs(x, x_scale, weight, weight_scale, local, global_counts, ep_size, expert_num):
    config = get_udma_config()
    if ep_size != config.world_size:
        raise ValueError("TP=1 requires ep_size == UDMA world_size")
    if expert_num <= 0 or expert_num % ep_size:
        raise ValueError("expert_num must be positive and divisible by ep_size")
    if expert_num // ep_size > _MX_MAX_LOCAL_EXPERTS:
        raise ValueError("MXFP8 supports at most 32 local experts")
    if x.ndim != 2:
        raise ValueError("x must have shape [m, k]")
    k = x.shape[1]
    if weight.ndim != 3 or weight.shape[0] != expert_num // ep_size or weight.shape[2] != k:
        raise ValueError("weight must have shape [expert_num / ep_size, n, k]")
    if any(d < 256 or d > 8192 or d % 256 for d in (k, weight.shape[1])):
        raise ValueError("k and n must be multiples of 256 in [256, 8192]")
    for name, data, scale in (("x", x, x_scale), ("weight", weight, weight_scale)):
        if data.dtype != torch.float8_e4m3fn or scale.dtype != torch.uint8:
            raise TypeError(f"{name} must be float8_e4m3fn and {name}_scale must be uint8")
        if scale.shape != (*data.shape[:-1], k // 64, 2):
            raise ValueError(f"{name}_scale must match {name} with its last dimension replaced by [k // 64, 2]")
        if data.device != x.device or scale.device != x.device:
            raise ValueError(f"{name} and {name}_scale must be on the same device as x")
        if not data.is_contiguous() or not scale.is_contiguous():
            raise ValueError(f"{name} and {name}_scale must be contiguous")
    return (
        _normalize_route(local, "local_tokens_per_expert", x, expert_num),
        _normalize_route(global_counts, "global_tokens_per_local_expert", x, expert_num),
    )


def mxfp8_alltoallv_gmm(
    x: torch.Tensor,
    x_scale: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    local_tokens_per_expert: RouteInput,
    global_tokens_per_local_expert: RouteInput,
    *,
    ep_size: int,
    expert_num: int,
    received_rows: Optional[int] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Dispatch MXFP8 rows and apply the destination experts' weights.

    Contiguous E4M3FN inputs are [M,K] and [local_experts,N,K]. Their uint8
    E8M0 scales replace K by [K//64,2]. K and N are multiples of 256 up to
    8192. M is positive and common to all ranks. Route tables follow
    :func:`alltoallv_gmm`. Pass received_rows=sum(global_tokens_per_local_expert)
    to avoid synchronizing an NPU route table. Incorrect row counts can cause
    out-of-bounds writes. For debugging, call :func:`validate_mxfp8_routes` first.

    Returns BF16 [R,N], E4M3FN [R,K] and uint8 [R,K//64,2], in local expert
    then source-rank order. The exported rows own their storage for backward.
    """
    (local, local_host), (global_counts, global_host) = _mxfp8_inputs(
        x, x_scale, weight, weight_scale, local_tokens_per_expert, global_tokens_per_local_expert, ep_size, expert_num
    )
    m, k = x.shape
    if m == 0:
        raise ValueError("dispatch requires a positive x.shape[0]")
    if local_host is not None and sum(local_host) != m:
        raise ValueError("sum(local_tokens_per_expert) must equal x.shape[0]")
    received_rows = _normalize_received_rows(received_rows, global_counts, global_host, ep_size * m)
    output, exported = torch.ops.deep_ep_ep_gmm_fused.mxfp8_alltoallv_gmm(
        _pack_mxfp8(x, x_scale),
        _pack_mxfp8(weight, weight_scale),
        local,
        global_counts,
        ep_size,
        expert_num,
        received_rows,
    )
    if received_rows == 0:
        return output, x.new_empty((0, k)), x_scale.new_empty((0, k // 64, 2))
    # Even single-row slices can alias the full packed allocation after
    # contiguous(). Clone them separately so replay can own each tensor.
    data = exported[:, :k].clone(memory_format=torch.contiguous_format)
    scale = exported[:, k : k + k // 32].clone(memory_format=torch.contiguous_format)
    return output, data.view(torch.float8_e4m3fn), scale.view(received_rows, k // 64, 2)


def mxfp8_gmm_alltoallv(
    x: torch.Tensor,
    x_scale: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    local_tokens_per_expert: RouteInput,
    global_tokens_per_local_expert: RouteInput,
    *,
    ep_size: int,
    expert_num: int,
    output_rows: Optional[int] = None,
) -> torch.Tensor:
    """Apply local MXFP8 grouped matmuls and return BF16 rows to their source.

    Use the original dispatch tables, without exchanging them. The data,
    weight and scale layouts match :func:`mxfp8_alltoallv_gmm`. Local input
    rows equal sum(global_tokens_per_local_expert), possibly zero. Pass
    output_rows=sum(local_tokens_per_expert) to avoid synchronizing the NPU.
    Incorrect row counts can cause out-of-bounds writes. For debugging,
    call :func:`validate_mxfp8_routes` first.
    """
    (local, local_host), (global_counts, global_host) = _mxfp8_inputs(
        x, x_scale, weight, weight_scale, local_tokens_per_expert, global_tokens_per_local_expert, ep_size, expert_num
    )
    if global_host is not None and sum(global_host) != x.shape[0]:
        raise ValueError("sum(global_tokens_per_local_expert) must equal x.shape[0]")
    if output_rows is None:
        output_rows = sum(local_host) if local_host is not None else int(local.sum().item())
    elif isinstance(output_rows, bool) or not isinstance(output_rows, Integral):
        raise TypeError("output_rows must be an integer")
    if local_host is not None and output_rows != sum(local_host):
        raise ValueError("output_rows does not match sum(local_tokens_per_expert)")
    if output_rows <= 0 or x.shape[0] > ep_size * output_rows:
        raise ValueError("output_rows must be positive and ep_size * output_rows must cover the received rows")
    return torch.ops.deep_ep_ep_gmm_fused.mxfp8_gmm_alltoallv(
        _pack_mxfp8(x, x_scale),
        _pack_mxfp8(weight, weight_scale),
        local,
        global_counts,
        ep_size,
        expert_num,
        int(output_rows),
    )


# Descriptive aliases share the callable, signature and return contract.
all_to_allv_grouped_matmul = alltoallv_gmm
grouped_matmul_all_to_allv = gmm_alltoallv
