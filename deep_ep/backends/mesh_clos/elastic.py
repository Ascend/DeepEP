# Copyright (c) 2026, Lu Lu

# API signatures adapted from DeepSeek DeepEP; see third-party/deepseek-deepep.LICENSE.
"""V2 expanded dispatch/combine and their Notify metadata orchestration."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Optional, Tuple, Union

from ..._native import _unavailable, dispatch_jit_enabled, npu_api, require_native
from ..._runtime import Runtime, rank_and_world, runtime_of, warn_unclosed
from ..._machine import HandleSelector
from ..._compat import public_keywords
from ...utils import api_statistics as _api_stats
from ...utils.api_statistics import initialize_api_statistics, record_native
from ...utils.event import EventHandle as _EventHandle, EventOverlap as _EventOverlap
from ._elastic_layout import (
    combine_layout,
    dispatch_layout,
    elastic_size_hint,
    integer,
    validate_hidden,
    workspace_layout,
)

if TYPE_CHECKING:
    import torch
    import torch.distributed as dist
    from ...utils.event import EventHandle, EventOverlap


_PERSISTENT = (
    "server_mask",
    "dst",
    "forward_list",
    "forward_counts",
    "backward_list",
    "backward_counts",
    "chunk_ranges",
    "chunk_masks",
    "rank_rows",
    "gather_rows",
    "expert_totals",
    "weight_return_meta",
)

_NOTIFY_SCRATCH_NAMES = ("meta", "hist", "bases", "prefix", "counts", "gateways", "local_dst")
_NOTIFY_PERSISTENT_NAMES = _PERSISTENT
_DTYPE_BYTES = {"int32": 4, "int64": 8, "uint8": 1, "float32": 4}
_MAX_LAYOUT_CACHE = 256


def _cache_put(cache, key, value):
    if len(cache) >= _MAX_LAYOUT_CACHE:
        cache.pop(next(iter(cache)))
    cache[key] = value


def _build_slab_plan(torch, spec_items):
    offset = 0
    offsets = {}
    view_specs = {}
    for name, (shape, dtype_name) in spec_items:
        itemsize = _DTYPE_BYTES[dtype_name]
        nbytes = math.prod(shape) * itemsize
        aligned = (offset + 511) & ~511
        offsets[name] = aligned
        view_specs[name] = (aligned, nbytes, shape, getattr(torch, dtype_name))
        offset = aligned + nbytes
    return max(offset, 512), offsets, view_specs


def _alloc_slab_raw(torch, total_bytes, device):
    slab = torch.empty((total_bytes,), dtype=torch.uint8, device=device)
    base_ptr = slab.data_ptr()
    if base_ptr & 511:
        slab_pad = torch.empty((total_bytes + 512,), dtype=torch.uint8, device=device)
        pad = (512 - (slab_pad.data_ptr() & 511)) & 511
        slab = slab_pad[pad : pad + total_bytes]
        base_ptr = slab.data_ptr()
    return slab, base_ptr


def _verify_fast_routing(torch, handle, check_combine=False):
    idx_outside, idx_ptr, idx_ver, slab, slab_ptr, slab_ver, view_specs = handle._fast_routing_sig
    d = handle.__dict__
    if (
        handle._slab_owner is not slab
        or torch.is_inference(slab)
        or (slab.data_ptr(), slab._version) != (slab_ptr, slab_ver)
    ):
        raise ValueError("Cached routing was modified")
    if idx_outside is not None and (
        d.get("topk_idx") is not idx_outside
        or torch.is_inference(idx_outside)
        or (idx_outside.data_ptr(), idx_outside._version) != (idx_ptr, idx_ver)
    ):
        raise ValueError("Cached routing was modified")
    mat = d.get("_materialized_views")
    for name in view_specs:
        if name in d and (mat is None or d[name] is not mat.get(name)):
            raise ValueError(f"Cached routing view was replaced: {name}")
    if "_peer_plan" not in view_specs and "_peer_plan" in d:
        raise ValueError("Cached routing view was replaced: _peer_plan")


def _collective_check(runtime, error, signature, operation, phase=0, *, force=False):
    """Exchange fixed-size records for debug checks, route validation or JIT preparation."""
    if runtime.group is None or not (runtime.debug_collectives or force):
        if error is not None:
            raise error
        return
    import torch
    import torch.distributed as dist

    width = 14
    if len(signature) > width:
        error = error or ValueError(f"{operation} preflight signature exceeds {width} fields")
    signature = [] if error is not None else signature
    values = [int(error is not None), {"Notify": 0, "Dispatch": 1, "Combine": 2}[operation], phase, len(signature)]
    values += [*signature, *([0] * (width - len(signature)))]
    device = f"npu:{runtime.device}" if str(dist.get_backend(runtime.group)) == "hccl" else "cpu"
    with torch.inference_mode(False), torch.no_grad():
        local = torch.tensor(values, dtype=torch.int64, device=device)
        peers = torch.empty((runtime.world_size, len(values)), dtype=local.dtype, device=local.device)
    dist.all_gather(list(peers.unbind(0)), local, group=runtime.group)
    gathered = peers.cpu().tolist()
    if any(row[1:3] != gathered[0][1:3] for row in gathered):
        raise ValueError(f"{operation} preflight: ranks disagree on operation or call order")
    failed = [rank for rank, row in enumerate(gathered) if row[0]]
    if failed:
        raise ValueError(f"{operation} preflight failed on ranks {failed}: {error or 'see the failing rank log'}")
    if any(row[3:] != gathered[0][3:] for row in gathered):
        raise ValueError(f"{operation} ranks disagree on call parameters or configured capacity")


def _check_ht_routes(runtime):
    """Check deferred QP0 routes under notify_lock before HT Dispatch. Cache only group-wide success."""
    if not getattr(runtime, "ht_route_check_pending", False):
        return
    # A failed launch may have left peers unable to join another preflight.
    if runtime.notify_failed:
        raise RuntimeError("A previous communication launch failed; restart the distributed job")
    error = None
    try:
        runtime.native.check_ht_routes()
    except Exception as exc:
        error = exc
    _collective_check(runtime, error, [], "Dispatch", phase=3, force=True)
    runtime.ht_route_check_pending = False


def _payload_empty(shape, *, dtype, device, torch_mod=None):
    torch = torch_mod
    if torch is None:
        import torch

    # PTA page_size:1g applies to the large pool. Preserve normal tensor
    # stream/lifetime ownership while keeping payloads out of the small pool.
    if len(shape) == 2:
        count = shape[0] * shape[1]
        itemsize = dtype.itemsize
        if count * itemsize >= (2 << 20):
            return torch.empty(shape, dtype=dtype, device=device)
    else:
        count = 1
        for size in shape:
            count *= size
        itemsize = dtype.itemsize
        if count * itemsize >= (2 << 20):
            return torch.empty(shape, dtype=dtype, device=device)
    storage = torch.empty(max(count, (2 << 20) // itemsize), dtype=dtype, device=device)
    return storage[:count].view(shape)


class EPHandle(metaclass=HandleSelector):
    """Routing metadata owner; metadata_only distinguishes notify from payload dispatch."""

    num_recv_tokens = None
    psum_num_recv_tokens_per_scaleup_rank = None
    recv_src_metadata = None
    dst_buffer_slot_idx = None
    token_metadata_at_forward = None
    channel_linked_list = None
    is_low_latency = False
    token_type = None
    destination_index = None
    relay_read_index = None
    source_mask = None
    source_weights = None
    send_counts = None
    expert_recv_counts = None
    trace = None
    metadata_only = True
    metadata_version = 7
    _combine_layout_cache = None
    _slab_owner = None
    _topk_outside = None
    _dispatch_ptrs = None
    _combine_ptrs = None
    _fast_routing_sig = None

    def __getattr__(self, name):
        spec = self.__dict__.get("_slab_views_spec")
        if spec is not None:
            entry = spec.get(name)
            if entry is not None:
                aligned, nbytes, shape, dt = entry
                import torch

                with torch.inference_mode(False), torch.no_grad():
                    view = self._slab_owner[aligned : aligned + nbytes].view(dt).view(shape)
                    if name == "weight_return_meta":
                        view = view[: self.num_expanded_tokens]
                self.__dict__[name] = view
                self._materialized_views[name] = view
                return view
        raise AttributeError(f"{type(self).__name__!r} object has no attribute {name!r}")

    @classmethod
    def _fast_notify(
        cls,
        num_experts,
        capacity,
        notify_cores,
        topk_outside,
        expanded_tokens,
        count_list,
        view_specs,
        address_stride,
        gather_stride,
        rank,
        world_size,
        num_tokens,
        num_topk,
        hidden,
        chunk_tokens,
        rank_dedup,
        buffer_token,
        slab_owner,
        slab_ptr,
        dispatch_ptrs,
        combine_ptrs,
    ):
        h = object.__new__(cls)
        h.do_expand = True
        h.num_experts = num_experts
        h.expert_alignment = 1
        h.num_max_tokens_per_rank = capacity
        h.num_compute_units = notify_cores
        if topk_outside is not None:
            h.topk_idx = topk_outside
        h._topk_outside = topk_outside
        h.num_expanded_tokens = expanded_tokens
        h.num_recv_tokens_per_expert_list = count_list
        h._psum_num_recv_tokens_per_expert = None
        h._num_unaligned_recv_tokens_per_expert = None
        h.address_stride = address_stride
        h._gather_stride = gather_stride
        h.rank = rank
        h.world_size = world_size
        h.num_tokens = num_tokens
        h.num_topk = num_topk
        h.hidden = hidden
        h.chunk_tokens = chunk_tokens
        h._rank_return_plan = rank_dedup
        h._buffer_token = buffer_token
        h._slab_owner = slab_owner
        h._slab_views_spec = view_specs
        h._materialized_views = {}
        h._dispatch_ptrs = dispatch_ptrs
        h._combine_ptrs = combine_ptrs
        h._fast_routing_sig = (
            topk_outside,
            topk_outside.data_ptr() if topk_outside is not None else 0,
            topk_outside._version if topk_outside is not None else 0,
            slab_owner,
            slab_ptr,
            slab_owner._version,
            view_specs,
        )
        h._routing_versions = None
        h._dispatch_layout_cache = {}
        return h

    def __init__(
        self,
        do_expand: bool,
        num_experts: int,
        expert_alignment: int,
        num_max_tokens_per_rank: int,
        num_compute_units: int,
        topk_idx: torch.Tensor,
        num_recv_tokens: int,
        num_expanded_tokens: int,
        num_recv_tokens_per_expert_list: list,
        psum_num_recv_tokens_per_scaleup_rank: torch.Tensor,
        psum_num_recv_tokens_per_expert: torch.Tensor,
        num_unaligned_recv_tokens_per_expert: torch.Tensor,
        recv_src_metadata: torch.Tensor,
        dst_buffer_slot_idx: torch.Tensor,
        token_metadata_at_forward: Optional[torch.Tensor],
        channel_linked_list: Optional[torch.Tensor],
        is_low_latency: bool = False,
    ):
        require_native("EPHandle.__init__")
        self.do_expand = do_expand
        self.num_experts = num_experts
        self.expert_alignment = expert_alignment
        self.num_max_tokens_per_rank = num_max_tokens_per_rank
        self.num_compute_units = num_compute_units
        self.topk_idx = topk_idx
        self.num_recv_tokens = num_recv_tokens
        self.num_expanded_tokens = num_expanded_tokens
        self.num_recv_tokens_per_expert_list = num_recv_tokens_per_expert_list
        self.psum_num_recv_tokens_per_scaleup_rank = psum_num_recv_tokens_per_scaleup_rank
        self._psum_num_recv_tokens_per_expert = psum_num_recv_tokens_per_expert
        self._num_unaligned_recv_tokens_per_expert = num_unaligned_recv_tokens_per_expert
        self.recv_src_metadata = recv_src_metadata
        self.dst_buffer_slot_idx = dst_buffer_slot_idx
        self.token_metadata_at_forward = token_metadata_at_forward
        self.channel_linked_list = channel_linked_list
        self.is_low_latency = is_low_latency
        self.token_type = None
        self.destination_index = None
        self.relay_read_index = None
        self.source_mask = None
        self.source_weights = None
        self.send_counts = None
        self.expert_recv_counts = None
        self.server_mask = None
        self.dst = None
        self.forward_list = None
        self.forward_counts = None
        self.backward_list = None
        self.backward_counts = None
        self.chunk_ranges = None
        self.chunk_masks = None
        self.rank_rows = None
        self.gather_rows = None
        self.expert_totals = None
        self.weight_return_meta = None
        self.dispatch_dst = None
        self.address_stride = None
        self.rank = None
        self.world_size = None
        self.num_tokens = None
        self.num_topk = None
        self.chunk_tokens = None
        self.trace = None
        self.hidden = None
        self.metadata_only = True
        self.metadata_version = 7
        self._buffer_token = None
        self._routing_versions = {}
        self._gather_stride = None
        self._combine_layout_cache = None
        self._dispatch_layout_cache = {}

    @property
    def num_unaligned_recv_tokens_per_expert(self):
        value = self._num_unaligned_recv_tokens_per_expert
        if value is None and self.expert_totals is not None:
            import torch

            local_experts = self.num_experts // self.world_size
            begin = self.rank * local_experts
            with torch.inference_mode(False), torch.no_grad():
                value = self.expert_totals[begin : begin + local_experts].clone()
            self._num_unaligned_recv_tokens_per_expert = value
        return value

    @num_unaligned_recv_tokens_per_expert.setter
    def num_unaligned_recv_tokens_per_expert(self, value):
        self._num_unaligned_recv_tokens_per_expert = value

    @property
    def psum_num_recv_tokens_per_expert(self):
        value = self._psum_num_recv_tokens_per_expert
        if value is None and self.num_unaligned_recv_tokens_per_expert is not None:
            import torch

            with torch.inference_mode(False), torch.no_grad():
                value = self.num_unaligned_recv_tokens_per_expert.cumsum(0, dtype=torch.int32)
            self._psum_num_recv_tokens_per_expert = value
        return value

    @psum_num_recv_tokens_per_expert.setter
    def psum_num_recv_tokens_per_expert(self, value):
        self._psum_num_recv_tokens_per_expert = value

    @property
    def num_sms(self):
        """The saved AIV count; the upstream name does not change its unit."""
        return self.num_compute_units

    @num_sms.setter
    def num_sms(self, value):
        self.num_compute_units = value


class ElasticBuffer:
    """Own a restricted native resource session; see docs/api.md."""

    _notify_layout_cache = None
    _workspace_layout_cache = None
    _dispatch_layout_cache = None
    _combine_layout_cache = None

    def _ensure_layout_caches(self):
        if self._workspace_layout_cache is None:
            self._workspace_layout_cache = {}
            self._dispatch_layout_cache = {}
            self._combine_layout_cache = {}
            self._notify_layout_cache = {}

    def __init__(
        self,
        group: Optional[dist.ProcessGroup] = None,
        num_bytes: Optional[int] = None,
        num_cpu_bytes: int = 0,
        num_max_tokens_per_rank: int = 0,
        hidden: int = 0,
        num_topk: int = 0,
        use_fp8_dispatch: bool = False,
        deterministic: bool = False,
        allow_hybrid_mode: bool = True,
        allow_multiple_reduction: bool = True,
        prefer_overlap_with_compute: bool = True,
        sl_idx: int = 3,
        num_allocated_qps: int = 0,
        num_cpu_timeout_secs: int = 300,
        num_device_timeout_secs: int = 100,
        explicitly_destroy: bool = False,
        *,
        rank: Optional[int] = None,
        world_size: Optional[int] = None,
        bootstrap: str = "default",
        combine_only: bool = False,
        use_1g_huge_pages: bool = True,
        debug_collectives: bool = False,
        machine_type: str = "auto",
        rootinfo_path: Optional[str] = None,
    ):
        """Initialize MTE+URMA using a group or explicit rank/world_size.

        Explicit identities bootstrap SHMEM directly and only validate locally.
        bootstrap="mpi" uses MPI_COMM_WORLD under MPICH instead of Config Store.
        combine_only=True omits Dispatch metadata and its QP admission pairs;
        Dispatch and LL require combine_only=False. SDKs with peer-mask support
        use sparse channels; DEEPEP_SHMEM_DENSE_QPS=1 forces dense admission.
        All ranks must agree on configuration and collective call order.
        With an EP group, the first JIT HT dispatch per runtime checks preparation
        across ranks. AOT skips this check by default. Both modes check any
        pending cross-host routes before HT dispatch.
        debug_collectives=True checks every HT dispatch, Notify and Combine.
        Without a group, checks are local; the caller handles job-wide failure.
        num_bytes is the entire symmetric workspace, cleared at construction.
        The workspace uses 1 GiB pages by default; allocation failure does not fall back to smaller pages.
        Dispatch validates exactly 8 GiB when selecting LL; no extra allocation.
        """
        require_native("ElasticBuffer.__init__")
        if (
            num_cpu_bytes != 0
            or deterministic is not False
            or allow_hybrid_mode is not True
            or allow_multiple_reduction is not True
            or prefer_overlap_with_compute is not True
            or sl_idx != 3
            or type(num_allocated_qps) is not int
            or num_allocated_qps not in (0, 6)
            or num_device_timeout_secs != 100
        ):
            raise NotImplementedError("ElasticBuffer supports default options and num_allocated_qps=0/6")
        if type(use_fp8_dispatch) is not bool:
            raise TypeError("use_fp8_dispatch must be bool")
        if explicitly_destroy is not True:
            raise NotImplementedError("Runtime currently requires explicitly_destroy=True")
        integer("num_max_tokens_per_rank", num_max_tokens_per_rank, 0, 16384)
        integer("num_topk", num_topk, 0, 16)
        integer("hidden", hidden, 0, 7168)
        if hidden:
            validate_hidden(hidden, use_fp8_dispatch)
        if num_bytes is None:
            if not num_max_tokens_per_rank or not num_topk or not hidden:
                raise NotImplementedError("Pass num_bytes or provide token/topk bounds and hidden")
            num_bytes = self.get_buffer_size_hint(
                group,
                num_max_tokens_per_rank,
                hidden,
                num_topk,
                use_fp8_dispatch,
                world_size=world_size,
                machine_type="mesh_clos",
            )
        self.num_max_tokens_per_rank = num_max_tokens_per_rank
        self.hidden = hidden
        self.num_topk = num_topk
        self._handle_token = object()
        self._ensure_layout_caches()
        self._runtime = Runtime(
            group,
            num_bytes,
            num_cpu_timeout_secs,
            udma=True,
            rank=rank,
            world_size=world_size,
            bootstrap=bootstrap,
            combine_only=combine_only,
            use_1g_huge_pages=use_1g_huge_pages,
            debug_collectives=debug_collectives,
        )
        initialize_api_statistics()

    def __del__(self):
        warn_unclosed(self)

    def destroy(self) -> None:
        """Collectively release owned resources; successful repetition is safe."""
        require_native("ElasticBuffer.destroy")
        if self._notify_layout_cache is not None:
            self._notify_layout_cache.clear()
        if self._workspace_layout_cache is not None:
            self._workspace_layout_cache.clear()
        if self._dispatch_layout_cache is not None:
            self._dispatch_layout_cache.clear()
        if self._combine_layout_cache is not None:
            self._combine_layout_cache.clear()
        runtime_of(self).close()

    @staticmethod
    def get_buffer_size_hint(
        group: dist.ProcessGroup,
        num_max_tokens_per_rank: int,
        hidden: int,
        num_topk: int = 0,
        use_fp8_dispatch: bool = False,
        allow_hybrid_mode: bool = True,
        allow_multiple_reduction: bool = True,
        *,
        world_size: Optional[int] = None,
        machine_type: str = "auto",
        rootinfo_path: Optional[str] = None,
    ) -> int:
        """Two SHMEM arenas sized for 1024 experts and four times average rows.

        Heavier skew requires explicit num_bytes; dispatch checks actual counts
        before payload launch. Size hints include weights and optional FP8 scales; combine
        uses BF16 expert and gateway rows in the reserved second half. Both operators
        are included at every supported shape; actual allocation depends on the runtime.
        """
        require_native("ElasticBuffer.get_buffer_size_hint")
        validate_hidden(hidden, use_fp8_dispatch)
        if allow_hybrid_mode is not True or allow_multiple_reduction is not True:
            raise NotImplementedError("Dispatch sizing supports only default algorithm options")
        _, world = rank_and_world(group, 0 if group is None else None, world_size)
        return elastic_size_hint(
            world,
            num_max_tokens_per_rank,
            num_topk,
            1024,
            min(world, 4) * num_max_tokens_per_rank * num_topk,
            min(world, 4) * num_max_tokens_per_rank * num_topk,
            use_fp8_dispatch,
            hidden,
        )

    def barrier(
        self,
        use_comm_stream: bool = True,
        with_cpu_sync: bool = False,
        sequential: bool = True,
    ) -> None:
        """Run the explicitly selected host-synchronous sequential barrier."""
        require_native("ElasticBuffer.barrier")
        if type(use_comm_stream) is not bool or with_cpu_sync is not True or sequential is not True:
            raise NotImplementedError("Only the host-synchronous sequential barrier is implemented")
        runtime_of(self).barrier()

    @staticmethod
    def capture() -> EventHandle:
        """Capture a real event on the current framework stream."""
        require_native("ElasticBuffer.capture")
        from ...utils.event import EventHandle

        return EventHandle()

    def get_comm_stream(self) -> torch.Stream:
        """Return the live framework communication stream."""
        require_native("ElasticBuffer.get_comm_stream")
        runtime = runtime_of(self)
        runtime.ensure_alive()
        return runtime.stream

    def get_physical_domain_size(self) -> Tuple[int, int]:
        """Declare ElasticBuffer.get_physical_domain_size; execution is not implemented."""
        _unavailable("ElasticBuffer.get_physical_domain_size")

    def get_logical_domain_size(self) -> Tuple[int, int]:
        """Declare ElasticBuffer.get_logical_domain_size; execution is not implemented."""
        _unavailable("ElasticBuffer.get_logical_domain_size")

    def get_theoretical_num_compute_units(
        self,
        num_experts: int,
        num_topk: int,
        num_scaleout_topk: int = 0,
        scaleout_gbs: float = 0,
        scaleup_gbs: float = 0,
        compute_read_gbs: float = 200,
        compute_write_gbs: float = 50,
    ) -> int:
        """Declare ElasticBuffer.get_theoretical_num_compute_units; execution is not implemented."""
        _unavailable("ElasticBuffer.get_theoretical_num_compute_units")

    def get_theoretical_num_qps(self, num_compute_units: int) -> int:
        """Declare a reserved QP sizing query, not a generic DMA resource count."""
        _unavailable("ElasticBuffer.get_theoretical_num_qps")

    def _notify_low_latency(self, indices: torch.Tensor, num_experts: int) -> Optional[int]:
        """Return exact expanded rows using the existing EP group, or None."""
        runtime = runtime_of(self)
        if runtime.group is None:
            return None
        import torch
        import torch.distributed as dist

        if dist.get_rank(runtime.group) != runtime.rank or dist.get_world_size(runtime.group) != runtime.world_size:
            raise ValueError("LL count group must match the buffer EP rank order")
        backend = str(dist.get_backend(runtime.group))
        if backend not in ("hccl", "gloo"):
            raise NotImplementedError("LL counts require the existing HCCL or Gloo EP group")
        ids = indices.reshape(-1)
        valid = (ids >= 0) & (ids < num_experts)
        destinations = torch.where(valid, ids // (num_experts // runtime.world_size), 0)
        counts = torch.zeros(runtime.world_size, dtype=torch.int32, device=indices.device)
        counts.scatter_add_(0, destinations.to(torch.int64), valid.to(torch.int32))
        if backend == "gloo":
            counts = counts.cpu()
        dist.all_reduce(counts, op=dist.ReduceOp.SUM, group=runtime.group)
        return int(counts[runtime.rank].item())

    @staticmethod
    def _upload_low_latency(data: bytes, device: torch.device) -> torch.Tensor:
        """Upload immutable ABI bytes using allocator-owned pinned Host storage."""
        import torch

        source = torch.frombuffer(bytearray(data), dtype=torch.uint8)
        pinned = torch.empty(source.shape, dtype=torch.uint8, pin_memory=True)
        pinned.copy_(source)
        return pinned.to(device=device, non_blocking=True)

    def _low_latency_plan(self, x, topk_idx, topk_weights, num_experts, capacity):
        """Check only Host metadata before selecting LL; never read routes."""
        import torch

        runtime = runtime_of(self)
        hidden, scales = x if isinstance(x, tuple) and len(x) == 2 else (x, None)
        if not isinstance(hidden, torch.Tensor) or hidden.ndim != 2:
            return None
        b, h = hidden.shape
        if (
            type(capacity) is not int
            or not b <= capacity <= 256
            or runtime.world_size not in (16, 32, 64, 128, 256)
            or topk_weights is None
        ):
            return None
        if hidden.dtype not in (torch.bfloat16, torch.float16, torch.float8_e4m3fn):
            return None
        if not isinstance(topk_idx, torch.Tensor) or topk_idx.ndim != 2:
            return None
        k = topk_idx.shape[1]
        if type(num_experts) is not int or num_experts < runtime.world_size or num_experts % runtime.world_size:
            return None
        if (self.hidden and h != self.hidden) or (self.num_topk and k != self.num_topk):
            return None
        if hidden.dtype == torch.float8_e4m3fn:
            if (
                not isinstance(scales, torch.Tensor)
                or scales.dtype not in (torch.int32, torch.float32)
                or tuple(scales.shape) != (b, (h + 127) // 128)
            ):
                return None
        elif scales is not None:
            return None
        for value, dtype, shape in (
            (hidden, hidden.dtype, (b, h)),
            (topk_idx, torch.int64, (b, k)),
            (topk_weights, torch.float32, (b, k)),
        ):
            if (
                not isinstance(value, torch.Tensor)
                or value.dtype != dtype
                or tuple(value.shape) != shape
                or not value.is_contiguous()
            ):
                return None
        if scales is not None and not scales.is_contiguous():
            return None
        return require_native("ElasticBuffer.dispatch").low_latency_layout(
            runtime.world_size, b, h, k, num_experts, str(hidden.dtype).removeprefix("torch.")
        )

    def _dispatch_low_latency(
        self, x, topk_idx, topk_weights, num_experts, capacity, do_handle_copy, do_cpu_sync, plan
    ):
        import torch
        from ...utils.event import EventHandle, EventOverlap

        runtime = runtime_of(self)
        native, npu = require_native("ElasticBuffer.dispatch"), npu_api()
        hidden, scales = x if isinstance(x, tuple) else (x, None)
        b, h = hidden.shape
        k = topk_idx.shape[1]
        dtype = str(hidden.dtype).removeprefix("torch.")
        with runtime.notify_lock:
            if runtime.notify_failed:
                raise RuntimeError("A previous communication launch failed; restart the distributed job")
            first = runtime.low_latency_comm_args is None
            preload = first and dispatch_jit_enabled(native) and not getattr(native, "shmem_dynamic_meta", False)
            prepare_table = first and runtime.cross_host
            error, pending = None, None
            try:
                # The address table is cached, but each call can supply new tensors.
                device = runtime.stream.device
                for value in (hidden, topk_idx, topk_weights, scales):
                    if value is not None and value.device != device:
                        raise ValueError(f"LL Dispatch inputs must be on the buffer NPU ({device}), got {value.device}")
                if preload:
                    from ..._jit import preload_mesh

                    preload_mesh(native, low_latency=True)
                if prepare_table:
                    # Each rank builds its own MTE address table and queues the upload.
                    # Cache it only after all ranks report success. The addresses stay local.
                    with npu.stream(runtime.stream):
                        table = native.low_latency_comm_args(runtime.native)
                        pending = self._upload_low_latency(table, device)
            except Exception as exc:
                error = exc
            if preload or prepare_table:
                _collective_check(runtime, error, [], "Dispatch", phase=2, force=True)
            elif error is not None:
                raise error
            if pending is not None:
                runtime.low_latency_comm_args = pending
            producer = EventHandle()
            with npu.stream(runtime.stream):
                producer.current_stream_wait()
                indices = topk_idx.clone() if do_handle_copy else topk_idx
                for value in (hidden, topk_idx, indices, topk_weights, scales):
                    if value is not None:
                        value.record_stream(runtime.stream)
                # Every allocation is kept alive on error after the first collective.
                retained = (hidden, indices, topk_weights) + (() if scales is None else (scales,))
                runtime.notify_inflight = retained
                try:
                    rows = self._notify_low_latency(indices, num_experts) if do_cpu_sync is not False else None
                    c = plan["capacity_rows"]
                    output_rows = (
                        runtime.world_size * capacity * min(k, num_experts // runtime.world_size) if rows is None else c
                    )
                    if runtime.low_latency_comm_args is None:
                        runtime.low_latency_comm_args = self._upload_low_latency(
                            native.low_latency_comm_args(runtime.native), hidden.device
                        )
                    tensors = {
                        "input": hidden,
                        "indices": indices.to(torch.int32),
                        "weights": topk_weights,
                        "scales": scales,
                        "output": torch.empty((output_rows, h), dtype=hidden.dtype, device=hidden.device),
                        "output_scales": torch.empty(
                            (output_rows, (h + 127) // 128), dtype=scales.dtype, device=hidden.device
                        )
                        if scales is not None
                        else None,
                        "expert_recv_counts": torch.empty(
                            (num_experts // runtime.world_size,), dtype=torch.int64, device=hidden.device
                        ),
                        "send_counts": torch.empty((num_experts,), dtype=torch.int32, device=hidden.device),
                        "token_type": torch.empty((c,), dtype=torch.int32, device=hidden.device),
                        "destination_index": torch.empty((c, 3), dtype=torch.int32, device=hidden.device),
                        "relay_read_index": torch.empty((c, k, 2), dtype=torch.int32, device=hidden.device),
                        "source_mask": torch.empty((b,), dtype=torch.int32, device=hidden.device),
                        "source_weights": torch.empty((b, k), dtype=torch.float32, device=hidden.device),
                        "comm_args": runtime.low_latency_comm_args,
                        "tiling": self._upload_low_latency(
                            native.low_latency_dispatch_tiling(
                                runtime.world_size, b, h, k, num_experts, dtype, capacity
                            ),
                            hidden.device,
                        ),
                    }
                    retained += tuple(value for value in tensors.values() if value is not None)
                    runtime.notify_inflight = retained
                    for value in retained:
                        value.record_stream(runtime.stream)
                    record_native(
                        "low_latency_dispatch",
                        native.dispatch_low_latency,
                        runtime.native,
                        tensors,
                        b,
                        h,
                        k,
                        num_experts,
                        output_rows,
                        dtype,
                        runtime.stream.npu_stream,
                    )
                    result = EPHandle(
                        True,
                        num_experts,
                        1,
                        capacity,
                        0,
                        indices,
                        runtime.world_size * capacity if rows is None else None,
                        output_rows if rows is None else rows,
                        [] if rows is None else None,
                        None,
                        None,
                        None,
                        None,
                        None,
                        None,
                        None,
                        is_low_latency=True,
                    )
                    result.token_type = tensors["token_type"]
                    result.destination_index = tensors["destination_index"]
                    result.relay_read_index = tensors["relay_read_index"]
                    result.source_mask = tensors["source_mask"]
                    result.source_weights = tensors["source_weights"]
                    result.send_counts = tensors["send_counts"]
                    # Expert counts remain kernel scratch; handle count tensors stay None.
                    result.metadata_only = False
                    result._buffer_token = self._handle_token
                    result.rank, result.world_size = runtime.rank, runtime.world_size
                    result.num_tokens, result.num_topk, result.hidden = b, k, h
                    out, out_scales = tensors["output"], tensors["output_scales"]
                    if rows is not None:
                        out = out.narrow(0, 0, rows)
                        if out_scales is not None:
                            out_scales = out_scales.narrow(0, 0, rows)
                    event = EventOverlap._from_resources(EventHandle(), retained)
                except Exception:
                    runtime.notify_failed = True
                    raise
            event.current_stream_wait(release_handle=True)
            runtime.notify_inflight = None
            return (out, out_scales) if scales is not None else out, None, None, result, event

    def _combine_low_latency(
        self,
        x,
        handle,
        topk_weights,
        bias,
        num_compute_units,
        num_qps,
        previous_event,
        previous_event_before_epilogue,
        async_with_compute_stream,
        allocate_on_comm_stream,
    ):
        import torch
        from ...utils.event import EventHandle, EventOverlap

        runtime = runtime_of(self)
        runtime.ensure_alive()
        if handle._buffer_token is not self._handle_token or handle.metadata_only:
            raise ValueError("LL handle must come from this buffer's payload dispatch")
        if topk_weights is not None or bias is not None:
            raise NotImplementedError("LL combine takes its weights from the handle and does not support bias")
        if (
            type(num_compute_units) is not int
            or num_compute_units != 0
            or type(num_qps) is not int
            or num_qps != 0
            or previous_event is not None
            or previous_event_before_epilogue is not None
            or async_with_compute_stream is not False
            or allocate_on_comm_stream is not False
        ):
            raise NotImplementedError("LL combine supports default scheduling and stream options only")
        if (
            not isinstance(x, torch.Tensor)
            or x.dtype not in (torch.bfloat16, torch.float16)
            or tuple(x.shape) != (handle.num_expanded_tokens, handle.hidden)
            or not x.is_contiguous()
        ):
            raise ValueError("LL combine requires contiguous BF16/FP16 expert output matching its handle")
        native, npu = require_native("ElasticBuffer.combine"), npu_api()
        b, k, h, e = handle.num_tokens, handle.num_topk, handle.hidden, handle.num_experts
        dtype = str(x.dtype).removeprefix("torch.")
        tiling = native.low_latency_combine_tiling(
            runtime.world_size, b, h, k, e, dtype, handle.num_max_tokens_per_rank
        )
        with runtime.notify_lock:
            if runtime.notify_failed:
                raise RuntimeError("A previous communication launch failed; restart the distributed job")
            producer = EventHandle()
            with npu.stream(runtime.stream):
                producer.current_stream_wait()
                # The LL kernel reads selected valid rows, each with exactly 2H
                # bytes. Expert storage need not cover logical capacity C_B.
                tensors = {
                    "input": x,
                    "output": torch.empty((b, h), dtype=x.dtype, device=x.device),
                    "destination_index": handle.destination_index,
                    "send_counts": handle.send_counts,
                    "source_weights": handle.source_weights,
                    "token_type": handle.token_type,
                    "relay_read_index": handle.relay_read_index,
                    "source_mask": handle.source_mask,
                    "comm_args": runtime.low_latency_comm_args,
                    "tiling": self._upload_low_latency(tiling, x.device),
                }
                retained = tuple(tensors.values())
                for value in retained:
                    if not isinstance(value, torch.Tensor):
                        raise ValueError("LL handle is missing a required tensor")
                    value.record_stream(runtime.stream)
                runtime.notify_inflight = retained
                try:
                    record_native(
                        "low_latency_combine",
                        native.combine_low_latency,
                        runtime.native,
                        tensors,
                        b,
                        h,
                        k,
                        e,
                        dtype,
                        runtime.stream.npu_stream,
                    )
                    event = EventOverlap._from_resources(EventHandle(), retained)
                except Exception:
                    runtime.notify_failed = True
                    raise
            event.current_stream_wait(release_handle=True)
            runtime.notify_inflight = None
            return tensors["output"], None, event

    def dispatch(
        self,
        x: Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]],
        topk_idx: Optional[torch.Tensor] = None,
        topk_weights: Optional[torch.Tensor] = None,
        cumulative_local_expert_recv_stats: Optional[torch.Tensor] = None,
        num_experts: Optional[int] = None,
        num_max_tokens_per_rank: Optional[int] = None,
        expert_alignment: Optional[int] = None,
        num_compute_units: int = 0,
        num_qps: int = 0,
        previous_event: Optional[EventHandle] = None,
        previous_event_before_epilogue: Optional[EventHandle] = None,
        async_with_compute_stream: bool = False,
        allocate_on_comm_stream: bool = False,
        handle: Optional[EPHandle] = None,
        do_handle_copy: bool = True,
        do_cpu_sync: Optional[bool] = None,
        do_expand: Optional[bool] = None,
        do_zero_padding: bool = False,
        use_aligned_col_major_sf: bool = False,
    ) -> Tuple[
        Optional[Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]],
        Optional[torch.Tensor],
        Optional[torch.Tensor],
        EPHandle,
        EventOverlap,
    ]:
        """Return (expanded_x, None, expanded_weights, handle, event).

        Supports H <= 7168: BF16 (H divisible by 16) or FP8 E4M3FN (H divisible by 128,
        with FP32 [T,H/128] scales),
        Fresh calls with resolved num_max_tokens_per_rank <= 256 prefer LL;
        unsupported LL options use HT only before payload launch. HT supports
        fresh/cached expanded routing with expert_alignment=1, num_qps=0/2,
        and num_compute_units hints 0/32 for BF16 or 0/64 for FP8. These hints
        do not change the fixed 64-block HT launch. JIT preparation rejects
        devices with fewer than 64 available AIVs before Notify.
        HT does not insert collective entry/exit barrier kernels. Its returned
        event follows incoming completion checks and local output stores;
        consumers on another stream must wait on it. Ranks must invoke calls
        in the same order. Fresh control storage still requires collective
        initialization before its first use.
        Fresh HT dispatch requires do_cpu_sync=None/True to read receive counts.
        Cached HT dispatch also accepts False and reuses the handle's counts.
        With an EP group, first JIT use checks readiness before Notify (fresh only)
        and before payload launch. Cross-host route checks apply to both builds.
        Control-layout changes may still require host synchronization.
        LL returns no expanded weights: its combine applies the saved weights
        internally, so expert output must not be preweighted. On a fixed-address
        SDK, JIT builds prepare the device entry on first LL use. Both builds
        check cross-host address tables before payload launch. With CPU sync
        and an existing EP group LL returns exact R rows; otherwise it returns
        P*M*min(K,E/P) capacity rows. Default M resolution is unchanged.
        """
        import torch

        EventHandle, EventOverlap = _EventHandle, _EventOverlap
        self._ensure_layout_caches()
        runtime = runtime_of(self)
        native, npu = require_native("ElasticBuffer.dispatch"), npu_api()
        if runtime.closed or npu.current_device() != runtime.device:
            runtime.ensure_alive()
        if getattr(runtime, "combine_only", False):
            raise ValueError("Dispatch requires combine_only=False when constructing ElasticBuffer")
        fresh = handle is None
        if fresh:
            hidden = x[0] if isinstance(x, tuple) and len(x) == 2 else x
            if isinstance(hidden, torch.Tensor) and hidden.ndim == 2:
                capacity = (
                    (self.num_max_tokens_per_rank or hidden.shape[0])
                    if num_max_tokens_per_rank is None
                    else num_max_tokens_per_rank
                )
                within_bound = type(capacity) is int and (
                    not self.num_max_tokens_per_rank or capacity <= self.num_max_tokens_per_rank
                )
                ll_options = (
                    within_bound
                    and type(do_handle_copy) is bool
                    and (do_cpu_sync is None or type(do_cpu_sync) is bool)
                    and (do_expand is None or do_expand is True)
                    and (expert_alignment is None or type(expert_alignment) is int and expert_alignment == 1)
                    and type(num_compute_units) is int
                    and num_compute_units == 0
                    and type(num_qps) is int
                    and num_qps == 0
                    and cumulative_local_expert_recv_stats is None
                    and previous_event is None
                    and previous_event_before_epilogue is None
                    and async_with_compute_stream is False
                    and allocate_on_comm_stream is False
                    and do_zero_padding is False
                    and use_aligned_col_major_sf is False
                )
                plan = self._low_latency_plan(x, topk_idx, topk_weights, num_experts, capacity) if ll_options else None
                if plan is not None:
                    if runtime.capacity != 8 << 30:
                        raise ValueError(
                            "LL dispatch requires Buffer(num_bytes=8589934592), exactly 8 GiB; "
                            f"got {runtime.capacity} bytes for EP{runtime.world_size}"
                        )
                    return self._dispatch_low_latency(
                        x, topk_idx, topk_weights, num_experts, capacity, do_handle_copy, do_cpu_sync, plan
                    )
        with runtime.notify_lock:
            _check_ht_routes(runtime)
            try:
                # First use is per Runtime, independent of a rank's local compiler cache.
                prepared = runtime.ht_dispatch_program
                first_ht = prepared is None and dispatch_jit_enabled(native)
                if issubclass(type(handle), EPHandle) and handle.is_low_latency:
                    raise NotImplementedError("Cached dispatch is not supported for LL handles")
                if runtime.notify_failed:
                    raise RuntimeError("A previous communication launch failed; restart the distributed job")
                for name, value in (
                    ("async_with_compute_stream", async_with_compute_stream),
                    ("allocate_on_comm_stream", allocate_on_comm_stream),
                    ("do_handle_copy", do_handle_copy),
                    ("do_zero_padding", do_zero_padding),
                    ("use_aligned_col_major_sf", use_aligned_col_major_sf),
                ):
                    if type(value) is not bool:
                        raise TypeError(f"{name} must be bool")
                if do_expand is not None and do_expand is not True:
                    raise NotImplementedError("Dispatch supports only the expanded expert layout")
                if do_cpu_sync is not None and type(do_cpu_sync) is not bool:
                    raise TypeError("do_cpu_sync must be bool or None")
                if handle is None and do_cpu_sync is False:
                    raise NotImplementedError("Fresh notify requires do_cpu_sync=None/True")
                if expert_alignment is not None and (type(expert_alignment) is not int or expert_alignment != 1):
                    raise NotImplementedError("Dispatch supports expert_alignment=1")
                if (
                    cumulative_local_expert_recv_stats is not None
                    or previous_event_before_epilogue is not None
                    or allocate_on_comm_stream
                    or do_zero_padding
                    or use_aligned_col_major_sf
                ):
                    raise NotImplementedError(
                        "Stats, epilogue events, padding and alternate allocation/scale layouts are unavailable"
                    )
                if previous_event is not None and (
                    not isinstance(previous_event, EventHandle) or previous_event._device != runtime.device
                ):
                    raise ValueError("previous_event must belong to the buffer NPU")
                fp8 = isinstance(x, tuple)
                if fp8 and len(x) != 2:
                    raise ValueError("FP8 input must be (hidden, scales)")
                hidden, scales = x if fp8 else (x, None)

                def check_tensor(value, dtype, shape=None):
                    return (
                        isinstance(value, torch.Tensor)
                        and value.dtype == dtype
                        and value.device.type == "npu"
                        and value.device.index == runtime.device
                        and value.is_contiguous()
                        and not value.requires_grad
                        and (shape is None or tuple(value.shape) == tuple(shape))
                    )

                if not check_tensor(hidden, torch.float8_e4m3fn if fp8 else torch.bfloat16) or hidden.ndim != 2:
                    raise ValueError(
                        "x must be contiguous BF16, or (FP8 E4M3FN, FP32 scales), on the buffer NPU without grad"
                    )
                tokens, width = hidden.shape
                validate_hidden(width, fp8)
                if self.hidden and width != self.hidden:
                    raise ValueError("hidden differs from buffer configuration")
                if fp8 and not check_tensor(scales, torch.float32, (tokens, width // 128)):
                    raise ValueError("FP8 scales must be contiguous FP32 [T,H/128] on the buffer NPU without grad")
                if type(num_compute_units) is not int or num_compute_units not in (0, 64 if fp8 else 32):
                    raise ValueError("num_compute_units must be 0/32 for BF16 or 0/64 for FP8")
                if type(num_qps) is not int or num_qps not in (0, 2):
                    raise ValueError("Primary dispatch uses two QPs per peer; num_qps=0/2")
                if handle is not None:
                    if (
                        not issubclass(type(handle), EPHandle)
                        or handle._buffer_token is not self._handle_token
                        or handle.metadata_only
                        or handle.metadata_version != 7
                    ):
                        raise ValueError("Cached handle must come from this buffer's successful payload dispatch")
                    if topk_idx is not None:
                        raise ValueError("Cached dispatch inherits routing; omit topk_idx")
                    if num_experts is not None and num_experts != handle.num_experts:
                        raise ValueError("num_experts differs from cached routing")
                    if handle._fast_routing_sig is not None:
                        _verify_fast_routing(torch, handle, False)
                    else:
                        for name, version in handle._routing_versions.items():
                            tensor = getattr(handle, name)
                            if torch.is_inference(tensor) or (tensor.data_ptr(), tensor._version) != version:
                                raise ValueError(f"Cached routing was modified: {name}")
                    num_experts, topk = handle.num_experts, handle.num_topk
                    if tokens != handle.num_tokens:
                        raise ValueError("Cached dispatch requires the original token count")
                    if width != handle.hidden:
                        raise ValueError("Cached dispatch requires the original hidden size")
                else:
                    if not check_tensor(topk_idx, torch.int64) or topk_idx.ndim != 2 or topk_idx.shape[0] != tokens:
                        raise ValueError("topk_idx must be contiguous int64 [T,K] on the buffer NPU")
                    topk = topk_idx.shape[1]
                _wkey = (runtime.world_size, tokens, topk, num_experts)
                if _wkey not in self._workspace_layout_cache:
                    workspace_layout(*_wkey)
                    _cache_put(self._workspace_layout_cache, _wkey, True)
                bound = self.num_max_tokens_per_rank
                num_max_tokens_per_rank = (
                    (bound or tokens) if num_max_tokens_per_rank is None else num_max_tokens_per_rank
                )
                integer("num_max_tokens_per_rank", num_max_tokens_per_rank, tokens, 16384)
                if bound and num_max_tokens_per_rank > bound:
                    raise ValueError("Input/capacity exceeds the buffer token bound")
                if self.num_topk and self.num_topk != topk:
                    raise ValueError("topk differs from buffer configuration")
                if topk_weights is not None and not check_tensor(topk_weights, torch.float32, (tokens, topk)):
                    raise ValueError("topk_weights must be contiguous FP32 [T,K] on the buffer NPU without grad")
                if not fresh:  # Fresh routes check the mapping in _notify.
                    native.notify_check_mapping(runtime.native)
                signature = []
                check_dispatch = runtime.group is not None and (first_ht or runtime.debug_collectives)
                if check_dispatch:
                    signature = [
                        tokens,
                        topk,
                        num_experts,
                        width,
                        num_max_tokens_per_rank,
                        int(fp8),
                        int(topk_weights is not None),
                        int(not fresh),
                        runtime.world_size,
                    ]
                if first_ht:
                    from ..._jit import prepare

                    # Check AIV capacity before Notify. The program uses runtime tiling.
                    with npu.stream(runtime.stream):
                        prepared = prepare(native, runtime.world_size)
            except Exception as exc:
                _collective_check(runtime, exc, [], "Dispatch", force=first_ht)
                raise

            # Only a collective Dispatch preflight needs Notify to report errors to peers.
            if fresh:
                _, _, _, handle, _ = self._notify(
                    hidden,
                    topk_idx,
                    topk_weights,
                    None,
                    num_experts,
                    num_max_tokens_per_rank,
                    1,
                    0,
                    0,
                    previous_event,
                    None,
                    True,
                    False,
                    None,
                    do_handle_copy,
                    True,
                    True,
                    False,
                    False,
                    dispatch_signature=signature if check_dispatch else None,
                    _need_event=False,
                )
            diagnostics = getattr(self, "_dispatch_diagnostics", None)
            _dptrs = handle._dispatch_ptrs
            _slab = handle._slab_owner
            if (
                not first_ht
                and diagnostics is None
                and not runtime.debug_collectives
                and _slab is not None
                and _dptrs is not None
                and _dptrs[3] != 0
                and hasattr(native, "dispatch_fast")
            ):
                rows, local_rows = handle.address_stride, handle.num_expanded_tokens
                layout_key = (runtime.world_size, tokens, topk, num_experts, rows, fp8, topk_weights is not None, width)
                layout = self._dispatch_layout_cache.get(layout_key)
                if layout is None:
                    layout = dispatch_layout(*layout_key)
                    native_layout = native.dispatch_layout(runtime.rank, *layout_key)
                    if native_layout.get("aggregate_protocol") != layout["aggregate_protocol"] or any(
                        layout[key] != value for key, value in native_layout.items()
                    ):
                        raise RuntimeError("Python/native dispatch layouts differ; rebuild the installed package")
                    _cache_put(self._dispatch_layout_cache, layout_key, layout)
                if layout["workspace_bytes"] > runtime.capacity // 2:
                    raise ValueError(
                        f"Dispatch needs at least {2 * layout['num_bytes']} SHMEM bytes per rank for the actual receive counts"
                    )
                if not fresh:
                    if previous_event is not None:
                        previous_event.current_stream_wait()
                    producer = EventHandle()
                _comm_stream = runtime.stream
                with npu.stream(_comm_stream):
                    if not fresh:
                        producer.current_stream_wait()
                    out = _payload_empty((local_rows, width), dtype=hidden.dtype, device=hidden.device, torch_mod=torch)
                    out_weights = (
                        torch.empty((local_rows,), dtype=torch.float32, device=hidden.device)
                        if topk_weights is not None
                        else None
                    )
                    out_scales = (
                        _payload_empty((local_rows, width // 128), dtype=torch.float32, device=hidden.device, torch_mod=torch)
                        if fp8
                        else None
                    )
                    _idx_outside = handle._topk_outside
                    _ret_list = [hidden, out, _slab]
                    if _idx_outside is not None:
                        _ret_list.append(_idx_outside)
                    if topk_weights is not None:
                        _ret_list.append(topk_weights)
                        _ret_list.append(out_weights)
                    if scales is not None:
                        _ret_list.append(scales)
                        _ret_list.append(out_scales)
                    for _t in _ret_list:
                        _t.record_stream(_comm_stream)
                    retained = tuple(_ret_list)
                    runtime.notify_inflight = retained
                    try:
                        _stats = _api_stats._STATISTICS
                        if _stats is not None and _stats.enabled:
                            record_native(
                                "internode_dispatch",
                                native.dispatch_fast,
                                runtime.native,
                                hidden.data_ptr(),
                                out.data_ptr(),
                                _dptrs[0],
                                _dptrs[1],
                                _dptrs[2],
                                topk_weights is not None,
                                topk_weights.data_ptr() if topk_weights is not None else 0,
                                out_weights.data_ptr() if out_weights is not None else 0,
                                scales.data_ptr() if scales is not None else 0,
                                out_scales.data_ptr() if out_scales is not None else 0,
                                _dptrs[3],
                                1 if handle._rank_return_plan else 8,
                                tokens,
                                topk,
                                num_experts,
                                rows,
                                local_rows,
                                width,
                                fp8,
                                _comm_stream.npu_stream,
                                prepared,
                            )
                        else:
                            native.dispatch_fast(
                                runtime.native,
                                hidden.data_ptr(),
                                out.data_ptr(),
                                _dptrs[0],
                                _dptrs[1],
                                _dptrs[2],
                                topk_weights is not None,
                                topk_weights.data_ptr() if topk_weights is not None else 0,
                                out_weights.data_ptr() if out_weights is not None else 0,
                                scales.data_ptr() if scales is not None else 0,
                                out_scales.data_ptr() if out_scales is not None else 0,
                                _dptrs[3],
                                1 if handle._rank_return_plan else 8,
                                tokens,
                                topk,
                                num_experts,
                                rows,
                                local_rows,
                                width,
                                fp8,
                                _comm_stream.npu_stream,
                                prepared,
                            )
                        handle.metadata_only = False
                        handle.num_compute_units = 64 if fp8 else 32
                        event = EventOverlap._from_resources(EventHandle(), retained, producer_tensors=())
                    except Exception:
                        runtime.notify_failed = True
                        raise
                if not async_with_compute_stream:
                    event.current_stream_wait(release_handle=True)
                runtime.notify_inflight = None
                return (out, out_scales) if fp8 else out, None, out_weights, handle, event
            error, tensors = None, {}
            try:
                rows, local_rows = handle.address_stride, handle.num_expanded_tokens
                layout_key = (runtime.world_size, tokens, topk, num_experts, rows, fp8, topk_weights is not None, width)
                layout = self._dispatch_layout_cache.get(layout_key)
                if layout is None:
                    layout = dispatch_layout(*layout_key)
                    native_layout = native.dispatch_layout(runtime.rank, *layout_key)
                    if native_layout.get("aggregate_protocol") != layout["aggregate_protocol"] or any(
                        layout[key] != value for key, value in native_layout.items()
                    ):
                        raise RuntimeError("Python/native dispatch layouts differ; rebuild the installed package")
                    _cache_put(self._dispatch_layout_cache, layout_key, layout)
                if layout["workspace_bytes"] > runtime.capacity // 2:
                    raise ValueError(
                        f"Dispatch needs at least {2 * layout['num_bytes']} SHMEM bytes per rank for the actual receive counts"
                    )
                if not fresh:
                    if previous_event is not None:
                        previous_event.current_stream_wait()
                    producer = EventHandle()
                with npu.stream(runtime.stream):
                    if not fresh:
                        producer.current_stream_wait()
                    with torch.inference_mode(False), torch.no_grad():
                        if getattr(handle, "dispatch_dst", None) is None:
                            # Preserve Notify's original stride/sentinel ABI for Combine.
                            raw = handle.dst.to(torch.int64)
                            flat = torch.where(raw == -(1 << 63), 0, torch.where(raw < 0, ~raw, raw))
                            encoded = flat // rows * layout["address_stride"] + flat % rows
                            encoded = torch.where(raw < 0, ~encoded, encoded)
                            handle.dispatch_dst = torch.where(raw == -(1 << 63), raw, encoded)
                    out = _payload_empty((local_rows, width), dtype=hidden.dtype, device=hidden.device, torch_mod=torch)
                    out_weights = (
                        torch.empty((local_rows,), dtype=torch.float32, device=hidden.device)
                        if topk_weights is not None
                        else None
                    )
                    out_scales = (
                        _payload_empty((local_rows, width // 128), dtype=torch.float32, device=hidden.device, torch_mod=torch)
                        if fp8
                        else None
                    )
                    peer_plan = getattr(handle, "_peer_plan", None)
                    if runtime.native.peer_table and peer_plan is None:
                        raise ValueError("Dispatch requires the peer table generated by Notify; recreate the handle")
                    tensors = dict(
                        plan=peer_plan,
                        dedup_group_size=1 if getattr(handle, "_rank_return_plan", False) else 8,
                        input=hidden,
                        output=out,
                        dst=handle.dispatch_dst,
                        forward_list=handle.forward_list,
                        forward_counts=handle.forward_counts,
                        weights=topk_weights,
                        output_weights=out_weights,
                        scales=scales,
                        output_scales=out_scales,
                    )
                    if prepared is not None:
                        tensors["jit_prepared"] = prepared
                    # Private benchmark hook; ordinary API calls do not allocate
                    # profile buffers or create device timing events.
                    launch_flags = 0
                    if diagnostics is not None:
                        tensors["benchmark_barriers"] = diagnostics.get("benchmark_barriers", False)
                        tensors["benchmark_entry_barrier"] = diagnostics.get("benchmark_entry_barrier", False)
                        tensors["profile"] = diagnostics.get("profile")
                        tensors["weight_profile"] = diagnostics.get("weight_profile")
                        tensors["rotation_wqes"] = diagnostics.get("rotation_wqes", 4)
                        tensors["detail_profile"] = diagnostics.get("detail_profile")
                        tensors["detail_mode"] = diagnostics.get("detail_mode", 0)
                        # Match native dispatch: an exit barrier also implies an entry barrier.
                        exit_barrier = bool(tensors["benchmark_barriers"])
                        entry_barrier = exit_barrier or bool(tensors["benchmark_entry_barrier"])
                        launch_flags = int(tensors["profile"] is not None) | (entry_barrier << 1) | (exit_barrier << 2)
                    if signature:
                        signature += [
                            rows,
                            int(runtime.native.peer_table),
                            int(peer_plan is not None),
                            launch_flags,
                            tensors["dedup_group_size"],
                        ]
                    if _slab is not None:
                        _rec_list = [hidden, out, _slab]
                        if handle.topk_idx.data_ptr() < _slab.data_ptr() or handle.topk_idx.data_ptr() >= _slab.data_ptr() + _slab.nbytes:
                            _rec_list.append(handle.topk_idx)
                        if topk_weights is not None:
                            _rec_list.append(topk_weights)
                            _rec_list.append(out_weights)
                        if scales is not None:
                            _rec_list.append(scales)
                            _rec_list.append(out_scales)
                        if diagnostics is not None:
                            for _diag_key in ("profile", "weight_profile", "detail_profile"):
                                _diag_t = tensors.get(_diag_key)
                                if torch.is_tensor(_diag_t):
                                    _rec_list.append(_diag_t)
                        for _t in _rec_list:
                            _t.record_stream(runtime.stream)
                        retained = tuple(_rec_list)
                    else:
                        _retained_tensors = tuple(value for value in tensors.values() if torch.is_tensor(value)) + (
                            handle.topk_idx,
                            *(getattr(handle, name) for name in _PERSISTENT),
                        )
                        retained = _retained_tensors
                        for tensor in _retained_tensors:
                            tensor.record_stream(runtime.stream)
                    routing_versions = None if handle._fast_routing_sig is not None else {
                        name: (getattr(handle, name).data_ptr(), getattr(handle, name)._version)
                        for name in (
                            "topk_idx",
                            "dispatch_dst",
                            *_PERSISTENT,
                            *(("_peer_plan",) if peer_plan is not None else ()),
                        )
                    }
                    if runtime.debug_collectives and not handle._routing_versions and handle._fast_routing_sig is None:
                        runtime.stream.synchronize()
            except Exception as exc:
                error = exc
            _collective_check(runtime, error, signature, "Dispatch", phase=int(fresh), force=first_ht)
            if first_ht:
                # Publish only after all ranks have passed preparation, so a retry stays collective.
                runtime.ht_dispatch_program = prepared
            runtime.notify_inflight = retained
            try:
                with npu.stream(runtime.stream):
                    if diagnostics is not None:
                        tensors["kernel_timing"] = diagnostics.get("kernel_timing", True)
                    device_times = record_native(
                        "internode_dispatch",
                        native.dispatch,
                        runtime.native,
                        tensors,
                        tokens,
                        topk,
                        num_experts,
                        rows,
                        local_rows,
                        fp8,
                        runtime.stream.npu_stream,
                    )
                    if diagnostics is not None:
                        diagnostics["device_ms"] = device_times
                        diagnostics["device_phase_names"] = ("entry_barrier", "kernel", "exit_barrier", "device_total")
                    handle.metadata_only = False
                    handle.num_compute_units = 64 if fp8 else 32
                    if routing_versions is not None:
                        handle._routing_versions = routing_versions
                    event = EventOverlap._from_resources(EventHandle(), retained)
                if not async_with_compute_stream:
                    event.current_stream_wait(release_handle=True)
                runtime.notify_inflight = None
                return (out, out_scales) if fp8 else out, None, out_weights, handle, event
            except Exception:
                runtime.notify_failed = True
                raise

    def combine(
        self,
        x: torch.Tensor,
        handle: EPHandle,
        topk_weights: Optional[torch.Tensor] = None,
        bias: Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]] = None,
        num_compute_units: int = 0,
        num_qps: int = 0,
        previous_event: EventHandle = None,
        previous_event_before_epilogue: Optional[EventHandle] = None,
        async_with_compute_stream: bool = False,
        allocate_on_comm_stream: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], EventOverlap]:
        """Combine expert rows using the backend recorded by the dispatch handle.

        LL applies handle.source_weights internally to unweighted BF16/FP16
        expert results. HT sums BF16 expert results without implicit weighting.
        Both return (output, None, event) and keep the handle reusable. No
        backend fallback is performed by combine.
        """
        import torch

        EventHandle, EventOverlap = _EventHandle, _EventOverlap

        if issubclass(type(handle), EPHandle) and handle.is_low_latency:
            return self._combine_low_latency(
                x,
                handle,
                topk_weights,
                bias,
                num_compute_units,
                num_qps,
                previous_event,
                previous_event_before_epilogue,
                async_with_compute_stream,
                allocate_on_comm_stream,
            )
        self._ensure_layout_caches()
        runtime = runtime_of(self)
        native, npu = require_native("ElasticBuffer.combine"), npu_api()
        if runtime.closed or npu.current_device() != runtime.device:
            runtime.ensure_alive()
        with runtime.notify_lock:
            error, signature, retained = None, [], ()
            try:
                if runtime.notify_failed:
                    raise RuntimeError("A previous communication launch failed; restart the distributed job")
                if type(async_with_compute_stream) is not bool or type(allocate_on_comm_stream) is not bool:
                    raise TypeError("Stream options must be bool")
                if bias is not None:
                    raise NotImplementedError("Combine currently supports bias=None")
                if previous_event_before_epilogue is not None or allocate_on_comm_stream:
                    raise NotImplementedError("Epilogue events and allocate_on_comm_stream are unavailable")
                if type(num_compute_units) is not int or num_compute_units not in (0, 64):
                    raise ValueError("Combine uses 64 AIVs; num_compute_units=0/64")
                if type(num_qps) is not int or num_qps not in (0, 2):
                    raise ValueError("Combine uses two QPs per cross sender; num_qps=0/2")
                if previous_event is not None and (
                    not isinstance(previous_event, EventHandle) or previous_event._device != runtime.device
                ):
                    raise ValueError("previous_event must belong to the buffer NPU")
                if (
                    not issubclass(type(handle), EPHandle)
                    or handle._buffer_token is not self._handle_token
                    or handle.metadata_only
                    or handle.metadata_version != 7
                ):
                    raise ValueError("Combine needs this buffer's successful expanded payload dispatch handle")
                if not handle.do_expand or handle.expert_alignment != 1:
                    raise ValueError("Combine supports expanded layout without padding")
                if handle.rank != runtime.rank or handle.world_size != runtime.world_size:
                    raise ValueError("Handle topology differs from the buffer")
                if handle._fast_routing_sig is not None:
                    _verify_fast_routing(torch, handle, True)
                else:
                    for name, version in handle._routing_versions.items():
                        tensor = getattr(handle, name)
                        if torch.is_inference(tensor) or (tensor.data_ptr(), tensor._version) != version:
                            raise ValueError(f"Cached routing was modified: {name}")
                local_rows = handle.num_expanded_tokens
                if (
                    not isinstance(x, torch.Tensor)
                    or x.dtype != torch.bfloat16
                    or x.device.type != "npu"
                    or x.device.index != runtime.device
                    or not x.is_contiguous()
                    or x.requires_grad
                    or tuple(x.shape) != (local_rows, handle.hidden)
                ):
                    raise ValueError(
                        "x must be contiguous BF16 [num_expanded_tokens,H] matching the handle on the buffer NPU without grad"
                    )
                tokens, topk, chunk = handle.num_tokens, handle.num_topk, handle.chunk_tokens
                diagnostics = getattr(self, "_combine_diagnostics", None)
                profile, profile_sample, chunk_profile, peer_profile = None, 0, None, None
                if diagnostics is not None:
                    profile, profile_sample = diagnostics["profile"], diagnostics["sample"]
                    chunk_profile = diagnostics["chunks"]
                    peer_profile = diagnostics["peers"]
                    if getattr(native, "combine_peer_profile_version", lambda: 0)() != 1:
                        raise RuntimeError("Rebuild/install all ranks for Combine peer profile v1")
                    if getattr(native, "combine_chunk_profile_version", lambda: 0)() != 2:
                        raise RuntimeError("Rebuild/install all ranks for Combine chunk profile v2")
                    chunks = (tokens + chunk - 1) // chunk + min(4, tokens, chunk) - 1
                    groups = runtime.world_size // min(runtime.world_size, 64)
                    if (
                        not isinstance(peer_profile, torch.Tensor)
                        or peer_profile.dtype != torch.int64
                        or peer_profile.device != x.device
                        or tuple(peer_profile.shape) != (2, runtime.world_size, chunks, 2, 16)
                        or not peer_profile.is_contiguous()
                        or peer_profile.requires_grad
                    ):
                        raise ValueError("Invalid Combine peer profile tensor shape/dtype/device")
                    if (
                        not isinstance(chunk_profile, torch.Tensor)
                        or chunk_profile.dtype != torch.int64
                        or chunk_profile.device != x.device
                        or tuple(chunk_profile.shape) != (64, (groups + 2) * chunks, 36)
                        or not chunk_profile.is_contiguous()
                        or chunk_profile.requires_grad
                    ):
                        raise ValueError("Invalid Combine chunk profile tensor shape/dtype/device")
                    integer("Combine profile sample", profile_sample, 1, (1 << 63) - 1)
                    if getattr(native, "combine_profile_version", lambda: 0)() != 4:
                        raise RuntimeError("Rebuild/install all ranks for Combine profile v4")
                    if (
                        not isinstance(profile, torch.Tensor)
                        or profile.dtype != torch.int64
                        or profile.device != x.device
                        or tuple(profile.shape) != (64, 72)
                        or not profile.is_contiguous()
                        or profile.requires_grad
                    ):
                        raise ValueError("Combine profile must be contiguous int64 [64,72] on the buffer NPU")
                if topk_weights is not None and (
                    not isinstance(topk_weights, torch.Tensor)
                    or topk_weights.dtype != torch.float32
                    or topk_weights.device != x.device
                    or tuple(topk_weights.shape) != (local_rows,)
                    or not topk_weights.is_contiguous()
                    or topk_weights.requires_grad
                ):
                    raise ValueError(
                        "topk_weights must be contiguous FP32 [num_expanded_tokens] on the buffer NPU without grad"
                    )
                rows, gathered = handle.address_stride, handle._gather_stride
                ep8_pipeline = runtime.world_size == 8 and getattr(handle, "_rank_return_plan", False)
                if ep8_pipeline:
                    required_version = 2 if topk_weights is not None else 1
                    if (
                        getattr(native, "combine_ep8_version", getattr(native, "combine_ep8_mte_version", lambda: 0))()
                        < required_version
                    ):
                        raise RuntimeError(f"Rebuild/install all ranks for EP8 return pipeline v{required_version}")
                layout_key = (runtime.world_size, tokens, topk, rows, gathered, chunk, handle.hidden)
                layout = self._combine_layout_cache.get(layout_key)
                if layout is None:
                    layout = combine_layout(*layout_key)
                    expected = native.combine_layout(runtime.rank, *layout_key)
                    if dict(expected) != layout:
                        raise RuntimeError("Python/native combine layouts differ; rebuild the installed package")
                    _cache_put(self._combine_layout_cache, layout_key, layout)
                reuse_tokens = 0
                forced_reuse = getattr(self, "_combine_reuse_tokens", 0)
                combine_capacity = getattr(self, "_combine_capacity_limit", runtime.capacity // 2)
                integer("Combine capacity", combine_capacity, 1, runtime.capacity // 2)
                if forced_reuse or layout["workspace_bytes"] > combine_capacity:
                    from ._combine_reuse import select_window

                    if getattr(handle, "_rank_return_plan", False):
                        raise ValueError("Combine workspace reuse requires a server-deduplicated handle")
                    if getattr(native, "combine_reuse_version", lambda: 0)() != 1:
                        raise RuntimeError("Rebuild/install all ranks for Combine workspace reuse")
                    reuse_tokens, layout = select_window(layout_key, combine_capacity, forced_reuse)
                    if profile is not None or getattr(self, "_combine_stage_input", False):
                        raise ValueError("Combine reuse cannot use staging or legacy diagnostics")
                stage_input = bool(getattr(self, "_combine_stage_input", False))
                if stage_input:
                    if getattr(native, "combine_input_staging_version", lambda: 0)() != 1:
                        raise RuntimeError("Rebuild/install all ranks for Combine input staging")
                    staging_end = (layout["workspace_bytes"] + 511) // 512 * 512 + rows * handle.hidden * 2
                    if staging_end > runtime.capacity // 2:
                        raise ValueError("Combine input staging exceeds its reserved SHMEM half")
                _cptrs = handle._combine_ptrs
                _slab = handle._slab_owner
                if (
                    diagnostics is None
                    and not reuse_tokens
                    and not stage_input
                    and not runtime.debug_collectives
                    and _slab is not None
                    and _cptrs is not None
                    and hasattr(native, "combine_fast")
                ):
                    if previous_event is not None:
                        previous_event.current_stream_wait()
                    producer = EventHandle()
                    _comm_stream = runtime.stream
                    with npu.stream(_comm_stream):
                        producer.current_stream_wait()
                        output = torch.empty((tokens, handle.hidden), dtype=torch.bfloat16, device=x.device)
                        output_weights = (
                            torch.empty((tokens, topk), dtype=torch.float32, device=x.device)
                            if topk_weights is not None
                            else None
                        )
                        _ret_list = [x, output, _slab]
                        if output_weights is not None:
                            _ret_list.append(topk_weights)
                            _ret_list.append(output_weights)
                        for _t in _ret_list:
                            _t.record_stream(_comm_stream)
                        retained = tuple(_ret_list)
                        self._combine_last_reuse_tokens = 0
                        runtime.notify_inflight = retained
                        try:
                            _stats = _api_stats._STATISTICS
                            if _stats is not None and _stats.enabled:
                                record_native(
                                    "internode_combine",
                                    native.combine_fast,
                                    runtime.native,
                                    x.data_ptr(),
                                    output.data_ptr(),
                                    _cptrs[0],
                                    _cptrs[1],
                                    _cptrs[2],
                                    _cptrs[3],
                                    _cptrs[4],
                                    _cptrs[5],
                                    _cptrs[6],
                                    topk_weights is not None,
                                    topk_weights.data_ptr() if topk_weights is not None else 0,
                                    _cptrs[7] if topk_weights is not None else 0,
                                    output_weights.data_ptr() if output_weights is not None else 0,
                                    tokens,
                                    topk,
                                    rows,
                                    gathered,
                                    local_rows,
                                    chunk,
                                    handle.hidden,
                                    ep8_pipeline,
                                    _comm_stream.npu_stream,
                                )
                            else:
                                native.combine_fast(
                                    runtime.native,
                                    x.data_ptr(),
                                    output.data_ptr(),
                                    _cptrs[0],
                                    _cptrs[1],
                                    _cptrs[2],
                                    _cptrs[3],
                                    _cptrs[4],
                                    _cptrs[5],
                                    _cptrs[6],
                                    topk_weights is not None,
                                    topk_weights.data_ptr() if topk_weights is not None else 0,
                                    _cptrs[7] if topk_weights is not None else 0,
                                    output_weights.data_ptr() if output_weights is not None else 0,
                                    tokens,
                                    topk,
                                    rows,
                                    gathered,
                                    local_rows,
                                    chunk,
                                    handle.hidden,
                                    ep8_pipeline,
                                    _comm_stream.npu_stream,
                                )
                            event = EventOverlap._from_resources(EventHandle(), retained, producer_tensors=())
                        except Exception:
                            runtime.notify_failed = True
                            raise
                    if not async_with_compute_stream:
                        event.current_stream_wait(release_handle=True)
                    runtime.notify_inflight = None
                    return output, output_weights, event
                if previous_event is not None:
                    previous_event.current_stream_wait()
                producer = EventHandle()
                with npu.stream(runtime.stream):
                    producer.current_stream_wait()
                    output = torch.empty((tokens, handle.hidden), dtype=torch.bfloat16, device=x.device)
                    tensors = {
                        name: getattr(handle, name)
                        for name in (
                            "forward_list",
                            "forward_counts",
                            "backward_list",
                            "backward_counts",
                            "server_mask",
                            "chunk_ranges",
                            "chunk_masks",
                        )
                    }
                    tensors.update(input=x, output=output)
                    if reuse_tokens:
                        from ._combine_reuse import build_plan

                        reuse_backward, reuse_offsets = build_plan(handle, reuse_tokens)
                        tensors.update(
                            reuse_tokens=reuse_tokens, reuse_backward=reuse_backward, reuse_offsets=reuse_offsets
                        )
                    if stage_input:
                        tensors["stage_input"] = True
                    if ep8_pipeline:
                        tensors["ep8_rank_pipeline"] = True
                    output_weights = None
                    if topk_weights is not None:
                        output_weights = torch.empty((tokens, topk), dtype=torch.float32, device=x.device)
                        tensors.update(
                            weights=topk_weights,
                            weight_output=output_weights,
                            weight_return_meta=handle.weight_return_meta,
                        )
                    retained = (x, output, handle.topk_idx, *(getattr(handle, name) for name in _PERSISTENT))
                    if reuse_tokens:
                        retained += (reuse_backward, reuse_offsets)
                    if profile is not None:
                        tensors.update(
                            profile=profile,
                            profile_sample=profile_sample,
                            chunk_profile=chunk_profile,
                            peer_profile=peer_profile,
                        )
                        retained += (profile, chunk_profile, peer_profile)
                    if output_weights is not None:
                        retained += (topk_weights, output_weights)
                    for tensor in retained:
                        tensor.record_stream(runtime.stream)
                signature = [
                    tokens,
                    topk,
                    chunk,
                    rows,
                    gathered,
                    runtime.capacity,
                    int(topk_weights is not None),
                    handle.hidden,
                ]
                signature += [int(profile is not None), profile_sample]
                signature += [int(ep8_pipeline)]
                signature += [int(stage_input)]
                signature += [reuse_tokens, combine_capacity]
            except Exception as exc:
                error = exc
            _collective_check(runtime, error, signature, "Combine")
            self._combine_last_reuse_tokens = reuse_tokens
            runtime.notify_inflight = retained
            try:
                with npu.stream(runtime.stream):
                    record_native(
                        "internode_combine",
                        native.combine,
                        runtime.native,
                        tensors,
                        tokens,
                        topk,
                        rows,
                        gathered,
                        local_rows,
                        chunk,
                        runtime.stream.npu_stream,
                    )
                    event = EventOverlap._from_resources(EventHandle(), retained)
                if not async_with_compute_stream:
                    event.current_stream_wait(release_handle=True)
                runtime.notify_inflight = None
                return output, output_weights, event
            except Exception:
                runtime.notify_failed = True
                raise

    def _notify(
        self,
        x,
        topk_idx,
        topk_weights,
        stats,
        num_experts,
        capacity,
        alignment,
        cores,
        qps,
        previous_event,
        previous_epilogue,
        async_with_compute,
        allocate_on_comm,
        handle,
        copy_handle,
        cpu_sync,
        expand,
        zero_padding,
        aligned_sf,
        chunk_tokens=256,
        rank_dedup=None,
        dispatch_signature=None,
        _need_event=True,
    ):
        import torch

        EventHandle, EventOverlap = _EventHandle, _EventOverlap
        self._ensure_layout_caches()
        runtime = runtime_of(self)
        native, npu = require_native("ElasticBuffer.dispatch"), npu_api()
        if runtime.closed or npu.current_device() != runtime.device:
            runtime.ensure_alive()
        with runtime.notify_lock:
            signature = []
            error = None
            try:
                if runtime.notify_failed:
                    raise RuntimeError("A previous notify launch failed; recreate the distributed job")
                if rank_dedup is None:
                    rank_dedup = getattr(self, "_notify_rank_dedup", runtime.world_size in (8, 16))
                if type(rank_dedup) is not bool:
                    raise TypeError("rank_dedup must be bool")
                if rank_dedup and not runtime.combine_only and runtime.world_size not in (8, 16):
                    raise ValueError("Rank-deduplicated Dispatch supports EP8/16")
                for name, value in (
                    ("async_with_compute_stream", async_with_compute),
                    ("allocate_on_comm_stream", allocate_on_comm),
                    ("do_handle_copy", copy_handle),
                    ("do_zero_padding", zero_padding),
                    ("use_aligned_col_major_sf", aligned_sf),
                ):
                    if type(value) is not bool:
                        raise TypeError(f"{name} must be bool")
                if expand is not True:
                    raise NotImplementedError("Full notify requires explicit do_expand=True")
                if handle is not None:
                    raise NotImplementedError("Only fresh notify is implemented; pass handle=None")
                if cpu_sync is not None and cpu_sync is not True:
                    raise NotImplementedError("Fresh notify requires do_cpu_sync=None/True")
                if alignment is not None and (type(alignment) is not int or alignment != 1):
                    raise NotImplementedError("Notify supports expert_alignment=1")
                if type(cores) is not int or cores not in (0, 32, 64) or type(qps) is not int or qps != 0:
                    raise ValueError("Notify supports 32/64 AIVs and MTE; num_compute_units=0/32/64, num_qps=0")
                notify_cores = cores or 64
                if allocate_on_comm or zero_padding or aligned_sf or stats is not None or previous_epilogue is not None:
                    raise NotImplementedError(
                        "Padding, stats, epilogue events and allocation options are not implemented"
                    )
                if previous_event is not None and not isinstance(previous_event, EventHandle):
                    raise TypeError("previous_event must be an EventHandle")
                if previous_event is not None and previous_event._device != runtime.device:
                    raise ValueError("previous_event belongs to another device")
                if (
                    not isinstance(x, torch.Tensor)
                    or x.ndim != 2
                    or x.dtype not in (torch.bfloat16, torch.float8_e4m3fn)
                    or x.device.type != "npu"
                    or x.device.index != runtime.device
                    or not x.is_contiguous()
                    or x.requires_grad
                ):
                    raise ValueError("x must be a contiguous BF16/FP8 [T,H] NPU tensor without grad")
                tokens, hidden = x.shape
                validate_hidden(hidden, x.dtype == torch.float8_e4m3fn)
                if self.hidden and hidden != self.hidden:
                    raise ValueError("hidden differs from buffer configuration")
                if (
                    not isinstance(topk_idx, torch.Tensor)
                    or topk_idx.ndim != 2
                    or topk_idx.dtype != torch.int64
                    or topk_idx.device != x.device
                    or topk_idx.shape[0] != tokens
                    or not topk_idx.is_contiguous()
                ):
                    raise ValueError("topk_idx must be contiguous int64 [T,K] on the buffer NPU")
                if not copy_handle and torch.is_inference(topk_idx):
                    raise ValueError("Inference routing tensors require do_handle_copy=True")
                topk = topk_idx.shape[1]
                _nkey = (runtime.rank, runtime.world_size, tokens, topk, num_experts, chunk_tokens, runtime.combine_only, notify_cores)
                _cached_n = self._notify_layout_cache.get(_nkey)
                if _cached_n is not None:
                    layout, specification, scratch_plan, pers_plans = _cached_n
                else:
                    layout = workspace_layout(runtime.world_size, tokens, topk, num_experts, chunk_tokens)
                if topk_weights is not None and (
                    not isinstance(topk_weights, torch.Tensor)
                    or topk_weights.dtype != torch.float32
                    or topk_weights.device != x.device
                    or topk_weights.shape != topk_idx.shape
                    or not topk_weights.is_contiguous()
                    or topk_weights.requires_grad
                ):
                    raise ValueError("topk_weights must be contiguous FP32 [T,K] without grad")
                bound = self.num_max_tokens_per_rank
                capacity = (bound or tokens) if capacity is None else capacity
                integer("num_max_tokens_per_rank", capacity, tokens, 16384)
                if bound and (tokens > bound or capacity > bound):
                    raise ValueError("Input/capacity exceeds the buffer token bound")
                if self.num_topk and self.num_topk != topk:
                    raise ValueError("topk differs from buffer configuration")
                if layout["workspace_bytes"] > runtime.capacity // 2:
                    raise ValueError(
                        f"Notify requires at least {2 * layout['num_bytes']} SHMEM bytes per rank (reserved halves)"
                    )
                if _cached_n is None:
                    specification = native.notify_layout(
                        runtime.rank,
                        runtime.world_size,
                        tokens,
                        topk,
                        num_experts,
                        chunk_tokens,
                        combine_only=runtime.combine_only,
                        num_cores=notify_cores,
                    )
                    if specification["workspace_bytes"] != layout["workspace_bytes"]:
                        raise RuntimeError("Python/native notify layouts differ; rebuild the installed package")
                    if hasattr(native, "notify_fast"):
                        spec_map = specification["tensors"]
                        _le = num_experts // runtime.world_size
                        s_items = [(n, spec_map[n]) for n in _NOTIFY_SCRATCH_NAMES]
                        s_items.append(("summary_dev", ((_le + 2 * runtime.world_size,), "int32")))
                        s_bytes, s_off, _ = _build_slab_plan(torch, s_items)
                        scratch_plan = (s_bytes, tuple(s_off[n] for n in _NOTIFY_SCRATCH_NAMES), s_off["summary_dev"])
                        has_plan = "_peer_plan" in spec_map
                        pers_plans = {}
                        for _ch in (False, True):
                            p_items = [(n, spec_map[n]) for n in _NOTIFY_PERSISTENT_NAMES]
                            if has_plan:
                                p_items.append(("_peer_plan", spec_map["_peer_plan"]))
                            p_items.append(("dispatch_dst", ((tokens, topk), "int64")))
                            if _ch:
                                p_items.append(("topk_idx", ((tokens, topk), "int64")))
                            p_bytes, p_off, p_vspecs = _build_slab_plan(torch, p_items)
                            p_pers_offs = tuple(p_off[n] for n in _NOTIFY_PERSISTENT_NAMES)
                            plan_off = p_off["_peer_plan"] if has_plan else None
                            ddst_off = p_off["dispatch_dst"]
                            topk_off = p_off["topk_idx"] if _ch else None
                            d_offs = (ddst_off, p_off["forward_list"], p_off["forward_counts"], plan_off)
                            c_offs = (
                                p_off["forward_list"],
                                p_off["forward_counts"],
                                p_off["backward_list"],
                                p_off["backward_counts"],
                                p_off["server_mask"],
                                p_off["chunk_ranges"],
                                p_off["chunk_masks"],
                                p_off["weight_return_meta"],
                            )
                            pers_plans[_ch] = (p_bytes, p_pers_offs, plan_off, ddst_off, topk_off, d_offs, c_offs, p_vspecs)
                    else:
                        scratch_plan, pers_plans = None, None
                    _cache_put(self._notify_layout_cache, _nkey, (layout, specification, scratch_plan, pers_plans))
                native.notify_check_mapping(runtime.native)
                signature = [tokens, topk, num_experts, hidden, capacity, chunk_tokens, notify_cores, int(rank_dedup)]
            except Exception as exc:
                error = exc
            if dispatch_signature is None:
                _collective_check(runtime, error, signature, "Notify")
            elif error is not None:
                _collective_check(runtime, error, [], "Dispatch", force=True)

            # Fast packed-slab path for ordinary calls; keep original path for diagnostics/profiling.
            routing_diagnostics = getattr(self, "_routing_diagnostics", None)
            use_fast = routing_diagnostics is None and hasattr(native, "notify_fast")
            tensors = {}
            indices = topk_idx
            scratch_slab = None
            pers_slab = None
            pers_base = 0
            pers_vspecs = None
            ptrs_tuple = None
            dispatch_ptrs = None
            combine_ptrs = None
            error = None
            try:
                if previous_event is not None:
                    previous_event.current_stream_wait()
                producer = EventHandle()
                with npu.stream(runtime.stream):
                    producer.current_stream_wait()
                    if use_fast:
                        s_bytes, s_offs, s_sum_off = scratch_plan
                        p_bytes, p_pers_offs, plan_off, ddst_off, topk_off, d_offs, c_offs, pers_vspecs = pers_plans[copy_handle]
                        with torch.inference_mode(False), torch.no_grad():
                            scratch_slab, s_base = _alloc_slab_raw(torch, s_bytes, x.device)
                            pers_slab, pers_base = _alloc_slab_raw(torch, p_bytes, x.device)
                        ptrs_tuple = (
                            *(s_base + o for o in s_offs),
                            *(pers_base + o for o in p_pers_offs),
                            pers_base + plan_off if plan_off is not None else 0,
                            pers_base + ddst_off,
                            pers_base + topk_off if topk_off is not None else 0,
                            s_base + s_sum_off,
                        )
                        dispatch_ptrs = (
                            pers_base + d_offs[0],
                            pers_base + d_offs[1],
                            pers_base + d_offs[2],
                            pers_base + d_offs[3] if d_offs[3] is not None else 0,
                        )
                        combine_ptrs = tuple(pers_base + o for o in c_offs)
                        topk_idx.record_stream(runtime.stream)
                        scratch_slab.record_stream(runtime.stream)
                        pers_slab.record_stream(runtime.stream)
                    else:
                        # Persistent routing keeps version counters even inside inference_mode.
                        with torch.inference_mode(False), torch.no_grad():
                            indices = topk_idx.clone() if copy_handle else topk_idx
                            tensors = {
                                name: torch.empty(shape, dtype=getattr(torch, dtype), device=x.device)
                                for name, (shape, dtype) in specification["tensors"].items()
                            }
                            if not runtime.combine_only:
                                tensors["dispatch_dst"] = torch.empty((tokens, topk), dtype=torch.int64, device=x.device)
                        topk_idx.record_stream(runtime.stream)
                        indices.record_stream(runtime.stream)
                        for tensor in tensors.values():
                            tensor.record_stream(runtime.stream)
                    if runtime.debug_collectives:
                        runtime.stream.synchronize()
            except Exception as exc:
                error = exc
            if dispatch_signature is None:
                _collective_check(runtime, error, signature, "Notify", phase=1)
            else:
                _collective_check(runtime, error, dispatch_signature + [int(rank_dedup)], "Dispatch", force=True)
            runtime.notify_inflight = (topk_idx, scratch_slab, pers_slab) if use_fast else (indices, tensors)
            try:
                need_ev = _need_event or not async_with_compute
                _ctx_cm = npu.stream(runtime.stream) if (not use_fast or need_ev) else None
                if _ctx_cm is not None:
                    _ctx_cm.__enter__()
                try:
                    local_experts = num_experts // runtime.world_size
                    begin = runtime.rank * local_experts
                    if use_fast:
                        summary = native.notify_fast(
                            runtime.native,
                            topk_idx.data_ptr(),
                            ptrs_tuple,
                            tokens,
                            topk,
                            num_experts,
                            runtime.stream.npu_stream,
                            chunk_tokens,
                            notify_cores,
                            rank_dedup,
                            True,
                        )
                        count_list = summary[:local_experts]
                        rows = summary[local_experts : local_experts + runtime.world_size]
                        gathered = summary[local_experts + runtime.world_size :]
                        topk_outside = None if copy_handle else topk_idx
                        result = EPHandle._fast_notify(
                            num_experts,
                            capacity,
                            notify_cores,
                            topk_outside,
                            rows[runtime.rank],
                            count_list,
                            pers_vspecs,
                            max(1, max(rows)),
                            max(1, max(gathered)),
                            runtime.rank,
                            runtime.world_size,
                            tokens,
                            topk,
                            hidden,
                            chunk_tokens,
                            rank_dedup,
                            self._handle_token,
                            pers_slab,
                            pers_base,
                            dispatch_ptrs,
                            combine_ptrs,
                        )
                        retained = (pers_slab,) if copy_handle else (topk_idx, pers_slab)
                    else:
                        if routing_diagnostics is not None:
                            tensors["kernel_timing"] = True
                        notify_ms, prepare_ms = native.notify(
                            runtime.native,
                            indices,
                            tensors,
                            tokens,
                            topk,
                            num_experts,
                            runtime.stream.npu_stream,
                            chunk_tokens,
                            num_cores=notify_cores,
                            rank_dedup=rank_dedup,
                        )
                        if routing_diagnostics is not None:
                            routing_diagnostics["notify_device_ms"] = notify_ms
                            routing_diagnostics["prepare_device_ms"] = prepare_ms
                            routing_diagnostics["plan_in_notify"] = not runtime.combine_only
                            routing_diagnostics["plan_in_notify_kernel"] = True
                        tensors.pop("kernel_timing", None)
                        with torch.inference_mode(False), torch.no_grad():
                            counts = tensors["expert_totals"][begin : begin + local_experts].clone()
                            prefix = counts.cumsum(0, dtype=torch.int32)
                            summary = torch.cat((counts, tensors["rank_rows"], tensors["gather_rows"])).cpu().tolist()
                        count_list = summary[:local_experts]
                        rows = summary[local_experts : local_experts + runtime.world_size]
                        gathered = summary[local_experts + runtime.world_size :]
                        # Keep the allocation alive through this contiguous view.
                        # Padding is unwritten; only actual expanded rows are valid.
                        with torch.inference_mode(False), torch.no_grad():
                            tensors["weight_return_meta"] = tensors["weight_return_meta"][: rows[runtime.rank]]
                        # num_recv_tokens (deduplicated layout) is unavailable; expanded count is exact.
                        result = EPHandle(
                            True,
                            num_experts,
                            1,
                            capacity,
                            notify_cores,
                            indices,
                            None,
                            rows[runtime.rank],
                            count_list,
                            None,
                            prefix,
                            counts,
                            None,
                            None,
                            None,
                            None,
                        )
                        for name in _PERSISTENT:
                            setattr(result, name, tensors[name])
                        if "_peer_plan" in tensors:
                            result._peer_plan = tensors["_peer_plan"]
                        result.address_stride = max(1, max(rows))
                        result._gather_stride = max(1, max(gathered))
                        result.rank, result.world_size = runtime.rank, runtime.world_size
                        result.num_tokens, result.num_topk = tokens, topk
                        result.hidden = hidden
                        result.chunk_tokens = chunk_tokens
                        result._rank_return_plan = rank_dedup
                        result._buffer_token = self._handle_token
                        result.trace = None
                        retained = (
                            indices,
                            counts,
                            prefix,
                            *(tensors[name] for name in _PERSISTENT),
                            *((tensors["_peer_plan"],) if "_peer_plan" in tensors else ()),
                        )
                    if need_ev:
                        event = EventOverlap._from_resources(
                            EventHandle(), retained, producer_tensors=() if use_fast else None
                        )
                    else:
                        event = None
                finally:
                    if _ctx_cm is not None:
                        _ctx_cm.__exit__(None, None, None)
                if not async_with_compute:
                    event.current_stream_wait(release_handle=True)
                runtime.notify_inflight = None
                return None, None, None, result, event
            except Exception as exc:
                runtime.notify_failed = True
                # Retain allocations until destroy. Peers may already be waiting to launch the payload.
                if dispatch_signature is not None:
                    _collective_check(runtime, exc, [], "Dispatch", phase=1, force=True)
                raise


# Compatibility keywords translate to the original Mesh+Clos method without changing
# its validation, scheduling, workspace, or completion behavior.
ElasticBuffer.__init__ = public_keywords(ElasticBuffer.__init__, {"num_gpu_timeout_secs": "num_device_timeout_secs"})
EPHandle.__init__ = public_keywords(EPHandle.__init__, {"num_sms": "num_compute_units"})
ElasticBuffer.dispatch = public_keywords(
    ElasticBuffer.dispatch,
    {"num_sms": "num_compute_units", "use_tma_aligned_col_major_sf": "use_aligned_col_major_sf"},
)
ElasticBuffer.combine = public_keywords(ElasticBuffer.combine, {"num_sms": "num_compute_units"})
ElasticBuffer.get_theoretical_num_qps = public_keywords(
    ElasticBuffer.get_theoretical_num_qps, {"num_sms": "num_compute_units"}
)
ElasticBuffer.get_theoretical_num_sms = public_keywords(
    ElasticBuffer.get_theoretical_num_compute_units,
    {
        "nvlink_gbs": "scaleup_gbs",
        "rdma_gbs": "scaleout_gbs",
        "sm_read_gbs": "compute_read_gbs",
        "sm_write_gbs": "compute_write_gbs",
    },
    aliases={"compute_unit_read_gbs": "compute_read_gbs", "compute_unit_write_gbs": "compute_write_gbs"},
)
ElasticBuffer.get_theoretical_num_compute_units = ElasticBuffer.get_theoretical_num_sms
