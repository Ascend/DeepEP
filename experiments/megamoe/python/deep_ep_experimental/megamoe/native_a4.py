"""Native MXFP4 execution for DeepEP. See vendor/native_a4/LICENSE for provenance."""
from functools import lru_cache
from pathlib import Path

import torch
import torch.distributed as dist

from .api import SymmBuffer, _extension
from .backend import _board_supports_udma, get_backend_override, mte_config_supported
from .validation import collective_check

BLOCK_N = 256


@lru_cache(maxsize=1)
def _native():
    import deep_ep

    native = _extension().native_a4
    root = Path(deep_ep.__file__).resolve().parent / "_kernel_src/megamoe/native_a4"
    native.init_jit(str(root))
    return native


def _rank_hosts(group):
    hosts = [None] * group.size()
    host = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
    dist.all_gather_object(hosts, host if _board_supports_udma() else None, group=group)
    if None in hosts:
        return None
    ids = {name: i for i, name in enumerate(dict.fromkeys(hosts))}
    if len(ids) == 1:
        return [] if group.size() in (4, 8) else None
    if group.size() == 4:
        return None
    counts = {hosts.count(h) for h in ids}
    if len(counts) != 1:
        return None
    count = counts.pop()
    return None if count & (count - 1) else [ids[h] for h in hosts]


def _nz(weight, sf, first):
    """Pair 128 gate and up rows, then convert the inner K axis to 32-byte NZ."""
    shape = weight.shape
    if first:
        def tile(tensor):
            return tensor.reshape(*shape[:-2], 2, -1, 128, tensor.size(-1)).transpose(-4, -3).reshape(
                *shape[:-2], -1, BLOCK_N, tensor.size(-1))
    else:
        def tile(tensor):
            return tensor.reshape(*shape[:-2], -1, BLOCK_N, tensor.size(-1))

    data = tile(weight.view(torch.uint8))
    packed = data.unflatten(-1, (-1, 32)).transpose(-3, -2).contiguous().view(data.shape)
    return packed.view(weight.dtype), tile(sf).transpose(-1, -2).contiguous()


def transform(w1, w2, *, hidden=None, intermediate=None):
    """Accept raw signed FP4 bytes or shared E4M3 and packed int16 E8M0 pairs."""
    routed = w1[0].dtype in (torch.int8, torch.uint8)
    pack = 2 if routed else 1
    h, i = w1[0].size(-1) * pack, w1[0].size(-2) // 2
    if h % 64 or i % 128 or w2[0].shape != (*w1[0].shape[:-2], h, i // pack):
        raise ValueError("Expected W1 [2I,H/pack] and W2 [H,I/pack] with matching expert axes")
    ph = hidden or ((h + 511) // 512 * 512)
    pi = intermediate or max(512, (i + 255) // 256 * 256)
    if ph < h or pi < i or ph % 512 or pi % 256:
        raise ValueError("Use buf.transform_weights for dimensions requiring padding")

    def prepare(pair, first):
        w, sf = pair
        if routed and w.dtype == torch.uint8:
            w = w.view(torch.int8)
        if sf.dtype == torch.float8_e8m0fnu:
            sf = sf.contiguous().view(torch.int16).reshape(*w.shape[:-1], -1)
        dtype = torch.int8 if routed else torch.float8_e4m3fn
        if w.ndim != (3 if routed else 2) or w.dtype != dtype or sf.dtype != torch.int16:
            raise TypeError("Expected routed int8 [E,N,K/2] or shared E4M3 [N,K], with int16 scales")
        if sf.device != w.device or sf.shape != (*w.shape[:-1], w.size(-1) * pack // 64):
            raise ValueError("Expected packed weight scales [...,N,K/64] on the weight device")
        if (ph, pi) != (h, i):
            def pad(t, divisor):
                n, k = (2 * pi, ph) if first else (ph, pi)
                padded = t.new_zeros((*t.shape[:-2], n, k // divisor))
                if first:
                    padded[..., :i, :t.size(-1)].copy_(t[..., :i, :])
                    padded[..., pi:pi + i, :t.size(-1)].copy_(t[..., i:, :])
                else:
                    padded[..., :h, :t.size(-1)].copy_(t)
                return padded
            w, sf = pad(w, pack), pad(sf, 64)
        return _nz(w, sf, first)

    return prepare(w1, True), prepare(w2, False)


class NativeBuffer(SymmBuffer):
    """One HCCL-registered root, optionally shared between sequential model views."""

    def __init__(self, group, num_experts, num_max_tokens_per_rank, num_topk, hidden, intermediate_hidden,
                 num_shared_experts=0, mma_type="fp8xfp4", activation="swiglu", *, input_dtype=None,
                 base=None, low_latency=None, ranks_per_node=0, variable_token_counts=False,
                 route_weight_before_quant=None, need_grad=False, timeout=120, debug_collectives=False):
        self.handle = None
        if not isinstance(group, dist.ProcessGroup):
            raise TypeError("Packed A4 requires an HCCL ProcessGroup")
        ep = group.size()
        shape = (ep, num_experts, num_max_tokens_per_rank, num_topk, hidden, intermediate_hidden)
        override = get_backend_override()
        preweight = activation == "swiglu"
        if route_weight_before_quant is None:
            route_weight_before_quant = preweight
        collective_check(group, "A4 configuration", None,
                         (*shape, num_shared_experts, low_latency, override, base is None, variable_token_counts,
                          activation, route_weight_before_quant))
        extended = (ep in (4, 8, 16) and 1 <= num_max_tokens_per_rank <= 16384
                    and 1 <= num_topk <= min(8, num_experts) and num_experts % ep == 0
                    and 1 <= num_experts <= 1024 and num_experts // ep <= 128
                    and 256 <= hidden <= 8192 and hidden % 256 == 0
                    and 256 <= intermediate_hidden <= 16384 and intermediate_hidden % 256 == 0
                    and num_shared_experts in (0, 1))
        if not extended and not mte_config_supported(*shape, "fp4xfp4", num_shared_experts):
            raise ValueError(f"Invalid packed A4 shape {shape}")
        if override is not None:
            if low_latency is not None and (override == "urma") != low_latency:
                raise ValueError("low_latency conflicts with DEEPEP_MEGAMOE_BACKEND")
            low_latency = override == "urma"
        if need_grad or activation not in ("swiglu", "swiglu_oai") or mma_type not in ("fp4xfp4", "fp8xfp4"):
            raise ValueError("Native A4 requires inference with swiglu or swiglu_oai and FP4 routed weights")
        if route_weight_before_quant != preweight:
            raise ValueError("swiglu weights before quantization, swiglu_oai weights after the down projection")
        if not 0 <= ranks_per_node <= ep:
            raise ValueError("ranks_per_node must be between 0 and EP")
        if input_dtype not in (None, torch.int8) or low_latency not in (None, True, False):
            raise ValueError("Use input_dtype=torch.int8 and low_latency=True, False or None")
        self.group, self.num_experts, self.num_topk = group, num_experts, num_topk
        self.num_max_tokens_per_rank = num_max_tokens_per_rank
        self.hidden, self.intermediate_hidden = hidden, intermediate_hidden
        self.num_shared_experts, self.activation = num_shared_experts, activation
        self.input_dtype, self.mma_type = torch.int8, "fp4xfp4"
        self.variable_token_counts = variable_token_counts
        self.route_weight_before_quant = preweight
        self._h = (hidden + 511) // 512 * 512
        self._i = max(512, (intermediate_hidden + 255) // 256 * 256)
        self._native = _native()
        size, views = self._native.get_symm_buffer_size_for_mega_moe(
            ep, num_experts, num_max_tokens_per_rank, num_topk, self._h, self._i,
            self.mma_type, activation, num_shared_experts)
        self._rank = group.rank()
        if base is None:
            comm = group._get_backend(torch.device("npu")).get_hccl_comm_name(self._rank)
            self.handle = self._native.SymmBuffer(self._rank, ep, comm, size)
        else:
            if not isinstance(base, NativeBuffer) or base.group is not group or base.handle is None:
                raise ValueError("A4 views require a live A4 root from the same group")
            if (base.num_experts - 1) // 1024 != (num_experts - 1) // 1024:
                raise ValueError("Views must share the root's expert metadata capacity")
            if size > base.buffer.nbytes:
                raise ValueError("A4 view exceeds the registered root allocation")
            self.handle = base.handle
        self.buffer = self.handle.buffer
        self._ptrs = self.handle.buffer_ptrs
        (self.x, self.x_sf, self.topk_idx, self.topk_weights,
         self.shared_l1_acts, self.shared_l1_acts_sf, self.shared_l2_acts, self.shared_l2_acts_sf,
         self.l1_acts, self.l1_acts_sf, self.l2_acts, self.l2_acts_sf,
         self._expert_recv_count, self.x_A4, self.x_A4_sf) = views(self.handle)
        self._staging = []
        self._output = {}
        if hidden != self._h:
            for name, width in (("x", hidden), ("x_sf", hidden // 64),
                                ("x_A4", hidden // 2), ("x_A4_sf", hidden // 64)):
                target = getattr(self, name).zero_()
                source = target.new_empty((num_max_tokens_per_rank, width))
                self._staging.append((target, source))
                setattr(self, name, source)
        self._channels = None if base is None else base._channels
        auto_ll = low_latency is None and num_max_tokens_per_rank <= 4096
        # EP4 is opt-in. Preserve the default MTE schedule for prefill.
        prepare_ll = low_latency is True or (auto_ll and ep != 4)
        if base is None and prepare_ll and ep in (4, 8, 16, 32, 64):
            hosts = _rank_hosts(group)
            if hosts is not None:
                self._channels = self.handle._prepare_combine_urma(hosts)
        self._ll = (prepare_ll and self._channels is not None) if low_latency is None else low_latency
        if self._ll and self._channels is None:
            raise ValueError("A4 LL requires prepared URMA V0 channels on single-host EP4 or EP8/16/32/64")
        self._last = None
        if base is None:
            dist.barrier(group)

    def mhc_outputs(self, num_tokens, *, use_a4=True):
        self.prepare(num_tokens)
        return dict(y_fp8=self.x[:num_tokens], y_fp8_routed_sf=self.x_sf[:num_tokens],
                    y_fp4=self.x_A4[:num_tokens] if use_a4 else None,
                    y_routed_sf=self.x_A4_sf[:num_tokens] if use_a4 else None)

    def transform_weights(self, w1, w2):
        shared = w1[0].dtype == torch.float8_e4m3fn
        i = self._i * (self.num_shared_experts if shared else 1)
        if shared and w1[0].ndim == 3:
            # Concatenate independent shared projections in their intermediate axis.
            count = self.num_shared_experts
            if w1[0].size(0) != count or w2[0].size(0) != count:
                raise ValueError("Expected one weight pair per shared expert")
            def join(t, first):
                if t.dtype == torch.float8_e8m0fnu:
                    t = t.contiguous().view(torch.int16).reshape(*t.shape[:2], -1)
                if first:
                    return t.unflatten(1, (2, -1)).transpose(0, 1).reshape(-1, t.size(-1))
                return t.transpose(0, 1).reshape(t.size(1), -1)
            w1, w2 = tuple(join(t, True) for t in w1), tuple(join(t, False) for t in w2)
        return transform(w1, w2, hidden=self._h, intermediate=i)

    def prepare(self, bs):
        if self.handle is None or not 0 <= bs <= self.num_max_tokens_per_rank:
            raise ValueError("A4 buffer closed or token count exceeds capacity")
        return self

    def validate_inputs(self, bs, *, x=None):
        from .validation import check_routing
        error = None
        try:
            self.prepare(bs)
            if x is not None:
                raise ValueError("Populate x_A4 and x_A4_sf instead of passing BF16")
            check_routing(self.topk_idx[:bs].cpu().tolist(), self.topk_weights[:bs].cpu().tolist(),
                          self.num_experts, self.num_topk, allow_invalid=True)
        except (ValueError, TypeError) as failure:
            error = str(failure)
        collective_check(self.group, "A4 input preflight", error, None if self.variable_token_counts else bs)

    @property
    def last_launched_backend(self):
        return self._last

    @property
    def timer_enabled(self):
        return True

    def allocate_timer(self, *, bs=None):
        from .a4_timer import allocate_timer
        return allocate_timer(self.x.device)

    @property
    def workspace_bytes(self):
        return self.buffer.nbytes

    @property
    def symmetric_buffer_bytes(self):
        return self.buffer.nbytes

    def destroy(self):
        if self.handle is not None:
            for name in ("x", "x_sf", "x_A4", "x_A4_sf", "topk_idx", "topk_weights",
                         "shared_l1_acts", "shared_l1_acts_sf", "shared_l2_acts", "shared_l2_acts_sf",
                         "l1_acts", "l1_acts_sf", "l2_acts", "l2_acts_sf", "_expert_recv_count",
                         "_channels", "buffer", "handle", "group", "_staging", "_output"):
                setattr(self, name, None)

    def launch(self, y, w1, w2, sw1, sw2, stats, *, y_fp4, activation_clamp, low_latency, timer):
        if self.activation == "swiglu_oai":
            if activation_clamp is not None and activation_clamp != 7.0:
                raise ValueError("MiniMax swiglu_oai requires activation_clamp=7")
            activation_clamp = 7.0
        tokens = y.size(0)
        self.prepare(tokens)
        if y.dtype not in (torch.float32, torch.bfloat16) or not y.is_contiguous():
            raise ValueError("Expected contiguous BF16 or FP32 output")
        if y.ndim != 2 or y.size(1) != self.hidden or y.device != self.buffer.device:
            raise ValueError("Expected output [T,H] on the buffer device")
        if y_fp4 is None or y_fp4.dtype != torch.int8 or y_fp4.device != y.device or not y_fp4.is_contiguous():
            raise TypeError("Expected packed int8 y_fp4 on the buffer device")
        if y_fp4.ndim != 2 or y_fp4.size(1) != self.hidden // 2 or y_fp4.size(0) < tokens:
            raise ValueError("Expected packed y_fp4 [T,H/2]")
        if low_latency is not None and type(low_latency) is not bool:
            raise TypeError("low_latency must be bool or None")
        ll = self._ll if low_latency is None else low_latency
        if ll and (self._channels is None or tokens > 4096):
            raise ValueError("LL needs ready URMA V0 channels and at most 4096 tokens")
        out = y
        if self._staging:
            for target, source in self._staging:
                target[:tokens, :source.size(1)].copy_((y_fp4 if source is self.x_A4 else source)[:tokens])
            y_fp4 = self._staging[2][0][:tokens]
            if y.dtype not in self._output:
                self._output[y.dtype] = y.new_empty((self.num_max_tokens_per_rank, self._h))
            out = self._output[y.dtype][:tokens]
        self._native.fp8_fp4_mega_moe(
            out, w1, w2, sw1, sw2, stats, self.handle, self._ptrs, self._rank, self.num_max_tokens_per_rank,
            self.num_experts, self.num_topk, self._h, self._i, self.num_shared_experts,
            (1, 1, 32), self.activation, activation_clamp, True, None, None, ll, timer, None, y_fp4)
        if out is not y:
            y.copy_(out[:, :self.hidden])
        self._last = "urma_v0" if ll else "mte"
