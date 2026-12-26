"""One native MegaMoE session for the projected routed experts."""

from threading import RLock

from deep_ep._runtime import integer
from ..common.validation import check_routing, collective_check
from ._engine import SymmBuffer


class LatentSymmBuffer(SymmBuffer):
    """Allocate routed resources for latent_hidden. Each input x supplies its model width."""

    _supports_mxfp4 = True

    def __init__(
        self,
        group,
        num_experts,
        num_max_tokens_per_rank,
        num_topk,
        latent_hidden,
        intermediate_hidden,
        num_shared_experts=0,
        mma_type="fp8xfp4",
        activation=None,
        *,
        ranks_per_node=0,
        timeout=120,
        need_grad=False,
        gmm1_save_type="bf16",
        max_recv_tokens=None,
        debug_collectives=False,
        save_dispatched_x=True,
        route_weight_before_quant=False,
        variable_token_counts=False,
    ):
        error = None
        try:
            integer("latent_hidden", latent_hidden, 1, 131071)
            integer("num_shared_experts", num_shared_experts, 0, 8)
            if mma_type not in ("fp4xfp4", "fp8xfp4"):
                raise ValueError("LatentMegaMoE supports only A4W4 (fp4xfp4) and A8W4 (fp8xfp4) routed experts")
            if need_grad:
                raise ValueError("LatentMegaMoE only supports inference")
            if activation is None:
                activation = "swiglu"
            if activation != "swiglu":
                raise ValueError(f"LatentMegaMoE {mma_type} requires swiglu")
        except (TypeError, ValueError, NotImplementedError) as exc:
            error = str(exc)
        collective_check(
            group, "latent configuration", error, (latent_hidden, num_shared_experts, activation, mma_type)
        )

        self.model_num_shared_experts = num_shared_experts
        self.latent_hidden = latent_hidden
        self.activation = activation
        self.last_projection_fused = False
        self.last_shared_fused = False
        super().__init__(
            group,
            num_experts,
            num_max_tokens_per_rank,
            num_topk,
            latent_hidden,
            intermediate_hidden,
            num_shared_experts=0,
            mma_type=mma_type,
            activation="swiglu",
            ranks_per_node=ranks_per_node,
            timeout=timeout,
            need_grad=need_grad,
            gmm1_save_type=gmm1_save_type,
            max_recv_tokens=max_recv_tokens,
            debug_collectives=debug_collectives,
            save_dispatched_x=save_dispatched_x,
            route_weight_before_quant=route_weight_before_quant,
            variable_token_counts=variable_token_counts,
        )
        # Protect temporary route slots and the nested native call.
        self._lock = RLock()

    def prepare(self, bs, *, activation=None, activation_clamp=None):
        name = self.activation if activation is None else activation
        return super().prepare(bs, activation=name, activation_clamp=activation_clamp)

    def _model_width(self, x):
        h = x.shape[1]
        if not self.latent_hidden < h <= 131072:
            raise ValueError(f"Expected latent_hidden ({self.latent_hidden}) < x.shape[1] ({h}) <= 131072")
        if h % 64 or self.latent_hidden % 64:
            raise ValueError("MXFP8 projections require model and latent widths divisible by 64")
        return h

    def validate_inputs(self, bs, *, x=None):
        error = None
        h = None
        try:
            import torch

            self._runtime.ensure_alive()
            integer("BS", bs, 1, self.num_max_tokens_per_rank)
            if x is not None and (
                not isinstance(x, torch.Tensor)
                or x.ndim != 2
                or x.shape[0] != bs
                or x.dtype != torch.bfloat16
                or x.device != self._device
                or not x.is_contiguous()
            ):
                raise ValueError("Expected contiguous BF16 x at model width")
            if x is not None:
                h = self._model_width(x)
            self._validate_routes(bs)
            check_routing(
                self.topk_idx[:bs].cpu().tolist(),
                self.topk_weights[:bs].cpu().tolist(),
                self.num_experts,
                self.num_topk,
                allow_invalid=self.variable_token_counts,
            )
        except Exception as exc:
            error = str(exc)
        collective_check(self.group, "latent inputs", error, (None if self.variable_token_counts else bs, h))

    def _validate_routes(self, bs):
        import torch

        ids = (torch.int32,)
        if getattr(self.topk_idx, "dtype", None) == torch.int64:
            from .backend import select_call_backend

            if select_call_backend(self, bs) == "urma":
                ids = (torch.int32, torch.int64)
        probs = (torch.float32,)
        for name, tensor, dtypes in (("topk_idx", self.topk_idx, ids), ("topk_weights", self.topk_weights, probs)):
            if (
                not isinstance(tensor, torch.Tensor)
                or tensor.ndim != 2
                or tensor.dtype not in dtypes
                or tensor.shape[1] != self.num_topk
                or not bs <= tensor.shape[0] <= self.num_max_tokens_per_rank
                or not tensor.is_contiguous()
                or tensor.device != self._device
                or (tensor.requires_grad and not self.need_grad)
            ):
                raise ValueError(f"{name} must be contiguous {dtypes} [rows, K] on the buffer device")
