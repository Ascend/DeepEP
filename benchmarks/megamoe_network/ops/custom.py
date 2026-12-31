"""Example custom operators supporting both function-factory and Operator class styles."""

from .base import Operator


def projection(ctx, params):
    """Function-factory plugin: repeatable BF16 matmul with preallocated output."""
    torch = ctx.torch
    h = ctx.model.get("hidden", params.get("hidden"))
    if h is None:
        raise RuntimeError("projection requires model.hidden or params.hidden")
    weight = torch.randn((h, h), device="npu", dtype=torch.bfloat16) * (h**-0.5)
    result = torch.empty((ctx.bs, h), device="npu", dtype=torch.bfloat16)

    def run(ctx):
        if ctx.call == 0:
            ctx.state[ctx.step_id] = ctx.last if ctx.last is not None else ctx.x
        torch.mm(ctx.state[ctx.step_id], weight, out=result)
        ctx.last = result

    return run


def residual_to_moe(ctx, params):
    """Function-factory plugin: residual + RMSNorm + quantize into a MegaMoE view."""
    torch = ctx.torch
    target = params.get("to")
    if ctx.x is None or target not in ctx.views:
        raise RuntimeError(
            f"residual_to_moe requires ctx.x and a valid MegaMoE view name in params['to'] (got {target!r})"
        )
    from deep_ep_experimental.megamoe import quantize_mhc_input

    dst = ctx.views[target]

    def run(ctx):
        value = ctx.last.float() + ctx.x.float()
        normal = value * torch.rsqrt(value.square().mean(dim=-1, keepdim=True) + 1e-6)
        ctx.last = normal.to(torch.bfloat16).contiguous()
        quantize_mhc_input(dst, ctx.last)

    return run


class ScaledResidualOp(Operator):
    """Class-based plugin demonstrating setup / run / verify / teardown."""

    def setup(self, ctx, params):
        if ctx.x is None:
            raise RuntimeError(f"{type(self).__name__} requires a built-in MegaMoE op to initialize ctx.x")
        self.factor = float(params.get("factor", 1.0))
        self.buf = ctx.torch.empty_like(ctx.x)

    def run(self, ctx):
        src = ctx.last if ctx.last is not None else ctx.x
        ctx.torch.mul(src, self.factor, out=self.buf)
        ctx.last = self.buf

    def verify(self, ctx):
        if not ctx.torch.isfinite(self.buf).all().item():
            raise RuntimeError(f"Non-finite output in {ctx.step_id} on rank {ctx.rank}")
        return {"factor": self.factor, "finite": True}

    def teardown(self, ctx):
        self.buf = None


class HcclAllReduceOp(Operator):
    """Class-based plugin running HCCL all_reduce (requires hccl=true)."""

    def setup(self, ctx, params):
        if ctx.hccl_group is None:
            raise RuntimeError("HcclAllReduceOp requires hccl=true")
        if ctx.x is None:
            raise RuntimeError(f"{type(self).__name__} requires a built-in MegaMoE op to initialize ctx.x")
        self.dist = ctx.torch.distributed
        self.buf = ctx.torch.empty_like(ctx.x)

    def run(self, ctx):
        src = ctx.last if ctx.last is not None else ctx.x
        self.buf.copy_(src)
        self.dist.all_reduce(self.buf, group=ctx.hccl_group)
        ctx.last = self.buf

    def teardown(self, ctx):
        self.buf = None
