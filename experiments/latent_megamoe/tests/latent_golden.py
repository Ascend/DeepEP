"""Deterministic LatentMegaMoE inputs and independent CPU Golden, also usable before torchrun."""

import argparse
import hashlib
import inspect
from pathlib import Path

import numpy as np

import mx_dot
from deep_ep_experimental.latent_megamoe import benchmark, golden, reference as mx

BITS = {"w4a8": 4, "w4a4": 4}


def dense(shape, seed):
    rng = np.random.default_rng(seed)
    return mx.bf16(rng.standard_normal(shape, dtype=np.float32) / np.sqrt(np.float32(shape[-1])))


def routes(rank, batch, experts, k):
    rng = np.random.default_rng(3781 + rank)
    ids = rng.random((batch, experts)).argsort(axis=1)[:, :k].astype(np.int32)
    weights = rng.uniform(0.1, 1.0, (batch, k)).astype(np.float32)
    return ids, weights / weights.sum(axis=-1, keepdims=True)


def projection_weight(n, k, seed):
    codes, scales = mx.quantize_input(dense((n, k), seed))
    return codes, scales.reshape(n, k // 64, 2)


def make_case(rank, batch, h, d):
    return dict(
        x=dense((batch, h), rank + 150) * np.float32(np.sqrt(h)),
        routed_expert_down_proj=projection_weight(d, h, 41),
        routed_expert_up_proj=projection_weight(h, d, 42),
        routed_expert_norm=np.linspace(0.25, 1.5, d, dtype=np.float32),
        shared_l1_weights=None,
        shared_l2_weights=None,
    )


def routed_weights(expert, d, i, bits):
    if bits != 4:
        raise ValueError("Latent routed experts require FP4 weights")
    return tuple((w[0], sf[0]) for w, sf in mx.make_weights(1, d, i, 9700 + expert, weight_bits=bits))


def quantize_weighted_activation(x):
    """The optimized A8W4 SwiGLU rounds E8M0 with a quarter-bin exponent bias."""
    blocks = x.reshape(*x.shape[:-1], -1, 32)
    peak = np.maximum(np.abs(blocks).max(axis=-1), np.float32(1e-4))
    exponent = ((peak.view(np.uint32) + 0x001FFFFF) >> 23).astype(np.int32) - 8
    scales = np.clip(exponent, 0, 254).astype(np.uint8)
    inv = np.exp2(127 - scales.astype(np.float32))
    return mx.dequantize_input(mx.fp8_encode((blocks * inv[..., None]).reshape(x.shape)), scales)


def project(x, weight):
    return mx.bf16(mx_dot.matmul(mx.round_activation(x, "fp8"), mx.unpack_weight(weight, weight_bits=8)))


def normalize(combined, norm):
    """Match the 64 vector lanes and pairwise reduction used by Latent::Normalize."""
    squares = (combined * combined).reshape(len(combined), -1, 64)
    sums = np.add.accumulate(squares, axis=1)[:, -1]
    while sums.shape[1] > 1:
        sums = sums[:, ::2] + sums[:, 1::2]
    variance = sums * np.float32(1 / combined.shape[1]) + np.float32(1e-5)
    inv = (1 / np.sqrt(variance.astype(np.float64))).astype(np.float32)
    return mx.bf16(combined * inv * norm)


def oracle(case, ids, prob, i, bits, *, preweight=False, a4w4=False, activation_clamp=None, shared_bits=8):
    dtype = "fp4" if a4w4 else "fp8"

    def fp8_ffn(x, first, second, weight=None):
        g, u = np.split(mx.bf16(mx_dot.matmul(x, first)), 2, axis=1)
        if activation_clamp is not None:
            g = np.minimum(g, activation_clamp)
            u = np.clip(u, -activation_clamp, activation_clamp)
        act = g / (1 + np.exp(np.clip(-g, -80, 80))) * u
        if weight is None:
            q = mx.round_activation(mx.bf16(act), "fp8")
        else:
            q = quantize_weighted_activation(act * weight)
        return mx.bf16(mx_dot.matmul(q, second))

    x = case["x"]
    z = mx.round_activation(project(x, case["routed_expert_down_proj"]), dtype)
    # Experts execute out of order. Combine reduces BF16 results in TopK slot
    # order. Keep just the BF16 payload until that reduction, including masked zeros.
    slots_bf16 = np.zeros((ids.shape[1], *z.shape), dtype=np.uint16)
    for expert in np.unique(ids[ids >= 0]):
        rows, slots = np.where(ids == expert)
        raw = routed_weights(int(expert), z.shape[1], i, bits)
        w = tuple(mx.unpack_weight(p, weight_bits=bits) for p in raw)
        if a4w4:
            out = mx.expert_forward(z[rows], *w, activation_dtype=dtype, clamp=activation_clamp)
        else:
            out = fp8_ffn(z[rows], *w, prob[rows, slots, None] if preweight else None)
        slots_bf16[slots, rows] = out.view(np.uint32) >> 16
    r = np.zeros_like(z)
    for slot, packed in enumerate(slots_bf16):
        value = (packed.astype(np.uint32) << 16).view(np.float32)
        r += value if preweight else value * prob[:, slot, None]
    del slots_bf16
    combined = mx.bf16(r)
    norm = case["routed_expert_norm"]
    if norm is not None:
        r = normalize(combined, norm)
    else:
        r = combined
    y = project(r, case["routed_expert_up_proj"])
    shared = np.zeros_like(y)
    if shared_bits in (4, 8) and case["shared_l1_weights"] is not None:
        # The shared branch consumes the original input at H. Its two activations
        # are MXFP8 even when both routed layers consume MXFP4.
        full_x = mx.round_activation(x, "fp8")
        first, second = (
            mx.unpack_weight(case[key], weight_bits=shared_bits) for key in ("shared_l1_weights", "shared_l2_weights")
        )
        for w1, w2 in zip(first, second):
            shared += fp8_ffn(full_x, w1, w2)
    return combined, mx.bf16(shared), mx.bf16(y + mx.bf16(shared))


def add_arguments(parser):
    parser.add_argument("--mode", choices=BITS, required=True)
    parser.add_argument("--batch", type=int, default=17)
    parser.add_argument("--local-experts", type=int, default=10)
    parser.add_argument("--topk", type=int, default=16)
    parser.add_argument("--routing", choices=("latent", "balanced", "random", "skewed"), default="latent")
    parser.add_argument("--golden-dir", type=Path, default=Path("benchmark-golden/latent"))
    shape = parser.add_mutually_exclusive_group()
    shape.add_argument("--full-width", action="store_true")
    shape.add_argument("--kimi-widths", action="store_true", help="Kimi H=4352, D=2048, I=2048")
    shape.add_argument("--widths", type=int, nargs=2, metavar=("H", "D"), help="Override H and D while keeping I=256")
    parser.add_argument("--activation-clamp", type=float, help="SwiGLU hard clamp for quantized inference")
    parser.add_argument("--no-norm", action="store_true")
    shared = parser.add_mutually_exclusive_group()
    shared.add_argument("--no-shared", action="store_true")
    shared.add_argument("--shared-experts", type=int, choices=range(1, 9), default=2)
    parser.add_argument("--shared-weight-bits", type=int, choices=(4, 8))
    parser.add_argument("--shared-intermediate", type=int)
    parser.add_argument("--preweight", action="store_true", help="A8W4 route weights before activation quantization")
    parser.add_argument(
        "--masked", action="store_true", help="Unequal rank batches and masked slots, including an empty row"
    )


def contract(args, world, rank):
    h, d, i = (7168, 3584, 3072) if args.full_width else (2048, 1024, 256)
    if args.kimi_widths:
        h, d, i = 4352, 2048, 2048
    if args.widths:
        h, d = args.widths
    if h % 64 or d % 64:
        raise ValueError("MXFP8 projections require H and D aligned to 64")
    e = args.local_experts * world
    if not 0 <= rank < world or args.batch <= int(args.masked) or not 0 < args.topk <= e:
        raise ValueError("Invalid source rank, batch size or top-k")
    if args.preweight and (args.mode != "w4a8" or args.topk > 8):
        raise ValueError("Preweight requires W4A8 and K <= 8")
    if args.masked and args.mode != "w4a8":
        raise ValueError("Masked routes require W4A8")
    if args.activation_clamp is not None and (not np.isfinite(args.activation_clamp) or args.activation_clamp <= 0):
        raise ValueError("Expected a finite positive clamp in quantized inference")
    shared_bits = args.shared_weight_bits or 8
    if args.shared_intermediate is not None and args.shared_intermediate <= 0:
        raise ValueError("Shared intermediate must be positive")
    source = Path(__file__).read_text(encoding="utf-8") + inspect.getsource(mx) + inspect.getsource(benchmark.inputs)
    source += inspect.getsource(mx_dot) + Path(__file__).with_name("mx_dot.cpp").read_text(encoding="utf-8")
    return dict(
        numerical_contract="latent_megamoe_mxfp8_projections_v3",
        reference_sha256=hashlib.sha256(source.encode()).hexdigest(),
        model=dict(
            hidden=h,
            latent_hidden=d,
            intermediate_hidden=i,
            num_experts=e,
            num_topk=args.topk,
            num_shared_experts=0 if args.no_shared else args.shared_experts,
            shared_weight_bits=shared_bits,
            shared_intermediate=args.shared_intermediate or i,
        ),
        world=world,
        bs=args.batch - (rank % 2 if args.masked else 0),
        capacity=args.batch,
        check_tokens=0,
        mode=args.mode,
        routing=args.routing,
        seed=3781,
        masked=args.masked,
        preweight=args.preweight,
        norm=not args.no_norm,
        activation_clamp=args.activation_clamp,
    )


def local_routes(spec, rank):
    bs = spec["capacity"] - (rank % 2 if spec["masked"] else 0)
    model = spec["model"]
    if spec["routing"] == "latent":
        idx, prob = routes(rank, bs, model["num_experts"], model["num_topk"])
    else:
        _, idx, prob = benchmark.inputs(spec, rank, bs, spec["routing"], world=spec["world"])
    if spec["masked"]:
        idx[::2, -1], prob[::2, -1] = -1, 0
        idx[0], prob[0] = -1, 0
    return idx, prob


def inputs(spec, rank):
    model = spec["model"]
    case = make_case(rank, spec["bs"], model["hidden"], model["latent_hidden"])
    if model["num_shared_experts"]:
        case["shared_l1_weights"], case["shared_l2_weights"] = mx.make_weights(
            model["num_shared_experts"],
            model["hidden"],
            model["shared_intermediate"],
            spec["seed"] + 100000,
            weight_bits=model["shared_weight_bits"],
        )
    if not spec["norm"]:
        case["routed_expert_norm"] = None
    return case, *local_routes(spec, rank)


def generate(spec, rank):
    model = spec["model"]
    local = model["num_experts"] // spec["world"]
    counts = np.zeros(model["num_experts"], dtype=np.int64)
    for src in range(spec["world"]):
        ids, _ = local_routes(spec, src)
        counts += np.bincount(ids[ids >= 0], minlength=len(counts))
    case, ids, prob = inputs(spec, rank)
    host = {key: mx.bf16(value) if isinstance(value, np.ndarray) else value for key, value in case.items()}
    expected = oracle(
        host,
        ids,
        prob,
        model["intermediate_hidden"],
        BITS[spec["mode"]],
        shared_bits=model["shared_weight_bits"],
        preweight=spec["preweight"],
        a4w4=spec["mode"] == "w4a4",
        activation_clamp=spec["activation_clamp"],
    )[-1]
    return expected, counts[rank * local : (rank + 1) * local], golden.token_indices(spec["bs"], 0).astype(np.int64)


def prepare(args, world, rank):
    spec = contract(args, world, rank)
    return golden.prepare_cached(args.golden_dir, spec, [rank], lambda ranks: {r: generate(spec, r) for r in ranks})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    add_arguments(parser)
    parser.add_argument("--ep-size", type=int, required=True)
    opts = parser.parse_args()
    if opts.ep_size < 1:
        parser.error("--ep-size must be positive")
    for source in range(opts.ep_size):
        prepare(opts, opts.ep_size, source)
