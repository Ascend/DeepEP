"""Exact MXFP8 dot products and byte-preserving dispatch on an installed wheel."""

from dataclasses import replace
import hashlib

import torch

from ..reference.golden import route_matrix
from ..reference.routing import route_statistics


def _dense(case, local, expert):
    generator = torch.Generator().manual_seed(case.seed)

    def matrix(rows):
        q = torch.randint(-2, 3, (rows, case.k), generator=generator, dtype=torch.int8)
        exp = torch.randint(-1, 2, (rows, case.k // 32), generator=generator, dtype=torch.int8)
        decoded = (q.view(rows, -1, 32).float() * torch.exp2(exp.float()).unsqueeze(2)).flatten(1)
        return q, exp.int() + 127, decoded

    # Cache a small set of distinct rows. Products are multiples of 1/4 and
    # even the absolute sum at K=8192 is exactly representable in FP32.
    x, sx, a = matrix(43)
    w, sw, b = matrix(case.n)
    experts = torch.arange(case.ep_size * case.local_experts)
    shift = (3 * experts + experts // case.local_experts) % 7 - 3
    sign = 1 - 2 * (experts % 2)
    weights = w * sign[local, None, None].to(torch.int8)
    scales = sw + shift[local, None, None]
    factors, selector = (sign * (2.0**shift)).unique(return_inverse=True)
    reference = ((a @ b.T) * factors[:, None, None]).flatten(0, 1)
    rows = torch.arange(len(expert))
    labels = (rows * 13 + rows // 97 + expert * 19) % len(x)
    return x, sx, weights, scales, labels, reference, labels + len(x) * selector[expert]


def _boundary(case, local, expert):
    # Pair E8M0 exponents to sum to zero, including byte 0 multiplied by
    # byte 254. Each output selects one of six blocks and must stay nonzero.
    k, n = case.k, case.n
    blocks = torch.tensor([0, 1, 2, k // 32 - 3, k // 32 - 2, k // 32 - 1])
    exp = torch.tensor([0, 1, 2, 127, 253, 254])
    # Six base-eight digits identify each source row across stage wraps.
    # Offset each digit by one so dropping even one block changes the result.
    rows = torch.arange(len(expert))
    digits = 8 ** torch.arange(len(blocks))
    markers = (rows[:, None] // digits % 8 + 1) * (-1 if case.seed % 2 else 1)
    gains = torch.arange(case.ep_size * case.local_experts)[:, None] // digits % 8 + 1
    x = torch.zeros(len(rows), k, dtype=torch.int8)
    w = torch.zeros(case.local_experts, n, k, dtype=torch.int8)
    sx = torch.full((len(rows), k // 32), 127)
    sw = torch.full((case.local_experts, n, k // 32), 127)
    x[:, blocks * 32] = markers.to(torch.int8)
    sx[:, 3] = rows % 255  # An unused block also checks scale order on export.
    cols = torch.arange(n)
    index = cols % len(blocks)
    w[:, cols, blocks[index] * 32] = gains[local, index].to(torch.int8)
    sx[:, blocks], sw[:, :, blocks] = exp, 254 - exp
    reference = (markers * gains[expert])[:, index]
    return x, sx, w, sw, rows, reference, rows


def _check(case, rank, package, device, table, group, block_rows):
    e, m, k, n = case.local_experts, case.m, case.k, case.n
    local = slice(rank * e, (rank + 1) * e)
    send = table[rank].to(device)
    recv = table[:, local].flatten().to(device)
    # A source's rows are sorted by global expert. A stable sort of all
    # sources by expert yields destination rows in expert, source order.
    expert = torch.arange(case.ep_size * e).repeat(case.ep_size).repeat_interleave(table.flatten())
    ordered = expert.argsort(stable=True)
    routed = ordered[(expert[ordered] // e) == rank]
    source = torch.arange(rank * m, (rank + 1) * m)
    dispatch = case.operator == "mxfp8_alltoallv_gmm"
    inputs, outputs = (source, routed) if dispatch else (routed, source)
    if group is not None:
        package.validate_mxfp8_routes(
            send, recv, group=group, expert_num=case.ep_size * e, output_rows=m, received_rows=len(routed)
        )

    generate = _boundary if case.x_data == "labels" else _dense
    x, sx, w, sw, labels, reference, targets = generate(case, local, expert)
    reference = reference.bfloat16().to(device)
    raw = x.to(torch.float8_e4m3fn).view(torch.uint8).to(device)
    scales = sx.byte().view(len(x), k // 64, 2).to(device)
    weights = w.to(torch.float8_e4m3fn).view(torch.uint8).to(device)
    factors = sw.byte().view(e, n, k // 64, 2).to(device)

    def take(data, indices):
        return data.index_select(0, indices.to(device)) if len(indices) else data[:0]

    args = (
        take(raw, labels[inputs]).view(torch.float8_e4m3fn),
        take(scales, labels[inputs]),
        weights.view(torch.float8_e4m3fn),
        factors,
        send,
        recv,
    )
    topology = dict(ep_size=case.ep_size, expert_num=case.ep_size * e)
    if dispatch:
        y, rows, exponents = package.mxfp8_alltoallv_gmm(*args, received_rows=len(routed), **topology)
    else:
        y = package.mxfp8_gmm_alltoallv(*args, output_rows=m, **topology)

    def mismatches(actual, expected, indices):
        if actual.shape != (len(indices), *expected.shape[1:]) or actual.dtype != expected.dtype:
            raise AssertionError(f"unexpected MXFP8 result {actual.shape}, {actual.dtype}")
        errors = 0
        for start in range(0, len(indices), block_rows):
            target = take(expected, indices[start : start + block_rows])
            errors += int((actual[start : start + len(target)] != target).sum().item())
        return errors

    errors = {"output": mismatches(y, reference, targets[outputs])}
    if dispatch:
        if rows.dtype != torch.float8_e4m3fn:
            raise AssertionError("exported rows must be E4M3FN")
        errors.update(
            data=mismatches(rows.view(torch.uint8), raw, labels[outputs]),
            scales=mismatches(exponents, scales, labels[outputs]),
        )
    return dict(
        passed=not any(errors.values()),
        backend="exact-labels" if case.x_data == "labels" else "cpu-fp32",
        golden_rounding="bf16",
        seed=case.seed,
        checked_rows=len(outputs),
        mismatches=errors,
    )


def check_mxfp8(case, rank, package, device, group, block_rows):
    table = route_matrix(case)
    if case.route == "hot_expert":
        # The BF16 generator avoids empty ranks. MXFP8 must participate even
        # with no received rows, while the active peer wraps the stage buffers.
        table.fill(0)
        table[:, case.local_experts - 1] = case.m
    routing = dict(
        matrix=table.tolist(), sha256=hashlib.sha256(table.tobytes()).hexdigest(), **route_statistics(case, table)
    )
    counts = torch.from_numpy(table)
    first = _check(case, rank, package, device, counts, group, block_rows)
    changed = _check(replace(case, seed=case.seed + 1000003), rank, package, device, counts, group, block_rows)
    first["passed"] &= changed["passed"]
    return dict(routing=routing, accuracy=first, changed_data=changed)
