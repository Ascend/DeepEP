"""Ascend 950PR LiquidQuant kernels and grouped INT32 projections.

This module owns JIT compilation, ABI declarations, and small Python launch
wrappers. High-level route and URMA sequencing stays in int4_urma.py.
"""

from __future__ import annotations

import ctypes
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import tempfile


TRACE_DETAIL = os.getenv("DEEPEP_LIQUID_TRACE_DETAIL") == "1"


# 按通信后端、融合方式、打点和权重分组编译设备内核。
# 缓存键覆盖源码和编译选项，文件锁避免多卡同时发布同一个库。
def _compile(urma=False, *, fused=False, trace=False, group_k=256):
    import deep_ep

    relative = Path("kernels/mega_moe_urma/int8_int4/liquid.hpp")
    header = Path(__file__).resolve().parents[3] / "csrc" / relative
    if not header.is_file():
        header = Path(deep_ep.__file__).resolve().parent / "_kernel_src/megamoe/urma" / relative
    compiler = shutil.which("bisheng")
    if not compiler:
        raise RuntimeError("LiquidQuant requires bisheng in PATH")
    flags = ["--npu-arch=dav-3510", "-O2", "-ffp-contract=off", "-fPIC", "-shared"]
    if group_k not in (64, 256):
        raise ValueError("LiquidQuant requires groups of 64 or 256")
    flags.append(f"-DDEEPEP_LIQUID_GROUP_K={group_k}")
    source_headers = [header]
    inputs = [header, header.with_name("liquid_trace.hpp")]
    if trace:
        if not (urma and fused):
            raise ValueError("Liquid tracing requires the static URMA backend")
        flags.append("-DDEEPEP_LIQUID_TRACE=1")
        if TRACE_DETAIL:
            flags.append("-DDEEPEP_LIQUID_TRACE_DETAIL=1")
    if fused:
        flags.append("-DDEEPEP_LIQUID_STATIC=1")
        source_headers.append(header.with_name("liquid_gmm.hpp"))
        inputs.append(source_headers[-1])
    # 安装包中的头文件使用以 kernels/ 开头的路径，分组计算也需要该目录。
    root = header.parents[3]
    flags.append(f"-I{root}")
    if urma:
        sdk = Path(deep_ep.__file__).resolve().parent
        shmem = sdk / "_kernel_src/shmem"
        source_headers.append(header.with_name("exchange.hpp"))
        inputs.extend([source_headers[-1], sdk / "_build_info.json", header.parent.parent / "mega_moe_urma_tiling.hpp"])
        inputs.extend(sorted((header.parent.parent / "common").glob("*.hpp")))
        if fused and group_k == 64:
            source_headers.append(header.with_name("short_packets.hpp"))
            inputs.append(source_headers[-1])
        include = [shmem / "include", shmem / "src", shmem / "src/device", shmem / "src/device_simt"]
        flags.extend(f"-I{folder}" for folder in include)
        flags.extend(["-std=c++17", "-DACLSHMEMI_HNS_1825_PI_ON_CHIP=1", "-DDEEPEP_MEGAMOE_URMA=1"])
    version = subprocess.check_output([compiler, "--version"])
    identity = (os.path.realpath(compiler), flags, os.getenv("ASCEND_HOME_PATH"))
    key = hashlib.sha256(b"".join(path.read_bytes() for path in inputs) + version + repr(identity).encode()).hexdigest()
    cache = Path(os.getenv("DEEPEP_MEGAMOE_INT4_CACHE", "~/.cache/deep_ep/int4")).expanduser().resolve()
    cache.mkdir(parents=True, exist_ok=True)
    target = cache / f"liquid-{key}.so"
    if not target.is_file():
        # Multiple local ranks can prepare the same variant. Publish only a complete library.
        import fcntl

        with (cache / f"{key}.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if not target.is_file():
                with tempfile.TemporaryDirectory(dir=cache) as scratch:
                    source = Path(scratch) / "liquid.asc"
                    source.write_text("".join(f'#include "{item.name}"\n' for item in source_headers))
                    library = source.with_suffix(".so")
                    subprocess.run(
                        [compiler, *flags, "-I", str(header.parent), str(source), "-o", str(library)],
                        cwd=scratch,
                        check=True,
                    )
                    library.replace(target)
    lib = ctypes.CDLL(str(target))
    for func, integers in ((lib.liquid_decode, 3), (lib.liquid_quant, 2), (lib.liquid_reduce, 2)):
        func.argtypes = [ctypes.c_void_p] * 5 + [ctypes.c_int] * integers
        func.restype = None
    lib.liquid_epilogue.argtypes = [ctypes.c_void_p] * 9 + [ctypes.c_int] * 3
    lib.liquid_epilogue.restype = None
    if fused:
        lib.liquid_gmm.argtypes = [ctypes.c_void_p] * 6 + [ctypes.c_int] * 3
        lib.liquid_gmm.restype = None
        lib.liquid_static_quant.argtypes = lib.liquid_quant.argtypes
        lib.liquid_static_quant.restype = None
        lib.liquid_static_epilogue.argtypes = [ctypes.c_void_p] * 10 + [ctypes.c_int] * 3
        lib.liquid_static_epilogue.restype = None
        if trace:
            for function in (lib.liquid_gmm, lib.liquid_static_quant, lib.liquid_static_epilogue):
                function.argtypes = [*function.argtypes, ctypes.c_void_p]
    return lib


class LiquidKernels:
    """Launch on the caller's stream. Inputs have passed integer buffer preflight."""

    # 加载所选量化内核并约定各入口的参数类型，使设备地址和整数参数按正确宽度传递。
    def __init__(self, urma=False, *, fused=False, trace=False, group_k=256):
        self.fused = fused
        self.lib = _compile(urma, fused=fused, trace=trace, group_k=group_k)

    # 分配行编码与比例，依据激活来源选择常规量化或与 G64 分发对齐的量化入口。
    def quantize(self, x, smooth=None, *, trace_args=(), g64_dispatch=False):
        import torch

        rows, width = x.shape
        if width > 4096 or x.dtype != torch.bfloat16 or not x.is_contiguous() or x.device.type != "npu":
            raise ValueError("Expected contiguous NPU BF16 rows with up to 4096 columns")
        if smooth is not None and (
            smooth.device != x.device
            or smooth.dtype != torch.float32
            or smooth.shape != (width,)
            or not smooth.is_contiguous()
        ):
            raise ValueError("Expected contiguous FP32 multiplier matching the input channels")
        q = torch.empty_like(x, dtype=torch.int8)
        scale = torch.empty(rows, dtype=torch.float32, device=x.device)
        quant = self.lib.liquid_static_quant if self.fused and width in (3840, 4096) else self.lib.liquid_quant
        if g64_dispatch:
            quant = self.lib.liquid_short_input_quant
        quant(
            torch.npu.current_stream(x.device).npu_stream,
            x.data_ptr(),
            None if smooth is None else smooth.data_ptr(),
            q.data_ptr(),
            scale.data_ptr(),
            rows,
            width,
            *trace_args,
        )
        return q, scale

    # 将预打包的 INT4 权重恢复为计算布局，可借助分组行尾跳过空专家。
    def decode(self, weight, active_ends=None):
        import torch

        experts, nb, groups = weight.tiles.shape[:3]
        result = torch.empty((experts, nb * 256, groups * 256), device=weight.tiles.device, dtype=torch.int8)
        self.lib.liquid_decode(
            torch.npu.current_stream(result.device).npu_stream,
            weight.tiles.data_ptr(),
            weight.params.data_ptr(),
            result.data_ptr(),
            None if active_ends is None else active_ends.data_ptr(),
            weight.tiles.numel(),
            groups,
            experts,
        )
        return result

    # 按专家行边界执行整数矩阵乘，保留点积供后续激活或回传使用。
    def matmul(self, q, weight, ends, *, small=False, trace_args=()):
        import torch

        if self.fused:
            experts, nb, groups = weight.tiles.shape[:3]
            dot = torch.empty((q.size(0), nb * 256), device=q.device, dtype=torch.int32)
            self.lib.liquid_gmm(
                torch.npu.current_stream(q.device).npu_stream,
                q.data_ptr(),
                weight.tiles.data_ptr(),
                weight.params.data_ptr(),
                ends.data_ptr(),
                dot.data_ptr(),
                experts,
                nb * 256,
                groups * 256,
                *trace_args,
            )
            return dot

        import torch_npu

        matrix = self.decode(weight, ends if small else None)
        return torch_npu.npu_grouped_matmul(
            [q],
            [matrix.transpose(1, 2)],
            group_list=ends,
            split_item=3,
            group_type=0,
            output_dtype=torch.int32,
        )[0]

    # 对一层分组矩阵乘的输出应用量化比例，并按层选择激活或输出编码。
    def project(
        self, q, scale, weight, ends, row_experts, smooth=None, *, small=False, destinations=None, trace_args=()
    ):
        import torch

        dot = self.matmul(q, weight, ends, small=small, trace_args=trace_args)
        width = dot.size(1) // 2 if weight.gate_up else dot.size(1)
        codes = torch.empty((q.size(0), width), device=q.device, dtype=torch.int8)
        scales = torch.empty_like(scale)
        args = (
            torch.npu.current_stream(q.device).npu_stream,
            dot.data_ptr(),
            weight.scales.data_ptr(),
            scale.data_ptr(),
            row_experts.data_ptr(),
            ends.data_ptr(),
            None if smooth is None else smooth.data_ptr(),
            codes.data_ptr(),
            scales.data_ptr(),
        )
        if self.fused:
            mapping = None if destinations is None else destinations.data_ptr()
            self.lib.liquid_static_epilogue(*args, mapping, ends.numel(), width, int(not small), *trace_args)
        else:
            self.lib.liquid_epilogue(*args, ends.numel(), width, weight.gate_up)
        return codes, scales

    # 从各专家行数构建分组信息，再执行本卡两层专家计算。
    def experts(self, q, scale, counts, weights, *, small=False):
        import torch

        if not q.size(0):
            return q, scale
        ends = torch.tensor(counts, dtype=torch.int64).cumsum(0).to(q.device)
        row_experts = torch.arange(len(counts), dtype=torch.int32).repeat_interleave(torch.tensor(counts)).to(q.device)
        return self.grouped(q, scale, ends, row_experts, weights, small=small)

    # 对已经按专家排列的输入完成两层投影和中间激活，可按回传索引写出量化结果。
    def grouped(self, q, scale, ends, row_experts, weights, *, small=False, destinations=None, trace_args=()):
        qa, sa = self.project(
            q, scale, weights.w1, ends, row_experts, weights.w2.smooth, small=small, trace_args=trace_args
        )
        return self.project(
            qa, sa, weights.w2, ends, row_experts, small=small, destinations=destinations, trace_args=trace_args
        )

    # 在设备上按路由权重合并各槽位的量化结果，写入调用者的输出张量。
    def reduce(self, q, scale, weights, y):
        import torch

        self.lib.liquid_reduce(
            torch.npu.current_stream(y.device).npu_stream,
            q.data_ptr(),
            scale.data_ptr(),
            weights.data_ptr(),
            y.data_ptr(),
            *y.shape,
        )
