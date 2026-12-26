"""Independent Ascend 950 accumulator model for finite, decoded MXFP8 test matrices."""

import ctypes
import functools
import os
from pathlib import Path

import numpy as np


@functools.lru_cache(maxsize=1)
def _load(path):
    library = ctypes.CDLL(str(Path(path).resolve(strict=True)))
    matrix = np.ctypeslib.ndpointer(dtype=np.float32, ndim=2, flags="C_CONTIGUOUS")
    library.mx_dot.argtypes = [matrix, matrix, matrix, ctypes.c_int, ctypes.c_int, ctypes.c_int]
    library.mx_dot.restype = None
    return library.mx_dot


def _numpy_dot(x, w):
    """Accumulate two 16-product groups at a time, limiting temporary memory."""
    result = np.zeros((len(x), len(w)), dtype=np.float32)
    for row in range(0, len(x), 64):
        for col in range(0, len(w), 256):
            acc = result[row : row + 64, col : col + 256]
            for start in range(0, x.shape[1], 32):
                a = x[row : row + 64, None, start : start + 32]
                b = w[None, col : col + 256, start : start + 32]
                p = (a * b).reshape(*acc.shape, 2, 16)
                # 19 significant bits at the largest product exponent in each half.
                step = np.exp2(np.frexp(np.abs(p).max(axis=-1))[1].astype(np.float32) - 19)
                partial = np.trunc(p / step[..., None]).sum(axis=-1) * step
                term = partial[..., 0] + partial[..., 1]
                # Align the two FP32 addends before the add, truncating toward zero.
                peak = np.maximum(np.abs(acc), np.abs(term))
                unit = np.exp2(np.frexp(peak)[1].astype(np.float32) - 24)
                acc[:] = (np.trunc(acc / unit) + np.trunc(term / unit)) * unit
    return result


def matmul(x, weight):
    """Multiply [M,K] by [N,K].T. The optional SIMD path implements the same arithmetic."""
    m, k = x.shape
    n, width = weight.shape
    if k != width or k % 32 or x.dtype != np.float32 or weight.dtype != np.float32:
        raise ValueError("Expected decoded FP32 matrices with matching K divisible by 32")
    path = os.environ.get("LATENT_GOLDEN_MX_DOT")
    if not path or n % 64:
        return _numpy_dot(x, weight)
    result = np.empty((m, n), dtype=np.float32)
    _load(path)(np.ascontiguousarray(x), np.ascontiguousarray(weight.T), result, m, n, k)
    return result
