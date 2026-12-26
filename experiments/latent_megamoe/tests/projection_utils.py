"""Create frozen projection pairs for test cases and exact identity fixtures."""

import torch


def projection_pair(pair, device="npu"):
    q, sf = pair
    return (
        torch.from_numpy(q).to(device).view(torch.float8_e4m3fn),
        torch.from_numpy(sf).to(device).view(torch.float8_e8m0fnu),
    )


def unit_scale(w):
    n, k = w.shape
    return w.to(torch.float8_e4m3fn), torch.full((n, k // 64, 2), 127, dtype=torch.uint8).view(torch.float8_e8m0fnu)


def cpu_input(value):
    if isinstance(value, tuple):
        return projection_pair(value, "cpu")
    if value is not None:
        return torch.from_numpy(value).bfloat16()
