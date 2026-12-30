"""Layer configuration shared by the two EP8 training benchmarks."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Shape:
    hidden: int
    ffn: int
    home: int
    shared: int
    seq: int = 4096
    topk: int = 8
    ep: int = 8
    capacity: int = 71168


OPENPANGU = Shape(5120, 1792, 6, 0)
P1 = Shape(7168, 2560, 8, 1)
