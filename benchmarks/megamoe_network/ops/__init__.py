"""Operator implementations and plugin protocol for MegaMoE network_bench."""

from .base import FunctionOpAdapter, IdleOp, Operator, load_operator

__all__ = ["Operator", "FunctionOpAdapter", "IdleOp", "load_operator"]
