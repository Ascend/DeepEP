"""Operator protocol and dynamic plugin loader."""

import importlib
from pathlib import Path
import sys


class Operator:
    """Standard class-based plugin protocol.

    Lifecycle: setup(ctx, params) -> run(ctx) [repeated] -> verify(ctx) -> teardown(ctx).
    """

    def setup(self, ctx, params):
        """Called once per unique step_id per rank before warmup."""

    def run(self, ctx):
        """Called on every execution of the step."""
        raise NotImplementedError

    def verify(self, ctx):
        """Optional post-warmup verification returning a JSON-serializable dict or None."""
        return None

    def teardown(self, ctx):
        """Optional cleanup called in reverse registration order on normal exit."""


class FunctionOpAdapter(Operator):
    """Wrap legacy factory(ctx, params) -> run(ctx) plugins."""

    def __init__(self, run_fn):
        self._run_fn = run_fn

    def run(self, ctx):
        self._run_fn(ctx)


class IdleOp(Operator):
    """No-op placeholder step whose delay is controlled by idle_us."""

    def run(self, ctx):
        return None


def load_operator(op_spec, ctx, params):
    """Import 'module:symbol', initialize once, and return an Operator instance."""
    bench_root = str(Path(__file__).resolve().parents[1])
    if bench_root not in sys.path:
        sys.path.insert(0, bench_root)

    module_name, attr_name = op_spec.split(":")
    module = importlib.import_module(module_name)
    symbol = getattr(module, attr_name)

    if isinstance(symbol, type):
        op = symbol()
        if not callable(getattr(op, "setup", None)) or not callable(getattr(op, "run", None)):
            raise TypeError(f"{op_spec}: Operator class must define setup(ctx, params) and run(ctx)")
        op.setup(ctx, params)
        return op

    produced = symbol(ctx, params)
    if isinstance(produced, Operator) or (callable(getattr(produced, "run", None)) and not callable(produced)):
        return produced
    if not callable(produced):
        raise TypeError(f"{op_spec} must return a callable run(ctx) or an Operator instance")
    return FunctionOpAdapter(produced)
