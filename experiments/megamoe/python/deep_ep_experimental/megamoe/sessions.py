"""Shared MegaMoE runtime sessions.

The public :class:`SymmBuffer` owns one SHMEM runtime. A model and its draft
model can have different expert counts, TopK values, capacities and weight
dtypes, but they still need to live in the same process. This module provides
one runtime owner with independent, offset-addressed views.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import threading

from . import api
from .validation import collective_check


def _align(value: int, alignment: int = 2 << 20) -> int:
    return (int(value) + alignment - 1) // alignment * alignment


class _SessionView(api.SymmBuffer):
    """A SymmBuffer whose runtime is installed by MegaMoESessions."""

    _ll_view = True

    def prepare(self, bs, *, reuse_ll=False):
        return super().prepare(bs, reuse_ll=reuse_ll)

    def destroy(self):
        raise RuntimeError("Destroy the MegaMoESessions owner, not an individual session")


class MegaMoESessions:
    """Own one SHMEM runtime and several independent MegaMoE sessions.

    Each session dictionary must contain ``name``, ``num_experts``,
    ``num_max_tokens_per_rank``, ``num_topk``, ``hidden``,
    ``intermediate_hidden`` and ``mma_type``. Optional SymmBuffer arguments
    are accepted as well. Session views use the MTE runtime engine, while each
    view independently selects LL or ordinary MTE execution.
    """

    def __init__(self, group, sessions: Sequence[Mapping], *, timeout=120, ranks_per_node=None):
        if not isinstance(sessions, Sequence) or isinstance(sessions, (str, bytes)) or not sessions:
            raise ValueError("sessions must be a non-empty sequence")
        if ranks_per_node is None:
            ranks_per_node = min(group.size(), 8)

        normalized = []
        errors = []
        names = set()
        for item in sessions:
            if not isinstance(item, Mapping):
                errors.append("each session must be a mapping")
                continue
            spec = dict(item)
            name = spec.get("name")
            if not isinstance(name, str) or not name or name in names:
                errors.append("session names must be non-empty and unique")
                continue
            names.add(name)
            spec.setdefault("num_shared_experts", 0)
            spec.setdefault("activation", "swiglu")
            spec.setdefault("variable_token_counts", None)
            spec.setdefault("route_weight_before_quant", None)
            spec.setdefault("debug_collectives", False)
            spec.setdefault("save_dispatched_x", True)
            spec.setdefault("ranks_per_node", ranks_per_node)
            spec.setdefault("timeout", timeout)
            normalized.append(spec)

        descriptor = tuple(
            tuple(sorted((key, repr(value)) for key, value in spec.items())) for spec in normalized
        )
        collective_check(group, "MegaMoE session descriptors", "; ".join(errors) if errors else None, descriptor)
        if errors:
            raise ValueError("Invalid MegaMoE session descriptors: " + "; ".join(errors))

        self.group = group
        self._lock = threading.RLock()
        self._runtime = None
        self._views = {}
        views = []
        try:
            for spec in normalized:
                args = dict(spec)
                args.pop("name")
                # _SessionView sets _ll_view before SymmBuffer.__init__. This
                # computes the per-session layout and skips a second runtime.
                view = _SessionView(group, **args)
                view._session_name = spec["name"]
                view._session_owner = self
                views.append(view)

            sizes = []
            for view in views:
                size = max(
                    int(getattr(view, "_mte_symm_bytes", 0)),
                    int(getattr(view, "_urma_symm_bytes", 0)),
                    int(getattr(view, "_fallback_bytes", 0)),
                )
                if size <= 0:
                    raise ValueError(f"Session {view._session_name} has no communication workspace")
                sizes.append(_align(size))
            total = sum(sizes)
            self._runtime = api._MegaRuntime(group, total, timeout)
            offset = 0
            for view, size in zip(views, sizes):
                view._runtime = self._runtime
                view._lock = self._lock
                view._session_offset = offset
                view._ll_heap_offset = offset
                view._owns_runtime = False
                if view.uses_ll:
                    view._bind_window()
                self._views[view._session_name] = view
                offset += size
        except BaseException:
            for view in reversed(views):
                try:
                    view._clear_layer_resources()
                except Exception:
                    pass
            if self._runtime is not None:
                self._runtime.close()
            raise

    def __getitem__(self, name):
        return self._views[name]

    def get(self, name, default=None):
        return self._views.get(name, default)

    @property
    def sessions(self):
        return dict(self._views)

    @property
    def symmetric_buffer_bytes(self):
        return self._runtime.native.capacity

    def destroy(self):
        with self._lock:
            if self._runtime is None or self._runtime.closed:
                return
            for view in reversed(tuple(self._views.values())):
                view._clear_layer_resources()
            self._views.clear()
            self._runtime.close()

    def __del__(self):
        # Runtime teardown is collective and must be explicit.
        pass
