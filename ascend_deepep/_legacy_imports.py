"""Lazy compatibility paths within the Ascend package namespace."""

from importlib import import_module
from importlib.machinery import ModuleSpec
import sys
from types import ModuleType


_ALIASES = {
    "elastic": (".buffers.elastic", ("ElasticBuffer", "EPHandle")),
    "config": ("._config", ("Config",)),
    "event": (".utils.event", ("EventHandle", "EventOverlap")),
    "resources": (".backends.direct.resources", ("Handle", "Slot", "SlotState")),
    "dtypes": (".backends.direct.dtypes", ("topk_idx_t",)),
}


def _alias(package, fullname, target, exports):
    module = ModuleType(fullname, f"Legacy imports forwarded to {package}{target}.")
    module.__all__ = list(exports)
    module.__package__ = package
    module.__spec__ = ModuleSpec(fullname, loader=None, origin=__file__)

    def get_attribute(name):
        if name in exports:
            return getattr(import_module(target, package), name)
        raise AttributeError(f"module {fullname!r} has no attribute {name!r}")

    module.__getattr__ = get_attribute
    module.__dir__ = lambda: sorted(set(module.__dict__) | set(exports))
    return module


def register(package):
    parent = sys.modules[package]
    for name, (target, exports) in _ALIASES.items():
        fullname = f"{package}.{name}"
        if fullname not in sys.modules:
            sys.modules[fullname] = _alias(package, fullname, target, exports)
        setattr(parent, name, sys.modules[fullname])
