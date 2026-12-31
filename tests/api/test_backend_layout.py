"""Public entry points and legacy imports must share one backend implementation."""

import importlib
import inspect
from pathlib import Path
import subprocess
import sys

import pytest

import ascend_deepep
from ascend_deepep.backends.mesh_clos import buffer as pod_v1, elastic as pod_v2


def test_public_entries_and_legacy_identity():
    from ascend_deepep.buffer import Buffer
    from ascend_deepep.buffers import Buffer as PackageBuffer
    from ascend_deepep.buffers.legacy import Buffer as LegacyBuffer
    from ascend_deepep.buffers.elastic import ElasticBuffer

    assert Buffer is PackageBuffer is LegacyBuffer is ascend_deepep.Buffer
    assert ElasticBuffer is ascend_deepep.ElasticBuffer
    assert Buffer.__module__ == "ascend_deepep.buffer"
    assert ElasticBuffer.__module__ == "ascend_deepep.buffers.elastic"


@pytest.mark.parametrize("name", ["dispatch", "combine", "destroy"])
@pytest.mark.parametrize(
    "public,backend", [(ascend_deepep.Buffer, pod_v1.Buffer), (ascend_deepep.ElasticBuffer, pod_v2.ElasticBuffer)]
)
def test_pod_operations_are_inherited_without_per_call_routing(public, backend, name):
    assert getattr(public, name) is getattr(backend, name)


def test_all_backend_packages_are_in_distribution():
    from setuptools import find_packages

    root = Path(ascend_deepep.__file__).resolve().parents[1]
    packages = set(find_packages(where=root))
    assert {
        "ascend_deepep.backends",
        "ascend_deepep.backends.mesh_clos",
        "ascend_deepep.backends.direct",
        "ascend_deepep.backends.mesh_pcie",
        "ascend_deepep.backends.global_clos",
    } <= packages
    assert "ascend_deepep" in packages
    assert not any(name == "deep_ep" or name.startswith("deep_ep.") for name in packages)
    assert not (root / "ascend_deepep/lib").exists()


@pytest.mark.parametrize("first", ["ascend_deepep", "ascend_deepep.backends.direct"])
def test_public_and_backend_imports_do_not_require_removed_package(first):
    pytest.importorskip("torch")
    code = f"""
import importlib
import importlib.abc
import sys
class RejectRemovedPackage(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "deep_ep" or fullname.startswith("deep_ep."):
            raise AssertionError("imported removed package: " + fullname)
sys.meta_path.insert(0, RejectRemovedPackage())
importlib.import_module({first!r})
import ascend_deepep
from ascend_deepep.backends.direct import api as _clos_adapter
from ascend_deepep.backends import direct as clos
for name in ("buffer", "elastic", "config", "_native", "event", "resources", "dtypes", "utils"):
    importlib.import_module("ascend_deepep.backends.direct." + name)
assert issubclass(_clos_adapter.Buffer, clos.Buffer)
assert issubclass(_clos_adapter.ElasticBuffer, clos.ElasticBuffer)
assert ascend_deepep.PermuteHandle is clos.PermuteHandle
assert ascend_deepep.ExpandHandle is clos.PermuteHandle
assert clos.Buffer.expand is clos.Buffer.permute
assert clos.Buffer.aggregate is clos.Buffer.unpermute
assert ascend_deepep.Config(num_sms=32).num_sms == 32
assert isinstance(object.__new__(clos.EPHandle), ascend_deepep.EPHandle)
assert not any(n == "deep_ep" or n.startswith("deep_ep.") for n in sys.modules)
"""
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stdout + result.stderr


def test_clos_adapter_operations_still_use_migrated_functions():
    pytest.importorskip("torch")
    from ascend_deepep.backends.direct import api as _clos_adapter
    from ascend_deepep.backends.direct import buffer, elastic

    for adapter, implementation in (
        (_clos_adapter.Buffer, buffer.Buffer),
        (_clos_adapter.ElasticBuffer, elastic.ElasticBuffer),
    ):
        for name in ("dispatch", "combine"):
            assert inspect.unwrap(getattr(adapter, name)) is inspect.unwrap(getattr(implementation, name))
        assert adapter.destroy is implementation.destroy


def test_old_pod_layout_import_is_same_module():
    old = importlib.import_module("ascend_deepep.buffers._elastic_layout")
    new = importlib.import_module("ascend_deepep.backends.mesh_clos._elastic_layout")
    assert old is new
