"""Ascend 950 (DAV_3510) UnifiedBus UBMEM runtime for DeepEP Engram.

Uses the SHMEM control plane (``ACLSHMEMX_INIT_WITH_UNIQUEID``, independent
``instance_id``, ``ACLSHMEM_DATA_OP_MTE``) to establish symmetric UBMEM
mappings and exports per-peer UBMEM virtual addresses via ``aclshmem_ptr`` for
one-sided AIV MTE2 remote reads. Scale-up domain discovery relies solely on
public AscendCL ``aclrtGetDeviceInfo`` attributes and OS ``boot_id`` (no
non-public ``AddressInfo``, HCOMM, or HCCL interfaces). Module import performs
no Torch, SDK, or device I/O.
"""

from __future__ import annotations

import contextlib
import ctypes
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import shutil
import subprocess
import threading
from threading import Lock
from typing import Any, Callable, Mapping, Optional, Sequence, Tuple
import uuid
import warnings

try:
    import fcntl
except ImportError:  # pragma: no cover - Windows host unit-test environments
    fcntl = None  # type: ignore[assignment]

ALLOCATION_ALIGNMENT = 2 * 1024 * 1024
MAX_SCALEUP_RANKS = 256
_INT32_MAX = (1 << 31) - 1
_UINT64_MAX = (1 << 64) - 1
_INVALID_SUPER_POD_ID = 0xFFFFFFFF
_INVALID_SERVER_ID = 0xFFFF
_RC_INSTANCE_ID_CONFLICT = -28
_RC_HUGE1G_UNSUPPORTED = -30
_MAX_ID_RESERVE_ATTEMPTS = 8
_NULL_PTR = ctypes.c_void_p(0)

_SHMEM_RUNTIME_LIBRARIES = (
    "libshmem_utils.so",
    "aclshmem_bootstrap_config_store.so",
    "aclshmem_bootstrap_uid.so",
    "libshmem.so",
)

_PACKAGE_ROOT = Path(__file__).resolve().parents[1]
_REPO_ROOT = _PACKAGE_ROOT.parent

_LOADED_UBMEM_LIBS: dict[str, ctypes.CDLL] = {}
_SHMEM_LIB_HANDLES: dict[str, ctypes.CDLL] = {}
_INSTANCES_LIB_HANDLE: Optional[ctypes.CDLL] = None
_UBMEM_LOAD_LOCK = Lock()
_JIT_CACHE_LOCK = Lock()


class MissingEngramJitCacheError(RuntimeError):
    """Raised when runtime JIT compilation is disabled and no cache entry matches."""


def align_up(value: int, alignment: int) -> int:
    """Round a nonnegative integer up to the nearest multiple of ``alignment``."""
    if value < 0 or alignment <= 0:
        raise ValueError("value must be >= 0 and alignment must be > 0")
    return ((value + alignment - 1) // alignment) * alignment


@dataclass(frozen=True)
class LocalScaleUpInfo:
    """Local Ascend 950 scale-up topology metadata from public AscendCL and OS boot ID."""

    super_pod_id: int = -1
    server_id: int = -1
    form_factor: int = -1
    host_boot_id: str = ""


@dataclass(frozen=True)
class ScaleUpTopology:
    """Resolved scale-up / scale-out domain geometry for a ProcessGroup."""

    rank: int
    world_size: int
    num_scaleup_ranks: int
    num_scaleout_ranks: int
    domain_start: int
    local_info: Optional[LocalScaleUpInfo] = None

    @property
    def scaleup_rank(self) -> int:
        return self.rank - self.domain_start

    @property
    def scaleout_rank(self) -> int:
        return self.rank // self.num_scaleup_ranks


@dataclass(frozen=True)
class AscendDeviceInfo:
    """Hardware attributes queried from CANN ``aclrtGetDeviceInfo``."""

    vec_cores: int
    cube_cores: int
    ub_bytes: int
    npu_arch: int


def is_engram_jit_disabled() -> bool:
    """Return True when runtime compilation of Engram artifacts is disabled."""
    raw = os.environ.get("DEEPEP_ENGRAM_JIT_DISABLE")
    if raw is None:
        raw = os.environ.get("DEEPEP_JIT_DISABLE", "")
    normalized = raw.strip().lower()
    if normalized in ("", "0", "false", "off", "no"):
        return False
    if normalized in ("1", "true", "on", "yes"):
        return True
    raise ValueError(f"DEEPEP_ENGRAM_JIT_DISABLE must be a boolean value, got {raw!r}")


def get_engram_jit_cache_dir() -> Path:
    """Return the local disk cache root for Engram runtime and kernel artifacts."""
    override = os.environ.get("DEEPEP_ENGRAM_CACHE_DIR") or os.environ.get("DEEPEP_JIT_CACHE_DIR")
    if override:
        return Path(override).expanduser().resolve()
    xdg = os.environ.get("XDG_CACHE_HOME")
    base = Path(xdg).expanduser() if xdg else (Path.home() / ".cache")
    return (base / "deep_ep" / "engram_jit").resolve()


def canonical_fingerprint(payload: Mapping[str, Any]) -> str:
    """Return a deterministic SHA-256 hex digest for a JSON-serializable mapping."""
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _is_valid_cache_entry(
    manifest_path: Path,
    artifact_path: Path,
    *,
    fingerprint: Optional[str] = None,
    output_filename: str,
    entry_points: Tuple[str, ...],
    fallback_fingerprint: Optional[str] = None,
) -> Optional[str]:
    """Return validated artifact SHA-256 hex digest if manifest & artifact match, else None."""
    if (fingerprint is None) == (fallback_fingerprint is None):
        return None
    if not manifest_path.is_file() or not artifact_path.is_file():
        return None
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(manifest, dict):
        return None
    manifest_fp = manifest.get("fingerprint")
    if not isinstance(manifest_fp, str) or len(manifest_fp) != 64:
        return None
    if fingerprint is not None:
        if manifest_fp != fingerprint:
            return None
    else:
        manifest_fb = manifest.get("fallback_fingerprint")
        if not isinstance(manifest_fb, str) or len(manifest_fb) != 64 or manifest_fb != fallback_fingerprint:
            return None
    if manifest.get("output_filename") != output_filename or manifest.get("entry_points") != list(entry_points):
        return None
    expected_sha = manifest.get("artifact_sha256")
    if not isinstance(expected_sha, str) or len(expected_sha) != 64:
        return None
    try:
        actual_sha = hashlib.sha256(artifact_path.read_bytes()).hexdigest()
    except OSError:
        return None
    return actual_sha if actual_sha == expected_sha else None


@contextlib.contextmanager
def _exclusive_file_lock(lock_path: Path):
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with _JIT_CACHE_LOCK:
        if fcntl is None:
            yield
            return
        with lock_path.open("a+", encoding="utf-8") as lock_file:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)


def _find_prewarmed_fallback_entry(
    bucket: Path,
    *,
    fallback_fingerprint: str,
    output_filename: str,
    entry_points: Tuple[str, ...],
) -> Optional[Path]:
    if not bucket.is_dir():
        return None
    matches: list[tuple[Path, str]] = []
    for child in sorted(bucket.iterdir()):
        if not child.is_dir() or child.name.startswith("."):
            continue
        manifest_path = child / "manifest.json"
        artifact_path = child / output_filename
        sha = _is_valid_cache_entry(
            manifest_path,
            artifact_path,
            fingerprint=None,
            fallback_fingerprint=fallback_fingerprint,
            output_filename=output_filename,
            entry_points=entry_points,
        )
        if sha is not None:
            matches.append((artifact_path, sha))
    if not matches:
        return None
    distinct_shas = {sha for _, sha in matches}
    if len(distinct_shas) > 1:
        raise MissingEngramJitCacheError(
            f"Ambiguous pre-warmed Engram JIT cache entries under {bucket} for fallback fingerprint "
            f"{fallback_fingerprint[:16]} ({len(matches)} entries with {len(distinct_shas)} distinct binaries)"
        )
    return matches[0][0]


def build_or_load_cached_so(
    *,
    namespace: str,
    fingerprint_payload: Mapping[str, Any],
    output_filename: str,
    entry_points: Sequence[str],
    compile_fn: Callable[[Path, Path], None],
    cache_root: Optional[Path] = None,
    fallback_fingerprint_payload: Optional[Mapping[str, Any]] = None,
    allow_fallback_lookup: bool = False,
) -> Path:
    """Return a validated cached shared object, compiling atomically on cache miss."""
    fingerprint = canonical_fingerprint(fingerprint_payload)
    fallback_fp = (
        canonical_fingerprint(fallback_fingerprint_payload) if fallback_fingerprint_payload is not None else None
    )
    entries = tuple(str(name) for name in entry_points)
    root = (cache_root or get_engram_jit_cache_dir()).resolve()
    bucket = root / namespace
    entry_dir = bucket / fingerprint[:24]
    artifact_path = entry_dir / output_filename
    manifest_path = entry_dir / "manifest.json"

    if (
        _is_valid_cache_entry(
            manifest_path,
            artifact_path,
            fingerprint=fingerprint,
            output_filename=output_filename,
            entry_points=entries,
        )
        is not None
    ):
        return artifact_path

    if is_engram_jit_disabled():
        if allow_fallback_lookup and fallback_fp is not None:
            matched = _find_prewarmed_fallback_entry(
                bucket,
                fallback_fingerprint=fallback_fp,
                output_filename=output_filename,
                entry_points=entries,
            )
            if matched is not None:
                return matched
        raise MissingEngramJitCacheError(
            f"Engram JIT compilation policy=disabled for {namespace}/{output_filename} "
            f"(fingerprint={fingerprint[:16]}, cache={entry_dir})"
        )

    lock_path = bucket / f"{fingerprint[:24]}.lock"
    with _exclusive_file_lock(lock_path):
        if (
            _is_valid_cache_entry(
                manifest_path,
                artifact_path,
                fingerprint=fingerprint,
                output_filename=output_filename,
                entry_points=entries,
            )
            is not None
        ):
            return artifact_path

        if is_engram_jit_disabled():
            if allow_fallback_lookup and fallback_fp is not None:
                matched = _find_prewarmed_fallback_entry(
                    bucket,
                    fallback_fingerprint=fallback_fp,
                    output_filename=output_filename,
                    entry_points=entries,
                )
                if matched is not None:
                    return matched
            raise MissingEngramJitCacheError(
                f"Engram JIT compilation policy=disabled for {namespace}/{output_filename} "
                f"(fingerprint={fingerprint[:16]}, cache={entry_dir})"
            )

        stage_dir = bucket / f".tmp-{fingerprint[:12]}-{os.getpid()}-{uuid.uuid4().hex[:8]}"
        stage_dir.mkdir(parents=True, exist_ok=True)
        staged_artifact = stage_dir / output_filename
        try:
            compile_fn(stage_dir, staged_artifact)
            if not staged_artifact.is_file():
                raise RuntimeError(f"JIT compiler did not produce expected artifact: {staged_artifact}")
            artifact_sha = hashlib.sha256(staged_artifact.read_bytes()).hexdigest()
            entry_dir.mkdir(parents=True, exist_ok=True)
            staged_log = stage_dir / "build.log"
            if staged_log.is_file():
                os.replace(staged_log, entry_dir / "build.log")
            os.replace(staged_artifact, artifact_path)
            manifest = {
                "schema_version": 1,
                "namespace": namespace,
                "fingerprint": fingerprint,
                "output_filename": output_filename,
                "entry_points": list(entries),
                "artifact_sha256": artifact_sha,
            }
            if fallback_fp is not None:
                manifest["fallback_fingerprint"] = fallback_fp
            staged_manifest = entry_dir / f".manifest-{os.getpid()}-{uuid.uuid4().hex[:8]}.json"
            staged_manifest.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            os.replace(staged_manifest, manifest_path)
            return artifact_path
        finally:
            shutil.rmtree(stage_dir, ignore_errors=True)


def _read_host_boot_id() -> str:
    try:
        return uuid.UUID(Path("/proc/sys/kernel/random/boot_id").read_text(encoding="utf-8").strip()).hex
    except (OSError, ValueError):
        return ""


def _normalize_super_pod_id(value: int) -> int:
    ival = int(value)
    return ival if 0 <= ival < _INVALID_SUPER_POD_ID else -1


def _normalize_server_id(value: int) -> int:
    ival = int(value)
    return ival if 0 <= ival < _INVALID_SERVER_ID else -1


def _resolve_peer_domain_ids(peer_infos: Sequence[LocalScaleUpInfo]) -> Tuple[str, ...]:
    # Two distinct hosts sharing identical (super_pod_id, server_id) indicate
    # unlinked standalone boxes reporting default hardware IDs (e.g. (0, 0)),
    # not distinct servers within one SuperPod; fall back to host-scoped domains.
    hosts_by_sp_srv: dict[Tuple[int, int], set[str]] = {}
    for info in peer_infos:
        sp = _normalize_super_pod_id(info.super_pod_id)
        srv = _normalize_server_id(info.server_id)
        if sp >= 0 and srv >= 0 and info.host_boot_id:
            hosts_by_sp_srv.setdefault((sp, srv), set()).add(info.host_boot_id)
    collided_super_pods = {sp for (sp, _srv), hosts in hosts_by_sp_srv.items() if len(hosts) > 1}

    domain_ids = []
    for info in peer_infos:
        sp = _normalize_super_pod_id(info.super_pod_id)
        srv = _normalize_server_id(info.server_id)
        if sp >= 0 and srv >= 0 and sp not in collided_super_pods:
            domain_ids.append(f"superpod:{sp}")
        elif info.host_boot_id:
            domain_ids.append(f"host:{info.host_boot_id}")
        else:
            domain_ids.append("local")
    return tuple(domain_ids)


def infer_scaleup_domain(peer_infos: Sequence[LocalScaleUpInfo]) -> Tuple[int, int]:
    """Infer ``(num_scaleout_ranks, num_scaleup_ranks)`` from per-rank topology info.

    Every contiguous block of ``num_scaleup_ranks`` ranks must share one
    resolved UB scale-up domain (SuperPod ID or standalone host ``boot_id``).
    """
    world_size = len(peer_infos)
    if world_size == 0:
        raise ValueError("peer_infos must be non-empty")
    if world_size == 1:
        return 1, 1

    domain_ids = _resolve_peer_domain_ids(peer_infos)
    counts: dict[str, int] = {}
    for dom_id in domain_ids:
        counts[dom_id] = counts.get(dom_id, 0) + 1

    num_scaleup = 0
    for count in counts.values():
        num_scaleup = math.gcd(num_scaleup, count)
    if num_scaleup <= 0 or world_size % num_scaleup != 0:
        raise RuntimeError(f"Failed to partition world_size={world_size} into uniform scale-up domains")
    if num_scaleup > MAX_SCALEUP_RANKS:
        raise RuntimeError(
            f"Resolved scale-up domain size {num_scaleup} exceeds MAX_SCALEUP_RANKS ({MAX_SCALEUP_RANKS})"
        )

    for begin in range(0, world_size, num_scaleup):
        anchor = domain_ids[begin]
        for rank in range(begin, begin + num_scaleup):
            if domain_ids[rank] != anchor:
                raise RuntimeError(
                    f"Group ranks [{begin}, {begin + num_scaleup}) do not share one "
                    f"scale-up domain ({anchor!r} vs {domain_ids[rank]!r})"
                )

    return world_size // num_scaleup, num_scaleup


def engram_source_dir() -> Path:
    """Locate ``csrc/engram`` (checkout) or ``deep_ep/_engram_src`` (installed wheel)."""
    candidates = [
        _REPO_ROOT / "csrc" / "engram",
        _PACKAGE_ROOT / "_engram_src",
    ]
    for path in candidates:
        if (path / "engram_fetch.hpp").is_file() and (path / "ubmem_runtime.cpp").is_file():
            return path
    raise FileNotFoundError(f"Missing DeepEP Engram C++ sources under {candidates[0]} or {candidates[1]}")


def _ubmem_source_path() -> Path:
    return engram_source_dir() / "ubmem_runtime.cpp"


def find_bisheng(cann_root: Path) -> Path:
    """Locate CANN ``bisheng`` under either CANN 9.3+ or CANN 9.2 layouts."""
    for candidate in (
        cann_root / "bin" / "bisheng",
        cann_root / "tools" / "bisheng_compiler" / "bin" / "bisheng",
    ):
        if candidate.is_file():
            return candidate
    raise RuntimeError(f"CANN bisheng compiler not found under {cann_root}")


def find_cann_root(cann_root: Optional[str] = None) -> Path:
    """Locate the installed CANN root containing public AscendCL headers/lib64 and bisheng."""
    candidates = []
    if cann_root:
        candidates.append(Path(cann_root))
    for env_key in ("ASCEND_HOME_PATH", "ASCEND_TOOLKIT_HOME"):
        val = os.environ.get(env_key)
        if val:
            candidates.append(Path(val))
    candidates.append(Path("/usr/local/Ascend/ascend-toolkit/latest"))
    ascend_base = Path("/usr/local/Ascend")
    if ascend_base.is_dir():
        for entry in sorted(ascend_base.glob("cann*"), reverse=True):
            candidates.append(entry)

    for root in candidates:
        resolved = root.resolve() if root.exists() else root
        if (resolved / "bin" / "bisheng").is_file() or (
            resolved / "tools" / "bisheng_compiler" / "bin" / "bisheng"
        ).is_file():
            return resolved
        arch_dir = resolved / f"{platform.machine()}-linux"
        if (arch_dir / "lib64" / "libascendcl.so").is_file() or (resolved / "lib64" / "libascendcl.so").is_file():
            return resolved
    raise RuntimeError(
        "Could not locate CANN installation with AscendCL/bisheng; set ASCEND_HOME_PATH or pass cann_root"
    )


def cann_arch_paths(cann_root: Path) -> Tuple[Path, Path]:
    """Return ``(include_dir, lib64_dir)`` for a CANN root."""
    arch_prefix = cann_root / f"{platform.machine()}-linux"
    inc = arch_prefix / "include" if (arch_prefix / "include").is_dir() else cann_root / "include"
    lib = arch_prefix / "lib64" if (arch_prefix / "lib64").is_dir() else cann_root / "lib64"
    if not (lib / "libascendcl.so").is_file():
        raise RuntimeError(f"CANN lib64 directory lacks libascendcl.so: {lib}")
    return inc, lib


def cann_asc_include_dir(cann_root: Path) -> Path:
    """Locate the CANN Ascend C include directory containing ``kernel_operator.h``."""
    arch_prefix = cann_root / f"{platform.machine()}-linux"
    for candidate in (
        arch_prefix / "asc" / "include",
        cann_root / "asc" / "include",
        arch_prefix / "tikcpp" / "tikcfw",
        cann_root / "compiler" / "tikcpp" / "tikcfw",
    ):
        if (candidate / "kernel_operator.h").is_file():
            return candidate
    raise RuntimeError(f"Could not locate CANN Ascend C kernel_operator.h under {cann_root}")


def find_shmem_paths(shmem_root: Optional[str] = None) -> Tuple[Path, Path]:
    """Locate ``(include_dir, lib_dir)`` for the installed ACLSHMEM SDK."""
    candidates: list[Tuple[Path, Path]] = []
    if shmem_root:
        root = Path(shmem_root)
        candidates.append((root / "include", root / "lib"))
    for env_key in ("DEEPEP_SHMEM_ROOT", "SHMEM_ROOT"):
        val = os.environ.get(env_key)
        if val:
            root = Path(val)
            candidates.append((root / "include", root / "lib"))
    default_repo_shmem = _REPO_ROOT / "third-party" / "shmem" / "install" / "shmem"
    candidates.append((default_repo_shmem / "include", default_repo_shmem / "lib"))
    candidates.append((_PACKAGE_ROOT / "_kernel_src" / "shmem" / "include", _PACKAGE_ROOT / ".libs"))

    for inc_dir, lib_dir in candidates:
        if (inc_dir / "host" / "init" / "shmem_host_init.h").is_file() and (lib_dir / "libshmem.so").is_file():
            return inc_dir.resolve(), lib_dir.resolve()
    raise RuntimeError(
        "Could not locate ACLSHMEM SDK (host/init/shmem_host_init.h and libshmem.so); "
        "set SHMEM_ROOT or run scripts/build_shmem.py"
    )


def _preload_instances_and_shmem(
    shmem_lib_dir: Optional[Path] = None,
    *,
    preload_instances: bool = True,
) -> None:
    """Preload DeepEP's bundled SHMEM closure and shared instance registry when present."""
    global _INSTANCES_LIB_HANDLE

    build_info_path = _PACKAGE_ROOT / "_build_info.json"
    bundled_libs = _PACKAGE_ROOT / ".libs"
    used_bundled = False
    if build_info_path.is_file() and bundled_libs.is_dir():
        info = json.loads(build_info_path.read_text(encoding="utf-8"))
        if "shmem_runtime" in info:
            from .. import _native

            _native._load_bundled_shmem(_PACKAGE_ROOT, info)
            _native._preload_dynamic_device_libraries(_PACKAGE_ROOT, info)
            used_bundled = True

    if not used_bundled and shmem_lib_dir is not None:
        for name in _SHMEM_RUNTIME_LIBRARIES:
            lib_path = shmem_lib_dir / name
            if not lib_path.is_file():
                if name == "libshmem.so":
                    raise RuntimeError(f"Missing SHMEM library: {lib_path}")
                continue
            key = str(lib_path.resolve())
            if key not in _SHMEM_LIB_HANDLES:
                mode = ctypes.RTLD_LOCAL if name.startswith("aclshmem_bootstrap_") else ctypes.RTLD_GLOBAL
                _SHMEM_LIB_HANDLES[key] = ctypes.CDLL(key, mode=mode)

    if preload_instances:
        instances_so = _PACKAGE_ROOT / "libdeepep_instances.so"
        if instances_so.is_file() and _INSTANCES_LIB_HANDLE is None:
            _INSTANCES_LIB_HANDLE = ctypes.CDLL(str(instances_so), mode=ctypes.RTLD_GLOBAL)


def _bind_ubmem_symbols(lib: ctypes.CDLL) -> ctypes.CDLL:
    c_void_p = ctypes.c_void_p
    c_int32 = ctypes.c_int32
    c_int64 = ctypes.c_int64
    c_uint32 = ctypes.c_uint32
    c_uint64 = ctypes.c_uint64
    c_char_p = ctypes.c_char_p

    lib.deepep_ubmem_last_error.argtypes = []
    lib.deepep_ubmem_last_error.restype = c_char_p

    lib.deepep_ubmem_unique_id_size.argtypes = []
    lib.deepep_ubmem_unique_id_size.restype = c_uint32

    if hasattr(lib, "deepep_ubmem_free_instance_mask"):
        lib.deepep_ubmem_free_instance_mask.argtypes = [ctypes.POINTER(c_uint64), ctypes.POINTER(c_uint64)]
        lib.deepep_ubmem_free_instance_mask.restype = c_int32
    if hasattr(lib, "deepep_ubmem_reserve_instance_id"):
        lib.deepep_ubmem_reserve_instance_id.argtypes = [c_int32]
        lib.deepep_ubmem_reserve_instance_id.restype = c_int32
    if hasattr(lib, "deepep_ubmem_release_instance_id"):
        lib.deepep_ubmem_release_instance_id.argtypes = [c_int32]
        lib.deepep_ubmem_release_instance_id.restype = c_int32

    lib.deepep_ubmem_get_unique_id.argtypes = [c_void_p, ctypes.POINTER(c_uint32)]
    lib.deepep_ubmem_get_unique_id.restype = c_int32

    lib.deepep_ubmem_get_device_info.argtypes = [
        c_int32,
        ctypes.POINTER(c_int32),
        ctypes.POINTER(c_int32),
        ctypes.POINTER(c_int64),
        ctypes.POINTER(c_int32),
    ]
    lib.deepep_ubmem_get_device_info.restype = c_int32

    lib.deepep_ubmem_get_topology_attrs.argtypes = [
        c_int32,
        ctypes.POINTER(c_int64),
        ctypes.POINTER(c_int64),
        ctypes.POINTER(c_int64),
    ]
    lib.deepep_ubmem_get_topology_attrs.restype = c_int32

    lib.deepep_ubmem_alloc_huge1g_backing.argtypes = [c_int32, c_uint64, ctypes.POINTER(c_void_p)]
    lib.deepep_ubmem_alloc_huge1g_backing.restype = c_int32

    lib.deepep_ubmem_free_huge1g_backing_ref.argtypes = [ctypes.POINTER(c_void_p)]
    lib.deepep_ubmem_free_huge1g_backing_ref.restype = c_int32

    lib.deepep_ubmem_create_domain.argtypes = [
        c_int32,
        c_uint64,
        c_int32,
        c_int32,
        c_void_p,
        c_uint32,
        c_int32,
        ctypes.POINTER(c_void_p),
        c_int32,
        c_int32,
        ctypes.POINTER(c_uint64),
        ctypes.POINTER(c_uint64),
        ctypes.POINTER(c_int32),
        ctypes.POINTER(c_int32),
        ctypes.POINTER(c_void_p),
    ]
    lib.deepep_ubmem_create_domain.restype = c_int32

    lib.deepep_ubmem_memcpy_d2d.argtypes = [c_void_p, c_void_p, c_uint64, c_void_p]
    lib.deepep_ubmem_memcpy_d2d.restype = c_int32

    lib.deepep_ubmem_flush_l2.argtypes = []
    lib.deepep_ubmem_flush_l2.restype = c_int32

    lib.deepep_ubmem_get_device_ptrs.argtypes = [
        c_void_p,
        ctypes.POINTER(c_uint64),
        ctypes.POINTER(c_uint64),
    ]
    lib.deepep_ubmem_get_device_ptrs.restype = c_int32

    lib.deepep_ubmem_check_error.argtypes = [c_void_p, c_int32, ctypes.POINTER(c_int32)]
    lib.deepep_ubmem_check_error.restype = c_int32

    lib.deepep_ubmem_destroy_domain.argtypes = [c_void_p]
    lib.deepep_ubmem_destroy_domain.restype = c_int32

    if hasattr(lib, "deepep_ubmem_destroy_domain_ref"):
        lib.deepep_ubmem_destroy_domain_ref.argtypes = [ctypes.POINTER(c_void_p)]
        lib.deepep_ubmem_destroy_domain_ref.restype = c_int32
    if hasattr(lib, "deepep_ubmem_abort_domain_ref"):
        lib.deepep_ubmem_abort_domain_ref.argtypes = [ctypes.POINTER(c_void_p)]
        lib.deepep_ubmem_abort_domain_ref.restype = c_int32
    return lib


_COMPILER_SHA256_CACHE: dict[tuple[str, int, int, int, int], str] = {}


def _file_sha256_cached(path: Path, size: int, mtime_ns: int, ino: int = 0, ctime_ns: int = 0) -> Optional[str]:
    key = (str(path), size, mtime_ns, ino, ctime_ns)
    cached = _COMPILER_SHA256_CACHE.get(key)
    if cached is not None:
        return cached
    try:
        h = hashlib.sha256()
        with path.open("rb") as f:
            while True:
                chunk = f.read(1 << 20)
                if not chunk:
                    break
                h.update(chunk)
        digest = h.hexdigest()
        _COMPILER_SHA256_CACHE[key] = digest
        return digest
    except OSError:
        return None


def toolchain_identity(cann_root: Path, compiler: Optional[Path] = None) -> dict[str, Any]:
    """Build a deterministic fingerprint of the active CANN and compiler toolchain."""
    resolved_cann = cann_root.resolve()
    version_digests: dict[str, str] = {}
    for rel in (
        "version.cfg",
        "compiler/version.info",
        "opp/version.info",
        "aarch64-linux/ascend_toolkit_install.info",
        "x86_64-linux/ascend_toolkit_install.info",
    ):
        candidate = resolved_cann / rel
        if candidate.is_file():
            try:
                version_digests[rel] = hashlib.sha256(candidate.read_bytes()).hexdigest()
            except OSError:
                pass

    compiler_info: dict[str, Any] = {}
    if compiler is not None:
        resolved_cc = compiler.resolve()
        compiler_info["path"] = str(resolved_cc)
        try:
            st = resolved_cc.stat()
            size = int(st.st_size)
            mtime_ns = int(st.st_mtime_ns)
            ino = int(getattr(st, "st_ino", 0))
            ctime_ns = int(getattr(st, "st_ctime_ns", 0))
            compiler_info["size"] = size
            compiler_info["mtime_ns"] = mtime_ns
            digest = _file_sha256_cached(resolved_cc, size, mtime_ns, ino, ctime_ns)
            if digest is not None:
                compiler_info["sha256"] = digest
        except OSError:
            pass

    return {
        "cann_resolved": str(resolved_cann),
        "version_digests": version_digests,
        "compiler": compiler_info,
    }


def _resolve_host_cxx() -> Optional[Path]:
    cxx = os.environ.get("CXX") or shutil.which("g++") or shutil.which("c++")
    if cxx is None:
        return None
    resolved = shutil.which(cxx) or cxx
    path = Path(resolved)
    return path if path.is_file() else None


def _ubmem_runtime_fingerprint_payload(
    cann_root: Path,
    src_path: Path,
    inc_dir: Path,
    lib_dir: Path,
    shmem_inc: Path,
    shmem_lib: Path,
    compiler: Optional[Path] = None,
    *,
    has_instances: bool = False,
    instances_hdr: Optional[Path] = None,
) -> dict[str, Any]:
    shmem_hdr = shmem_inc / "host" / "init" / "shmem_host_init.h"
    shmem_hdr_sha = hashlib.sha256(shmem_hdr.read_bytes()).hexdigest() if shmem_hdr.is_file() else ""
    instances_hdr_sha = (
        hashlib.sha256(instances_hdr.read_bytes()).hexdigest()
        if (has_instances and instances_hdr is not None and instances_hdr.is_file())
        else ""
    )
    return {
        "component": "engram_ubmem_shmem_runtime",
        "version": 4,
        "machine": platform.machine(),
        "cann_root": str(cann_root),
        "inc_dir": str(inc_dir),
        "lib_dir": str(lib_dir),
        "shmem_inc": str(shmem_inc),
        "shmem_lib": str(shmem_lib),
        "shmem_hdr_sha256": shmem_hdr_sha,
        "has_instances": bool(has_instances),
        "instances_hdr_sha256": instances_hdr_sha,
        "toolchain": toolchain_identity(cann_root, compiler),
        "source_sha256": hashlib.sha256(src_path.read_bytes()).hexdigest(),
        "driver_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }


def _npu_device_guard(user_dev_id: int):
    try:
        import torch
    except ImportError:
        return contextlib.nullcontext()
    npu_mod = getattr(torch, "npu", None)
    dev_ctx = getattr(npu_mod, "device", None)
    if not callable(dev_ctx):
        return contextlib.nullcontext()
    return dev_ctx(int(user_dev_id))


def _is_default_cann_root(cann_root: Optional[str]) -> bool:
    if cann_root is None:
        return True
    try:
        return Path(cann_root).resolve() == find_cann_root(None).resolve()
    except RuntimeError:
        return False


def load_ubmem_runtime(cann_root: Optional[str] = None, shmem_root: Optional[str] = None) -> ctypes.CDLL:
    """Load prebuilt ``deep_ep/libdeepep_ubmem.so`` or JIT-compile on demand."""
    prebuilt = _PACKAGE_ROOT / "libdeepep_ubmem.so"
    if shmem_root is None and _is_default_cann_root(cann_root) and prebuilt.is_file():
        key = f"prebuilt:{prebuilt.resolve()}"
        lib = _LOADED_UBMEM_LIBS.get(key)
        if lib is not None:
            return lib
        with _UBMEM_LOAD_LOCK:
            lib = _LOADED_UBMEM_LIBS.get(key)
            if lib is not None:
                return lib
            _preload_instances_and_shmem(preload_instances=False)
            lib = _bind_ubmem_symbols(ctypes.CDLL(str(prebuilt)))
            _LOADED_UBMEM_LIBS[key] = lib
            return lib

    cann = find_cann_root(cann_root)
    cxx_path = _resolve_host_cxx()
    src_path = _ubmem_source_path()
    inc_dir, lib_dir = cann_arch_paths(cann)
    shmem_inc, shmem_lib = find_shmem_paths(shmem_root)
    instances_so = _PACKAGE_ROOT / "libdeepep_instances.so"
    instances_hdr = _REPO_ROOT / "csrc" / "runtime" / "instances.hpp"
    has_instances = instances_so.is_file() and instances_hdr.is_file()
    payload = _ubmem_runtime_fingerprint_payload(
        cann,
        src_path,
        inc_dir,
        lib_dir,
        shmem_inc,
        shmem_lib,
        cxx_path,
        has_instances=has_instances,
        instances_hdr=instances_hdr,
    )
    fallback_payload = _ubmem_runtime_fingerprint_payload(
        cann,
        src_path,
        inc_dir,
        lib_dir,
        shmem_inc,
        shmem_lib,
        None,
        has_instances=has_instances,
        instances_hdr=instances_hdr,
    )
    cache_key = canonical_fingerprint(payload)
    lib = _LOADED_UBMEM_LIBS.get(cache_key)
    if lib is not None:
        return lib

    with _UBMEM_LOAD_LOCK:
        lib = _LOADED_UBMEM_LIBS.get(cache_key)
        if lib is not None:
            return lib

        def _compile(stage_dir: Path, out_path: Path) -> None:
            if cxx_path is None:
                raise RuntimeError("Building DeepEP Engram UBMEM runtime requires g++ or c++")
            cmd = [
                str(cxx_path),
                "-std=c++17",
                "-O3",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-fPIC",
                "-shared",
                f"-I{inc_dir}",
                f"-I{inc_dir / 'acl'}",
                f"-I{shmem_inc}",
            ]
            if has_instances:
                cmd.extend(["-DDEEPEP_ENGRAM_HAS_INSTANCES=1", f"-I{_REPO_ROOT / 'csrc'}"])
            cmd.extend(
                [
                    str(src_path),
                    "-o",
                    str(out_path),
                    f"-L{lib_dir}",
                    f"-L{shmem_lib}",
                ]
            )
            if has_instances:
                cmd.extend([f"-L{_PACKAGE_ROOT}", "-ldeepep_instances"])
            cmd.extend(
                [
                    "-lascendcl",
                    "-lshmem",
                    "-ldl",
                    f"-Wl,-rpath,{lib_dir}",
                    f"-Wl,-rpath,{shmem_lib}",
                ]
            )
            if has_instances:
                cmd.append(f"-Wl,-rpath,{_PACKAGE_ROOT}")
            res = subprocess.run(cmd, capture_output=True, text=True, check=False)
            (stage_dir / "build.log").write_text(
                f"cmd: {' '.join(cmd)}\nstdout:\n{res.stdout}\nstderr:\n{res.stderr}\n",
                encoding="utf-8",
            )
            if res.returncode != 0:
                out_path.unlink(missing_ok=True)
                raise RuntimeError(
                    f"Failed to compile DeepEP Engram UBMEM runtime:\n"
                    f"cmd: {' '.join(cmd)}\nstdout:\n{res.stdout}\nstderr:\n{res.stderr}"
                )

        so_path = build_or_load_cached_so(
            namespace="ubmem_runtime",
            fingerprint_payload=payload,
            fallback_fingerprint_payload=fallback_payload,
            allow_fallback_lookup=(cxx_path is None),
            output_filename="libdeepep_ubmem.so",
            entry_points=("deepep_ubmem_create_domain",),
            compile_fn=_compile,
        )
        _preload_instances_and_shmem(shmem_lib, preload_instances=not has_instances)
        lib = _bind_ubmem_symbols(ctypes.CDLL(str(so_path)))
        _LOADED_UBMEM_LIBS[cache_key] = lib
        return lib


def _check_rc(lib: ctypes.CDLL, rc: int, action: str) -> None:
    if rc != 0:
        err = lib.deepep_ubmem_last_error()
        detail = err.decode("utf-8", errors="replace") if err else f"rc={rc}"
        raise RuntimeError(f"{action} failed ({rc}): {detail}")


def query_device_info(user_dev_id: Optional[int] = None, cann_root: Optional[str] = None) -> AscendDeviceInfo:
    """Query Ascend NPU vector cores, cube cores, UB bytes, and arch via CANN ACL."""
    import torch

    if user_dev_id is None:
        user_dev_id = int(torch.npu.current_device())
    lib = load_ubmem_runtime(cann_root)
    vec = ctypes.c_int32(0)
    cube = ctypes.c_int32(0)
    ub = ctypes.c_int64(0)
    arch = ctypes.c_int32(0)
    rc = lib.deepep_ubmem_get_device_info(
        int(user_dev_id), ctypes.byref(vec), ctypes.byref(cube), ctypes.byref(ub), ctypes.byref(arch)
    )
    _check_rc(lib, rc, "deepep_ubmem_get_device_info")
    return AscendDeviceInfo(
        vec_cores=int(vec.value),
        cube_cores=int(cube.value),
        ub_bytes=int(ub.value),
        npu_arch=int(arch.value),
    )


def query_local_scaleup_info(user_dev_id: Optional[int] = None, cann_root: Optional[str] = None) -> LocalScaleUpInfo:
    """Query local scale-up attributes via public ``aclrtGetDeviceInfo`` and OS boot ID."""
    import torch

    if user_dev_id is None:
        user_dev_id = int(torch.npu.current_device())
    lib = load_ubmem_runtime(cann_root)
    super_pod_id = ctypes.c_int64(-1)
    server_id = ctypes.c_int64(-1)
    form_factor = ctypes.c_int64(-1)
    rc = lib.deepep_ubmem_get_topology_attrs(
        int(user_dev_id),
        ctypes.byref(super_pod_id),
        ctypes.byref(server_id),
        ctypes.byref(form_factor),
    )
    _check_rc(lib, rc, "deepep_ubmem_get_topology_attrs")
    return LocalScaleUpInfo(
        super_pod_id=_normalize_super_pod_id(int(super_pod_id.value)),
        server_id=_normalize_server_id(int(server_id.value)),
        form_factor=int(form_factor.value),
        host_boot_id=_read_host_boot_id(),
    )


def discover_scaleup_topology(
    group=None,
    *,
    user_dev_id: Optional[int] = None,
    cann_root: Optional[str] = None,
) -> ScaleUpTopology:
    """Discover the UB scale-up domain geometry across ``group``."""
    import torch.distributed as dist

    if group is None:
        return ScaleUpTopology(
            rank=0, world_size=1, num_scaleup_ranks=1, num_scaleout_ranks=1, domain_start=0, local_info=None
        )
    world_size = dist.get_world_size(group=group)
    rank = dist.get_rank(group=group)
    if world_size == 1:
        return ScaleUpTopology(
            rank=0, world_size=1, num_scaleup_ranks=1, num_scaleout_ranks=1, domain_start=0, local_info=None
        )

    local_info: Optional[LocalScaleUpInfo] = None
    local_err = ""
    try:
        local_info = query_local_scaleup_info(user_dev_id=user_dev_id, cann_root=cann_root)
    except Exception as exc:
        local_err = str(exc)

    payload = (
        (local_info.super_pod_id, local_info.server_id, local_info.form_factor, local_info.host_boot_id, local_err)
        if local_info is not None
        else (-1, -1, -1, "", local_err)
    )
    gathered = [None] * world_size
    dist.all_gather_object(gathered, payload, group=group)

    errors = [f"rank {r}: {item[4]}" for r, item in enumerate(gathered) if item[4]]
    if errors:
        raise RuntimeError("Scale-up topology discovery failed: " + "; ".join(errors))

    peer_infos = [
        LocalScaleUpInfo(
            super_pod_id=int(item[0]),
            server_id=int(item[1]),
            form_factor=int(item[2]),
            host_boot_id=str(item[3]),
        )
        for item in gathered
    ]
    num_scaleout, num_scaleup = infer_scaleup_domain(peer_infos)
    domain_start = (rank // num_scaleup) * num_scaleup
    return ScaleUpTopology(
        rank=rank,
        world_size=world_size,
        num_scaleup_ranks=num_scaleup,
        num_scaleout_ranks=num_scaleout,
        domain_start=domain_start,
        local_info=peer_infos[rank],
    )


class UbMemDomain:
    """Ascend 950 symmetric UBMEM domain built on SHMEM control plane + MTE data plane.

    For single-rank domains (``num_scaleup_ranks == 1``), allocates a local
    AscendCL HBM buffer without initializing SHMEM. For multi-rank scale-up
    domains (``num_scaleup_ranks >= 2``), reserves an independent SHMEM
    ``instance_id``, bootstraps with ``ACLSHMEMX_INIT_WITH_UNIQUEID`` and
    ``ACLSHMEM_DATA_OP_MTE`` (preferring 1 GiB huge pages via
    ``aclshmemx_init_attr_with_buffers`` with symmetric 2 MiB fallback), and
    publishes device-side ``peer_ptrs`` from ``aclshmem_ptr`` for one-sided AIV
    MTE2 remote reads.
    """

    def __init__(
        self,
        num_bytes: int,
        group=None,
        *,
        prefer_huge1g_page: bool = True,
        timeout_secs: int = 120,
        user_dev_id: Optional[int] = None,
        cann_root: Optional[str] = None,
        shmem_root: Optional[str] = None,
    ) -> None:
        import torch
        import torch.distributed as dist

        num_bytes_int = int(num_bytes)
        if num_bytes_int <= 0 or num_bytes_int > _UINT64_MAX or num_bytes_int % ALLOCATION_ALIGNMENT != 0:
            raise ValueError(
                f"num_bytes must be a positive multiple of {ALLOCATION_ALIGNMENT} within uint64 range, got {num_bytes}"
            )
        timeout_int = int(timeout_secs)
        if timeout_int <= 0 or timeout_int > _INT32_MAX:
            raise ValueError(f"timeout_secs must be in [1, {_INT32_MAX}], got {timeout_secs}")

        self.group = group
        self.cann_root = str(find_cann_root(cann_root))
        self.shmem_root = str(Path(shmem_root).resolve()) if shmem_root else None
        self._lib = load_ubmem_runtime(cann_root=cann_root, shmem_root=shmem_root)
        self.user_dev_id = int(torch.npu.current_device()) if user_dev_id is None else int(user_dev_id)
        with _npu_device_guard(self.user_dev_id):
            self.device_info = query_device_info(self.user_dev_id, self.cann_root)
            self.topology = discover_scaleup_topology(group, user_dev_id=self.user_dev_id, cann_root=self.cann_root)
        self.num_bytes = num_bytes_int
        self._destroy_lock = threading.Lock()
        self._usable = True
        self._destroyed = False
        self._ready = False
        self._peers_connected = False
        self._barrier_done = False
        self._post_sync_done = False
        self._warned_non_collective = False
        self._ctx = ctypes.c_void_p(0)
        self._base_ptr = ctypes.c_void_p(0)
        self.used_huge1g_page = False
        self.instance_id: Optional[int] = None
        self.peer_ptrs: Tuple[int, ...] = ()
        self.peer_ptrs_dev: int = 0
        self.error_status_dev: int = 0

        num_su = self.topology.num_scaleup_ranks
        self.comm_backend = "single" if num_su == 1 else "shmem"

        huge_backing = ctypes.c_void_p(0)
        prereserved_id: Optional[int] = None
        try:
            with _npu_device_guard(self.user_dev_id):
                base_ptr_out = ctypes.c_uint64(0)
                peer_ptrs_out = (ctypes.c_uint64 * num_su)()
                used_1g = ctypes.c_int32(0)
                inst_id = ctypes.c_int32(-1)

                if self.comm_backend == "single":
                    rc = self._lib.deepep_ubmem_create_domain(
                        ctypes.c_int32(self.user_dev_id),
                        ctypes.c_uint64(self.num_bytes),
                        ctypes.c_int32(0),
                        ctypes.c_int32(1),
                        None,
                        ctypes.c_uint32(0),
                        ctypes.c_int32(1 if prefer_huge1g_page else 0),
                        None,
                        ctypes.c_int32(timeout_int),
                        ctypes.c_int32(-1),
                        ctypes.byref(base_ptr_out),
                        peer_ptrs_out,
                        ctypes.byref(used_1g),
                        ctypes.byref(inst_id),
                        ctypes.byref(self._ctx),
                    )
                    _check_rc(self._lib, rc, "deepep_ubmem_create_domain(single)")
                    ptrs_dev = ctypes.c_uint64(0)
                    err_dev = ctypes.c_uint64(0)
                    rc = self._lib.deepep_ubmem_get_device_ptrs(
                        self._ctx, ctypes.byref(ptrs_dev), ctypes.byref(err_dev)
                    )
                    _check_rc(self._lib, rc, "deepep_ubmem_get_device_ptrs")
                    self.peer_ptrs_dev = int(ptrs_dev.value)
                    self.error_status_dev = int(err_dev.value)
                else:
                    if group is None:
                        raise RuntimeError("Multi-rank SHMEM UBMEM domain requires a torch.distributed ProcessGroup")
                    uid_size = int(self._lib.deepep_ubmem_unique_id_size())
                    if uid_size <= 0:
                        raise RuntimeError(f"Invalid SHMEM unique ID size: {uid_size}")

                    def _local_free_instance_mask() -> Tuple[int, int]:
                        mask_fn = getattr(self._lib, "deepep_ubmem_free_instance_mask", None)
                        if not callable(mask_fn):
                            return _UINT64_MAX, _UINT64_MAX
                        lo = ctypes.c_uint64(0)
                        hi = ctypes.c_uint64(0)
                        rc_m = mask_fn(ctypes.byref(lo), ctypes.byref(hi))
                        _check_rc(self._lib, rc_m, "deepep_ubmem_free_instance_mask")
                        return int(lo.value), int(hi.value)

                    def _select_highest_common_instance_id(masks: Sequence[Tuple[int, int]]) -> int:
                        common_lo = _UINT64_MAX
                        common_hi = _UINT64_MAX
                        for lo, hi in masks:
                            common_lo &= int(lo)
                            common_hi &= int(hi)
                        for bit in range(63, -1, -1):
                            if (common_hi >> bit) & 1:
                                return 64 + bit
                        for bit in range(63, -1, -1):
                            if (common_lo >> bit) & 1:
                                return bit
                        raise RuntimeError("No common free DeepEP SHMEM instance ID is available across the domain")

                    def _gather_domain_uid(
                        include_huge1g_vote: bool, *, active_domain: bool = True
                    ) -> Tuple[bytes, bool, int]:
                        local_uid = b""
                        local_err = ""
                        free_lo, free_hi = 0, 0
                        if active_domain:
                            try:
                                free_lo, free_hi = _local_free_instance_mask()
                            except Exception as exc:
                                local_err = str(exc)
                            if not local_err and self.topology.scaleup_rank == 0:
                                uid_buf = ctypes.create_string_buffer(uid_size)
                                uid_len = ctypes.c_uint32(uid_size)
                                rc_uid = self._lib.deepep_ubmem_get_unique_id(uid_buf, ctypes.byref(uid_len))
                                if rc_uid != 0:
                                    err = self._lib.deepep_ubmem_last_error()
                                    local_err = err.decode("utf-8", errors="replace") if err else f"rc={rc_uid}"
                                else:
                                    local_uid = bytes(uid_buf.raw[: int(uid_len.value)])
                        gathered: list[Any] = [None] * self.topology.world_size
                        dist.all_gather_object(
                            gathered,
                            (local_uid, local_err, bool(include_huge1g_vote), free_lo, free_hi, bool(active_domain)),
                            group=group,
                        )
                        all_1g = all(bool(gathered[r][2]) for r in range(self.topology.world_size))
                        start = self.topology.domain_start
                        domain_errs: list[str] = []
                        my_uid = b""
                        my_chosen_id = -1
                        for b in range(0, self.topology.world_size, num_su):
                            dom_active = any(
                                (bool(gathered[r][5]) if len(gathered[r]) >= 6 else True) for r in range(b, b + num_su)
                            )
                            if not dom_active:
                                continue
                            anchor_uid = gathered[b][0]
                            anchor_err = gathered[b][1]
                            if anchor_err:
                                domain_errs.append(
                                    f"SHMEM unique ID creation failed on domain anchor rank {b}: {anchor_err}"
                                )
                                continue
                            peer_errs = [
                                f"rank {r}: {gathered[r][1]}" for r in range(b + 1, b + num_su) if gathered[r][1]
                            ]
                            if peer_errs:
                                domain_errs.extend(peer_errs)
                                continue
                            if not isinstance(anchor_uid, (bytes, bytearray)) or len(anchor_uid) != uid_size:
                                got_desc = (
                                    len(anchor_uid)
                                    if isinstance(anchor_uid, (bytes, bytearray))
                                    else type(anchor_uid).__name__
                                )
                                domain_errs.append(
                                    f"Malformed SHMEM unique ID from domain anchor rank {b}: "
                                    f"expected {uid_size} bytes, got {got_desc}"
                                )
                                continue
                            dom_masks = [(gathered[r][3], gathered[r][4]) for r in range(b, b + num_su)]
                            try:
                                dom_chosen = _select_highest_common_instance_id(dom_masks)
                            except RuntimeError as exc:
                                domain_errs.append(f"domain anchor rank {b}: {exc}")
                                continue
                            if b == start:
                                my_uid = bytes(anchor_uid)
                                my_chosen_id = dom_chosen
                        if domain_errs:
                            raise RuntimeError("; ".join(domain_errs))
                        if not active_domain:
                            return b"", all_1g, -1
                        return my_uid, all_1g, my_chosen_id

                    def _negotiate_and_reserve_domain(
                        include_huge1g_vote: bool, *, active_domain: bool = True
                    ) -> Tuple[bytes, bool, int, Optional[int]]:
                        reserve_fn = getattr(self._lib, "deepep_ubmem_reserve_instance_id", None)
                        release_fn = getattr(self._lib, "deepep_ubmem_release_instance_id", None)
                        if not (callable(reserve_fn) and callable(release_fn)):
                            uid_b, all_1g_v, chosen = _gather_domain_uid(
                                include_huge1g_vote, active_domain=active_domain
                            )
                            return uid_b, all_1g_v, chosen, None

                        my_locked: Optional[Tuple[bytes, bool, int, Optional[int]]] = None
                        need_this_domain = active_domain
                        pending_rel_err = ""
                        try:
                            for _attempt in range(_MAX_ID_RESERVE_ATTEMPTS):
                                uid_b, all_1g_v, chosen = _gather_domain_uid(
                                    include_huge1g_vote, active_domain=need_this_domain
                                )
                                local_reserved = False
                                local_conflict = False
                                local_res_err = pending_rel_err
                                pending_rel_err = ""
                                try:
                                    if need_this_domain and not local_res_err:
                                        rc_res = int(reserve_fn(ctypes.c_int32(chosen)))
                                        if rc_res == 0:
                                            local_reserved = True
                                        elif rc_res == _RC_INSTANCE_ID_CONFLICT:
                                            local_conflict = True
                                        else:
                                            err = self._lib.deepep_ubmem_last_error()
                                            detail = err.decode("utf-8", errors="replace") if err else f"rc={rc_res}"
                                            local_res_err = (
                                                f"deepep_ubmem_reserve_instance_id({chosen}) failed ({rc_res}): "
                                                f"{detail}"
                                            )
                                    res_votes: list[Any] = [None] * self.topology.world_size
                                    dist.all_gather_object(
                                        res_votes,
                                        (need_this_domain, local_reserved, local_conflict, local_res_err),
                                        group=group,
                                    )
                                except Exception:
                                    if local_reserved:
                                        with contextlib.suppress(Exception):
                                            release_fn(ctypes.c_int32(chosen))
                                    raise

                                fatal_errs = [f"rank {r}: {v[3]}" for r, v in enumerate(res_votes) if v[3]]
                                if fatal_errs:
                                    if local_reserved:
                                        with contextlib.suppress(Exception):
                                            release_fn(ctypes.c_int32(chosen))
                                    raise RuntimeError("SHMEM instance ID reservation failed: " + "; ".join(fatal_errs))

                                start = self.topology.domain_start
                                my_conflict = any(res_votes[r][2] for r in range(start, start + num_su))
                                if need_this_domain:
                                    if my_conflict:
                                        if local_reserved:
                                            rc_rel = int(release_fn(ctypes.c_int32(chosen)))
                                            if rc_rel != 0:
                                                err = self._lib.deepep_ubmem_last_error()
                                                detail = (
                                                    err.decode("utf-8", errors="replace") if err else f"rc={rc_rel}"
                                                )
                                                pending_rel_err = (
                                                    f"deepep_ubmem_release_instance_id({chosen}) failed ({rc_rel}): "
                                                    f"{detail}"
                                                )
                                    else:
                                        my_locked = (uid_b, all_1g_v, chosen, chosen)
                                        need_this_domain = False

                                any_conflict = any(v[2] for v in res_votes)
                                if not any_conflict:
                                    if my_locked is not None:
                                        return my_locked
                                    return uid_b, all_1g_v, chosen, None
                        except Exception:
                            if my_locked is not None and my_locked[3] is not None:
                                with contextlib.suppress(Exception):
                                    release_fn(ctypes.c_int32(my_locked[3]))
                            raise

                        if my_locked is not None and my_locked[3] is not None:
                            with contextlib.suppress(Exception):
                                release_fn(ctypes.c_int32(my_locked[3]))
                        raise RuntimeError(
                            f"Failed to reserve a conflict-free SHMEM instance ID across the domain after "
                            f"{_MAX_ID_RESERVE_ATTEMPTS} attempts"
                        )

                    local_1g_ok = False
                    if prefer_huge1g_page:
                        rc_1g = self._lib.deepep_ubmem_alloc_huge1g_backing(
                            ctypes.c_int32(self.user_dev_id),
                            ctypes.c_uint64(self.num_bytes),
                            ctypes.byref(huge_backing),
                        )
                        local_1g_ok = rc_1g == 0 and bool(huge_backing)
                        if not local_1g_ok and bool(huge_backing):
                            self._lib.deepep_ubmem_free_huge1g_backing_ref(ctypes.byref(huge_backing))

                    domain_uid, all_1g_ok, requested_id, prereserved_id = _negotiate_and_reserve_domain(local_1g_ok)
                    if not all_1g_ok and bool(huge_backing):
                        rc_free_1g = self._lib.deepep_ubmem_free_huge1g_backing_ref(ctypes.byref(huge_backing))
                        _check_rc(self._lib, rc_free_1g, "deepep_ubmem_free_huge1g_backing_ref")

                    uid_c = ctypes.create_string_buffer(domain_uid, uid_size)
                    rc = -2
                    try:
                        rc = self._lib.deepep_ubmem_create_domain(
                            ctypes.c_int32(self.user_dev_id),
                            ctypes.c_uint64(self.num_bytes),
                            ctypes.c_int32(self.topology.scaleup_rank),
                            ctypes.c_int32(num_su),
                            uid_c,
                            ctypes.c_uint32(uid_size),
                            ctypes.c_int32(1 if all_1g_ok else 0),
                            ctypes.byref(huge_backing) if all_1g_ok else None,
                            ctypes.c_int32(timeout_int),
                            ctypes.c_int32(requested_id),
                            ctypes.byref(base_ptr_out),
                            peer_ptrs_out,
                            ctypes.byref(used_1g),
                            ctypes.byref(inst_id),
                            ctypes.byref(self._ctx),
                        )
                    finally:
                        # deepep_ubmem_create_domain transfers pre-reserved ID ownership
                        # into CtxGuard before any device/SHMEM call; only invalid-arg
                        # (-2) or host bad_alloc (-100) can exit before transfer.
                        if prereserved_id is not None and rc not in (-2, -100):
                            prereserved_id = None
                    if prereserved_id is not None:
                        release_fn = getattr(self._lib, "deepep_ubmem_release_instance_id", None)
                        if callable(release_fn):
                            with contextlib.suppress(Exception):
                                release_fn(ctypes.c_int32(prereserved_id))
                        prereserved_id = None
                    if all_1g_ok:
                        need_retry = rc == _RC_HUGE1G_UNSUPPORTED and not bool(self._ctx)
                        retry_votes = [False] * self.topology.world_size
                        dist.all_gather_object(retry_votes, need_retry, group=group)
                        start = self.topology.domain_start
                        domain_all_retry = all(retry_votes[start : start + num_su])
                        # Only domains where every rank cleanly returned _RC_HUGE1G_UNSUPPORTED
                        # (with ctx == nullptr) may safely enter the 2 MiB SHMEM retry; a partial
                        # domain retry would skew SHMEM initialization and hang.
                        any_domain_ready_for_retry = any(
                            all(retry_votes[b : b + num_su]) for b in range(0, self.topology.world_size, num_su)
                        )
                        if any_domain_ready_for_retry:
                            # Gather a fresh UID and pre-reserved ID across the group so every domain
                            # executes identical collectives without rank-skewed hangs.
                            retry_uid, _, retry_id, retry_prereserved_id = _negotiate_and_reserve_domain(
                                False, active_domain=domain_all_retry
                            )
                            if domain_all_retry:
                                prereserved_id = retry_prereserved_id
                                retry_uid_c = ctypes.create_string_buffer(retry_uid, uid_size)
                                rc = -2
                                try:
                                    rc = self._lib.deepep_ubmem_create_domain(
                                        ctypes.c_int32(self.user_dev_id),
                                        ctypes.c_uint64(self.num_bytes),
                                        ctypes.c_int32(self.topology.scaleup_rank),
                                        ctypes.c_int32(num_su),
                                        retry_uid_c,
                                        ctypes.c_uint32(uid_size),
                                        ctypes.c_int32(0),
                                        None,
                                        ctypes.c_int32(timeout_int),
                                        ctypes.c_int32(retry_id),
                                        ctypes.byref(base_ptr_out),
                                        peer_ptrs_out,
                                        ctypes.byref(used_1g),
                                        ctypes.byref(inst_id),
                                        ctypes.byref(self._ctx),
                                    )
                                finally:
                                    if prereserved_id is not None and rc not in (-2, -100):
                                        prereserved_id = None

                    local_create_err = ""
                    if rc != 0:
                        err = self._lib.deepep_ubmem_last_error()
                        detail = err.decode("utf-8", errors="replace") if err else f"rc={rc}"
                        local_create_err = f"deepep_ubmem_create_domain(shmem) failed ({rc}): {detail}"
                    else:
                        ptrs_dev = ctypes.c_uint64(0)
                        err_dev = ctypes.c_uint64(0)
                        rc_ptrs = self._lib.deepep_ubmem_get_device_ptrs(
                            self._ctx, ctypes.byref(ptrs_dev), ctypes.byref(err_dev)
                        )
                        if rc_ptrs != 0:
                            err = self._lib.deepep_ubmem_last_error()
                            detail = err.decode("utf-8", errors="replace") if err else f"rc={rc_ptrs}"
                            local_create_err = f"deepep_ubmem_get_device_ptrs failed ({rc_ptrs}): {detail}"
                        else:
                            self.peer_ptrs_dev = int(ptrs_dev.value)
                            self.error_status_dev = int(err_dev.value)

                    # Coordinate initialization status across all ranks before entering
                    # self.barrier(). If any rank failed locally after SHMEM init, every
                    # rank aborts locally without entering collective SHMEM/group barriers.
                    init_errs: list[str] = [""] * self.topology.world_size
                    dist.all_gather_object(init_errs, local_create_err, group=group)
                    if any(init_errs):
                        self._abort_ctx_local()
                        if local_create_err:
                            raise RuntimeError(local_create_err)
                        failed_ranks = [f"rank {r}: {msg}" for r, msg in enumerate(init_errs) if msg]
                        raise RuntimeError(
                            "SHMEM UBMEM domain initialization failed on peer rank(s): " + "; ".join(failed_ranks)
                        )

                    self._peers_connected = True
                    self.instance_id = int(inst_id.value) if int(inst_id.value) >= 0 else None

                self._base_ptr = ctypes.c_void_p(int(base_ptr_out.value))
                self.used_huge1g_page = bool(used_1g.value)
                self.peer_ptrs = tuple(int(peer_ptrs_out[i]) for i in range(num_su))

                self.barrier()
                self._ready = True
        except Exception:
            if prereserved_id is not None:
                release_fn = getattr(self._lib, "deepep_ubmem_release_instance_id", None)
                if callable(release_fn):
                    with contextlib.suppress(Exception):
                        release_fn(ctypes.c_int32(prereserved_id))
                prereserved_id = None
            if bool(huge_backing):
                with contextlib.suppress(Exception), _npu_device_guard(self.user_dev_id):
                    self._lib.deepep_ubmem_free_huge1g_backing_ref(ctypes.byref(huge_backing))
            with contextlib.suppress(Exception):
                self._abort_ctx_local()
            self._base_ptr = _NULL_PTR
            self._ready = False
            self._peers_connected = False
            self.instance_id = None
            self._usable = False
            self._destroyed = not bool(self._ctx)
            raise

    def _get_destroy_lock(self) -> threading.Lock:
        lock = getattr(self, "_destroy_lock", None)
        if lock is None:
            lock = threading.Lock()
            self._destroy_lock = lock
        return lock

    @property
    def base_ptr(self) -> int:
        if self._destroyed or not getattr(self, "_usable", True) or not self._base_ptr.value:
            raise RuntimeError("UbMemDomain has been destroyed or closed")
        return int(self._base_ptr.value)

    def barrier(self) -> None:
        import torch
        import torch.distributed as dist

        with _npu_device_guard(self.user_dev_id):
            torch.npu.synchronize()
            if self.group is not None and self.topology.world_size > 1:
                dist.barrier(group=self.group)
                torch.npu.synchronize()

    def memcpy_d2d(self, dst_ptr: int, src_ptr: int, num_bytes: int, stream_ptr: int = 0) -> None:
        if self._destroyed or not getattr(self, "_usable", True):
            raise RuntimeError("UbMemDomain has been destroyed or closed")
        nbytes = int(num_bytes)
        if nbytes < 0 or nbytes > _UINT64_MAX:
            raise ValueError(f"memcpy_d2d num_bytes out of range: {num_bytes}")
        if nbytes == 0:
            return
        dst = int(dst_ptr)
        base = self.base_ptr
        if dst < base or dst + nbytes > base + self.num_bytes:
            raise ValueError(
                f"memcpy_d2d destination [{dst:#x}, {dst + nbytes:#x}) exceeds UBMEM region "
                f"[{base:#x}, {base + self.num_bytes:#x})"
            )
        with _npu_device_guard(self.user_dev_id):
            rc = self._lib.deepep_ubmem_memcpy_d2d(
                ctypes.c_void_p(dst),
                ctypes.c_void_p(int(src_ptr)),
                ctypes.c_uint64(nbytes),
                ctypes.c_void_p(int(stream_ptr)),
            )
            _check_rc(self._lib, rc, "deepep_ubmem_memcpy_d2d")

    def check_device_error(self, *, clear: bool = True) -> int:
        if self._destroyed or not getattr(self, "_usable", True):
            raise RuntimeError("UbMemDomain has been destroyed or closed")
        code = ctypes.c_int32(0)
        with _npu_device_guard(self.user_dev_id):
            rc = self._lib.deepep_ubmem_check_error(self._ctx, ctypes.c_int32(1 if clear else 0), ctypes.byref(code))
            _check_rc(self._lib, rc, "deepep_ubmem_check_error")
        return int(code.value)

    def flush_l2(self) -> None:
        with _npu_device_guard(self.user_dev_id):
            rc = self._lib.deepep_ubmem_flush_l2()
            _check_rc(self._lib, rc, "deepep_ubmem_flush_l2")

    def _abort_ctx_local(self) -> int:
        if not bool(self._ctx):
            return 0
        with _npu_device_guard(self.user_dev_id):
            abort_ref = getattr(self._lib, "deepep_ubmem_abort_domain_ref", None)
            if callable(abort_ref):
                rc = abort_ref(ctypes.byref(self._ctx))
                return 0 if rc is None else int(rc)
            destroy_ref = getattr(self._lib, "deepep_ubmem_destroy_domain_ref", None)
            if callable(destroy_ref):
                rc = destroy_ref(ctypes.byref(self._ctx))
                return 0 if rc is None else int(rc)
            rc = self._lib.deepep_ubmem_destroy_domain(self._ctx)
            rc_int = 0 if rc is None else int(rc)
            if rc_int == 0:
                self._ctx = _NULL_PTR
            return rc_int

    def destroy(self, *, collective: bool = True) -> None:
        with self._get_destroy_lock():
            if self._destroyed:
                return
            topo = getattr(self, "topology", None)
            is_multi_rank = topo is not None and getattr(topo, "num_scaleup_ranks", 1) > 1
            active_peers = bool(getattr(self, "_ready", False) or getattr(self, "_peers_connected", False))

            self._usable = False
            needs_barrier = active_peers and not getattr(self, "_barrier_done", False)
            needs_post_sync = getattr(self, "_barrier_done", False) and not getattr(self, "_post_sync_done", True)
            if collective and (needs_barrier or needs_post_sync):
                # Record collective dist.barrier() completion separately from post-barrier
                # local npu.synchronize() so an asymmetric local sync/finalize failure
                # on one rank never re-enters dist.barrier() on retry and hangs.
                if needs_barrier:
                    if "barrier" in self.__dict__:
                        self.barrier()
                        self._barrier_done = True
                        self._post_sync_done = True
                        self._ready = False
                        self._peers_connected = False
                    else:
                        import torch
                        import torch.distributed as dist

                        with _npu_device_guard(self.user_dev_id):
                            torch.npu.synchronize()
                            if self.group is not None and self.topology.world_size > 1:
                                dist.barrier(group=self.group)
                            self._barrier_done = True
                            self._post_sync_done = False
                            self._ready = False
                            self._peers_connected = False
                if not getattr(self, "_post_sync_done", True):
                    import torch

                    with _npu_device_guard(self.user_dev_id):
                        torch.npu.synchronize()
                        self._post_sync_done = True
            elif needs_post_sync or needs_barrier:
                if is_multi_rank and not getattr(self, "_warned_non_collective", False):
                    self._warned_non_collective = True
                    if warnings is not None:
                        warnings.warn(
                            "Releasing active multi-rank UbMemDomain locally via SHMEM abort without a collective "
                            "barrier; call EngramBuffer.destroy() or use a 'with EngramBuffer(...)' block on all "
                            "ranks for synchronized multi-rank teardown.",
                            ResourceWarning,
                            stacklevel=2,
                        )
                try:
                    import torch
                except ImportError:
                    torch = None
                if torch is not None:
                    npu_mod = getattr(torch, "npu", None)
                    sync_fn = getattr(npu_mod, "synchronize", None)
                    if callable(sync_fn):
                        try:
                            with _npu_device_guard(self.user_dev_id):
                                sync_fn()
                            self._post_sync_done = True
                        except Exception as exc:
                            if warnings is not None:
                                warnings.warn(
                                    f"NPU synchronize failed during non-collective destroy ({exc}); "
                                    "retaining UBMEM backing.",
                                    RuntimeWarning,
                                    stacklevel=2,
                                )
                            return

            with _npu_device_guard(self.user_dev_id):
                if bool(self._ctx):
                    if collective:
                        destroy_ref = getattr(self._lib, "deepep_ubmem_destroy_domain_ref", None)
                        if callable(destroy_ref):
                            rc_dom = destroy_ref(ctypes.byref(self._ctx))
                        else:
                            rc_dom = self._lib.deepep_ubmem_destroy_domain(self._ctx)
                            if rc_dom is None or int(rc_dom) == 0:
                                self._ctx = _NULL_PTR
                        if rc_dom is not None and int(rc_dom) != 0:
                            _check_rc(self._lib, int(rc_dom), "deepep_ubmem_destroy_domain")
                    else:
                        rc_dom = self._abort_ctx_local()
                        if rc_dom != 0:
                            if warnings is not None:
                                warnings.warn(
                                    f"deepep_ubmem_abort_domain_ref failed (rc={rc_dom}); retaining UBMEM backing.",
                                    RuntimeWarning,
                                    stacklevel=2,
                                )
                            return
                self._base_ptr = _NULL_PTR

            self._ready = False
            self._peers_connected = False
            self.instance_id = None
            self._destroyed = True

    def __enter__(self) -> "UbMemDomain":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.destroy(collective=(exc_type is None))

    def __del__(self) -> None:  # pragma: no cover - best effort cleanup
        try:
            self.destroy(collective=False)
        except Exception:
            pass


__all__ = [
    "ALLOCATION_ALIGNMENT",
    "AscendDeviceInfo",
    "LocalScaleUpInfo",
    "MAX_SCALEUP_RANKS",
    "MissingEngramJitCacheError",
    "ScaleUpTopology",
    "UbMemDomain",
    "align_up",
    "build_or_load_cached_so",
    "cann_arch_paths",
    "cann_asc_include_dir",
    "canonical_fingerprint",
    "discover_scaleup_topology",
    "engram_source_dir",
    "find_bisheng",
    "find_cann_root",
    "find_shmem_paths",
    "get_engram_jit_cache_dir",
    "infer_scaleup_domain",
    "is_engram_jit_disabled",
    "load_ubmem_runtime",
    "query_device_info",
    "query_local_scaleup_info",
    "toolchain_identity",
    "_resolve_host_cxx",
]
