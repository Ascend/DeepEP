# Copyright (c) 2026, Lu Lu

"""EP32 proportional quota VF regression.

Run with pytest for the CPU checks. For one Ascend 950, source CANN and run
this file with --flags pointing to the build's moonep_rank.o.flags. To build
and run separately, supply --build-only LIB with --flags, then --library LIB.
"""

import numpy as np

from deep_ep_experimental.megamoe.balancing_plan import _proportional_source_quota


def _inputs():
    # Mix split and unsplit experts in the same eight-expert block. Vary both
    # the number and the positions of destinations, including gaps and lane 31.
    sources = np.full((32, 256), 256, dtype=np.int32)
    allocation = np.zeros_like(sources)
    for e in range(256):
        active = (17 * e) % 33
        if not active:
            sources[:, e] = 0
            sources[:, e + 1] += 256
            continue
        dest = (e + 13 * np.arange(active)) % 32
        rows, extra = divmod(sources[:, e].sum(), active)
        allocation[dest, e] = rows + (np.arange(active) < extra)
    yield "mixed", sources, allocation

    # Redistribute pairs of equal-sized experts across sources. This preserves
    # both margins while forcing zero contributions from opposite end ranks.
    skew = sources.copy()
    columns = np.flatnonzero(sources[0] == 256)
    weights = (512 * np.arange(32) + 15) // 31
    skew[:, columns[::2]] = weights[:, None]
    skew[:, columns[1::2]] = 512 - weights[:, None]
    yield "skew", skew, allocation.copy()

    # One extra row in the first split forces equal remainders to break by
    # source rank. Every expert runs the prefix loop for all 32 lanes.
    sources = np.full((32, 256), 256, dtype=np.int32)
    allocation = np.zeros_like(sources)
    allocation[0] = 4097
    allocation[-1] = 4095
    yield "ties", sources, allocation

    # Synthetic histogram stress with a product greater than INT32_MAX.
    sources = np.zeros((32, 256), dtype=np.int32)
    sources[:, 0] = 65536
    allocation = np.zeros_like(sources)
    allocation[0, 0] = 65537
    allocation[-1, 0] = sources[:, 0].sum() - allocation[0, 0]
    yield "large_product", sources, allocation


def _boundaries(sources, allocation):
    quota = _proportional_source_quota(sources, allocation.T)
    # Each source uses global expert ordinals. Its first ordinal follows all
    # rows for this expert from preceding sources.
    origin = sources.cumsum(axis=0) - sources
    expected = origin[:, :, None] + quota.cumsum(axis=2)
    expected[:, np.count_nonzero(allocation, axis=0) <= 1, :] = -1
    return expected.astype(np.int32)


def quota_cases():
    """Yield CPU int32 inputs and expected [source, expert, destination] boundaries."""
    import torch

    for name, sources, allocation in _inputs():
        expected = _boundaries(sources, allocation)
        yield name, torch.from_numpy(sources), torch.from_numpy(allocation), torch.from_numpy(expected)


def test_ep32_quota_prefix():
    for name, sources, allocation in _inputs():
        expected = _boundaries(sources, allocation)
        active = np.count_nonzero(allocation, axis=0)
        split = active > 1
        assert np.all(sources.sum(axis=1) == 65536)
        np.testing.assert_array_equal(sources.sum(axis=0), allocation.sum(axis=0))
        assert np.all(expected[:, ~split] == -1)
        # Reconstruct the per-destination rows from inclusive boundaries.
        origin = sources.cumsum(axis=0) - sources
        rows = np.diff(expected[:, split], axis=2, prepend=origin[:, split, None])
        assert np.all(rows >= 0)
        np.testing.assert_array_equal(rows.sum(axis=2), sources[:, split])
        np.testing.assert_array_equal(rows.sum(axis=0), allocation[:, split].T)
        if name == "mixed":
            assert set(active) == set(range(33))
        elif name == "skew":
            assert np.any(sources[:, split] == 0)
            assert np.any(sources[:, split] > 256)
        elif name == "ties":
            assert expected[0, 0, 0] == 129
            assert expected[1, 0, 0] == 256 + 128
            assert expected[31, 255, 31] == 8192


def _build(flags_path, library):
    import os
    from pathlib import Path
    import subprocess
    import tempfile

    compiler, flags = flags_path.read_text().splitlines()
    source = Path(__file__).resolve().with_name("ep32_quota_kernel.cpp")
    with tempfile.TemporaryDirectory() as tmp:
        obj = Path(tmp) / "quota.o"
        subprocess.run([compiler, *flags.split(";"), "-c", source, "-o", obj], check=True)
        subprocess.run(
            [
                compiler,
                "-shared",
                "--cce-fatobj-link",
                obj,
                "-L" + os.environ["ASCEND_HOME_PATH"] + "/lib64",
                "-lruntime",
                "-lascendcl",
                "-o",
                library,
            ],
            check=True,
        )


def _run_device(library):
    import ctypes
    import torch
    import torch_npu  # noqa: F401

    torch.npu.set_device(0)
    launch = ctypes.CDLL(str(library.resolve())).launch_ep32_quota
    launch.argtypes = [ctypes.c_void_p] * 4
    launch.restype = None
    stream = torch.npu.current_stream().npu_stream
    for name, sources, allocation, expected in quota_cases():
        src, alloc = sources.npu(), allocation.npu()
        actual = torch.full_like(expected, -1, device="npu")
        launch(stream, src.data_ptr(), alloc.data_ptr(), actual.data_ptr())
        torch.npu.synchronize()
        torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)
        print(f"{name}: {expected.numel()} boundaries matched", flush=True)


if __name__ == "__main__":
    import argparse
    from pathlib import Path
    import tempfile

    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--flags", type=Path)
    source.add_argument("--library", type=Path)
    parser.add_argument("--build-only", type=Path, metavar="LIB")
    args = parser.parse_args()
    if args.build_only and not args.flags:
        parser.error("--build-only requires --flags")
    with tempfile.TemporaryDirectory() as out:
        lib = args.library or args.build_only or Path(out) / "libquota.so"
        if args.flags:
            _build(args.flags, lib)
        if not args.build_only:
            _run_device(lib)
