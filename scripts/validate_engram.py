# Copyright (c) 2026, Lu Lu
# Modified by sinle4cat 2026

"""End-to-end Ascend 950 NPU validation for SHMEM+UBMEM EngramBuffer.

Covers:
  Stage 0: Direct DT_NEEDED audit on libdeepep_ubmem.so (zero AddressInfo/HCOMM/HCCL).
  Stage 1: 1P/2P/4P/8P+ 0-ULP bitwise accuracy (BF16, FP8 col/row SF, variable T incl.
           T=0, heterogeneous layer sizes, -1 holes, special FP bit patterns) across
           1 GiB huge-page and 2 MiB symmetric-heap paths.
  Stage 2: Dual EngramBuffer coexistence on different ProcessGroups (WORLD + half-world)
           with out-of-order destroy (when world_size >= 4 and even).
  Stage 3: Live multi-instance coexistence with native MoE _C.Runtime (UDMA+MTE Session),
           including same-group + different-group EngramBuffer, online MoE resize
           (create replacement Session while EngramBuffer stays live), and out-of-order
           teardown (when deep_ep._C is built and world_size >= 4 is a power of two).

Usage:
  # Offline plan check (no Torch/NPU required)
  python3 -I scripts/validate_engram.py --plan

  # Single-node 1P / 2P / 4P / 8P
  torchrun --standalone --nproc_per_node=8 scripts/validate_engram.py

  # Multi-node 2x8P = 16P
  torchrun --nnodes=2 --node_rank=0 --nproc_per_node=8 \\
      --master_addr=<NODE0_IP> --master_port=29500 scripts/validate_engram.py
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
from typing import List, Optional, Sequence


FORBIDDEN_DT_NEEDED = ("topoaddr", "hcomm", "hccl")


def _parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate SHMEM+UBMEM EngramBuffer on Ascend 950 NPUs")
    parser.add_argument("--plan", action="store_true", help="Print validation stages offline without Torch/NPU")
    parser.add_argument(
        "--with-moe-session",
        choices=("auto", "always", "never"),
        default="auto",
        help="Run Stage 3 live coexistence with deep_ep._C.Runtime (default: auto)",
    )
    parser.add_argument(
        "--no-moe-udma",
        action="store_true",
        help="Use pure-MTE _C.Runtime in Stage 3 (for mesh_pcie environments without UDMA)",
    )
    parser.add_argument("--skip-2m", action="store_true", help="Skip the use_huge1g_page=False pass in Stage 1")
    parser.add_argument("--timeout-secs", type=int, default=120, help="SHMEM domain init timeout in seconds")
    return parser.parse_args(argv)


def _is_power_of_two(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


def _log(rank: int, msg: str) -> None:
    if rank == 0:
        print(msg, flush=True)


def _audit_dt_needed(so_path: Path, rank: int) -> None:
    if rank != 0:
        return
    readelf = shutil.which("readelf")
    if readelf is None:
        _log(rank, f"[Stage 0] readelf not found; loaded runtime={so_path}")
        return
    proc = subprocess.run([readelf, "-d", str(so_path)], capture_output=True, text=True, check=True)
    needed_lines = [line.strip() for line in proc.stdout.splitlines() if "(NEEDED)" in line]
    bad = [line for line in needed_lines if any(tok in line.lower() for tok in FORBIDDEN_DT_NEEDED)]
    if bad:
        raise RuntimeError(f"Forbidden direct DT_NEEDED entries in {so_path}: {bad}")
    _log(rank, f"[Stage 0] PASS DT_NEEDED audit clean ({len(needed_lines)} entries): {so_path}")


def _verify_buffer_case(
    buf,
    group,
    *,
    entries_per_layer: List[int],
    hidden: int,
    max_tokens: int,
    entries_per_token: int,
    dtype,
    num_sf_packs: int,
    col_major_sf: bool,
    tag: str,
) -> None:
    import torch
    import torch.distributed as dist

    world = dist.get_world_size(group)
    rank = dist.get_rank(group)
    domain_start = buf.rank_idx - buf.scaleup_rank_idx
    num_su = buf.num_scaleup_ranks
    device = torch.device("npu", torch.npu.current_device())

    buf.set_config(
        entries_per_layer,
        hidden,
        max_tokens,
        entries_per_token,
        dtype=dtype,
        num_sf_packs=num_sf_packs,
    )

    gen = torch.Generator(device="cpu").manual_seed(20261223 + rank * 97 + (1 if num_sf_packs else 0))
    local_storages: List[torch.Tensor] = []
    global_storages_cpu: List[torch.Tensor] = []
    global_sfs_cpu: Optional[List[torch.Tensor]] = [] if num_sf_packs > 0 else None
    global_sfs_npu: Optional[List[torch.Tensor]] = [] if num_sf_packs > 0 else None

    for layer_idx, n_entries in enumerate(entries_per_layer):
        if num_sf_packs == 0:
            raw_u16 = torch.randint(0, 65536, (world, n_entries, hidden), dtype=torch.int32, generator=gen).to(
                torch.uint16
            )
            # Inject NaN, +-Inf, -0.0, and extrema on every rank's row 0 for 0-ULP preservation check.
            special = torch.tensor([0x7FC1, 0x7F80, 0xFF80, 0x8000, 0x0000, 0x7F7F, 0xFF7F, 0x0001], dtype=torch.uint16)
            raw_u16[:, 0, : special.numel()] = special
            full_cpu = raw_u16.view(torch.bfloat16)
            local_cpu = full_cpu[rank].contiguous()
            global_storages_cpu.append(full_cpu.reshape(world * n_entries, hidden))
            local_storages.append(local_cpu.to(device=device))
        else:
            raw_u8 = torch.randint(0, 256, (world, n_entries, hidden), dtype=torch.int32, generator=gen).to(torch.uint8)
            full_cpu = raw_u8.view(torch.float8_e4m3fn)
            local_cpu = full_cpu[rank].contiguous()
            global_storages_cpu.append(full_cpu.reshape(world * n_entries, hidden))
            local_storages.append(local_cpu.to(device=device))

            sf_cpu = torch.randint(
                -32768, 32768, (world * n_entries, num_sf_packs), dtype=torch.int32, generator=gen
            ).to(torch.int16)
            assert global_sfs_cpu is not None and global_sfs_npu is not None
            global_sfs_cpu.append(sf_cpu)
            global_sfs_npu.append(sf_cpu.to(device=device))

    # Broadcast rank 0's synthetic global tables so every rank has identical golden reference.
    for layer_idx, n_entries in enumerate(entries_per_layer):
        g_t = global_storages_cpu[layer_idx].to(device=device)
        bcast_view = g_t.view(torch.int16) if num_sf_packs == 0 else g_t.view(torch.uint8)
        dist.broadcast(bcast_view, src=dist.get_global_rank(group, 0), group=group)
        global_storages_cpu[layer_idx] = g_t.cpu()
        local_storages[layer_idx] = g_t[rank * n_entries : (rank + 1) * n_entries].contiguous()
        if global_sfs_npu is not None and global_sfs_cpu is not None:
            dist.broadcast(global_sfs_npu[layer_idx], src=dist.get_global_rank(group, 0), group=group)
            global_sfs_cpu[layer_idx] = global_sfs_npu[layer_idx].cpu()

    buf.write(local_storages, sfs=global_sfs_npu)

    # Verify variable token counts: T=0, small T=6 (with holes & special row 0), larger T=min(96, max_tokens).
    for num_tokens in (0, 6, min(96, max_tokens)):
        idx_layers = []
        for layer_idx, n_entries in enumerate(entries_per_layer):
            lo = domain_start * n_entries
            hi = (domain_start + num_su) * n_entries
            if num_tokens == 0:
                layer_idx_t = torch.empty((0, entries_per_token), dtype=torch.int32)
            else:
                layer_idx_t = torch.randint(lo, hi, (num_tokens, entries_per_token), dtype=torch.int32, generator=gen)
                # Force cross-peer row 0 (special bit patterns) and -1 hole coverage.
                for e in range(min(num_su, entries_per_token)):
                    layer_idx_t[0, e] = (domain_start + e) * n_entries
                if num_tokens >= 2:
                    layer_idx_t[1, ::2] = -1
            idx_layers.append(layer_idx_t)
        indices_cpu = torch.stack(idx_layers, dim=0).contiguous()
        indices_npu = indices_cpu.to(device=device)

        hooks = buf.fetch(indices_npu, num_qps=0, use_tma_aligned_col_major_sf=col_major_sf)
        torch.npu.synchronize()
        assert len(hooks) == len(entries_per_layer)

        for layer_idx, hook in enumerate(hooks):
            result = hook()
            if num_sf_packs == 0:
                got_u16 = result.cpu().view(torch.uint16).reshape(num_tokens, entries_per_token, hidden)
                if num_tokens == 0:
                    assert got_u16.shape == (0, entries_per_token, hidden)
                    continue
                valid_mask = indices_cpu[layer_idx] >= 0
                safe_idx = indices_cpu[layer_idx].clamp_min(0).long()
                ref_u16 = global_storages_cpu[layer_idx].view(torch.uint16)[safe_idx]
                if not torch.equal(got_u16[valid_mask], ref_u16[valid_mask]):
                    raise AssertionError(f"[{tag}] BF16 0-ULP mismatch on layer={layer_idx} T={num_tokens}")
            else:
                got_val, got_sf = result
                expected_stride = (1, num_tokens) if col_major_sf else (entries_per_token * num_sf_packs, 1)
                if num_tokens > 0 and tuple(got_sf.stride()) != expected_stride:
                    raise AssertionError(
                        f"[{tag}] SF stride mismatch: got {got_sf.stride()}, expected {expected_stride}"
                    )
                if num_tokens == 0:
                    assert got_val.shape == (0, entries_per_token * hidden)
                    continue
                valid_mask = indices_cpu[layer_idx] >= 0
                safe_idx = indices_cpu[layer_idx].clamp_min(0).long()
                got_u8 = got_val.cpu().view(torch.uint8).reshape(num_tokens, entries_per_token, hidden)
                ref_u8 = global_storages_cpu[layer_idx].view(torch.uint8)[safe_idx]
                if not torch.equal(got_u8[valid_mask], ref_u8[valid_mask]):
                    raise AssertionError(f"[{tag}] FP8 data 0-ULP mismatch on layer={layer_idx} T={num_tokens}")
                assert global_sfs_cpu is not None
                got_sf_cpu = got_sf.cpu().contiguous().reshape(num_tokens, entries_per_token, num_sf_packs)
                ref_sf_cpu = global_sfs_cpu[layer_idx][safe_idx]
                if not torch.equal(got_sf_cpu[valid_mask], ref_sf_cpu[valid_mask]):
                    raise AssertionError(f"[{tag}] FP8 SF 0-ULP mismatch on layer={layer_idx} T={num_tokens}")

        err = buf.get_error_status()
        if err is not None:
            raise AssertionError(f"[{tag}] unexpected device error status: {err}")


def _stage1_accuracy(group, *, use_huge1g_page: bool, timeout_secs: int, rank: int) -> None:
    import torch
    from deep_ep import EngramBuffer

    entries = [256, 277]  # Heterogeneous layer lengths matching DS v4.1 pattern
    hidden = 256
    max_tokens = 96
    ept = 24
    gpu_b, st_b = EngramBuffer.get_storage_size_hint(group, entries, hidden, max_tokens, ept, dtype=torch.bfloat16)
    gpu_f, st_f = EngramBuffer.get_storage_size_hint(
        group, entries, hidden, max_tokens, ept, dtype=torch.float8_e4m3fn, num_sf_packs=4
    )
    num_qps, qp_depth, restrict = EngramBuffer.get_theoretical_config(group, len(entries), max_tokens, ept)
    buf = EngramBuffer(
        group,
        max(gpu_b, gpu_f),
        max(st_b, st_f),
        use_cpu_rdma_storage=False,
        num_allocated_qps=num_qps,
        qp_depth=qp_depth,
        restrict_rd_atomic=restrict,
        num_gpu_timeout_secs=timeout_secs,
        explicitly_destroy=True,
        use_huge1g_page=use_huge1g_page,
    )
    try:
        tag_prefix = f"huge1g={use_huge1g_page}"
        _verify_buffer_case(
            buf,
            group,
            entries_per_layer=entries,
            hidden=hidden,
            max_tokens=max_tokens,
            entries_per_token=ept,
            dtype=torch.bfloat16,
            num_sf_packs=0,
            col_major_sf=False,
            tag=f"{tag_prefix}/bf16",
        )
        _verify_buffer_case(
            buf,
            group,
            entries_per_layer=entries,
            hidden=hidden,
            max_tokens=max_tokens,
            entries_per_token=ept,
            dtype=torch.float8_e4m3fn,
            num_sf_packs=4,
            col_major_sf=True,
            tag=f"{tag_prefix}/fp8_col",
        )
        _verify_buffer_case(
            buf,
            group,
            entries_per_layer=entries,
            hidden=hidden,
            max_tokens=max_tokens,
            entries_per_token=ept,
            dtype=torch.float8_e4m3fn,
            num_sf_packs=4,
            col_major_sf=False,
            tag=f"{tag_prefix}/fp8_row",
        )
        dom = buf._domain
        _log(
            rank,
            f"[Stage 1] PASS {tag_prefix}: backend={dom.comm_backend}, used_huge1g={dom.used_huge1g_page}, "
            f"instance_id={dom.instance_id}, scaleout={buf.num_scaleout_ranks}, scaleup={buf.num_scaleup_ranks}",
        )
    finally:
        buf.destroy()


def _quick_cross_card_fetch(buf, group, *, label: str) -> None:
    import torch
    import torch.distributed as dist

    entries = [256, 256]
    hidden = 256
    ept = 24
    buf.set_config(entries, hidden, 32, ept, dtype=torch.bfloat16, num_sf_packs=0)
    r_in_g = dist.get_rank(group)
    device = torch.device("npu", torch.npu.current_device())
    storages = [
        torch.full((256, hidden), float(r_in_g + 10 * (layer + 1)), dtype=torch.bfloat16, device=device)
        for layer in range(2)
    ]
    buf.write(storages)
    # Read row 0 of peer 1 in this group (guaranteed cross-card UBMEM MTE2 read).
    target_peer = 1 if buf.num_scaleup_ranks > 1 else 0
    domain_start = buf.rank_idx - buf.scaleup_rank_idx
    idx = torch.full((2, 8, ept), (domain_start + target_peer) * 256, dtype=torch.int32, device=device)
    hooks = buf.fetch(idx)
    torch.npu.synchronize()
    expected0 = float((domain_start + target_peer) + 10)
    expected1 = float((domain_start + target_peer) + 20)
    if not torch.all(hooks[0]().cpu() == expected0) or not torch.all(hooks[1]().cpu() == expected1):
        raise AssertionError(f"[{label}] cross-card fetch mismatch (expected {expected0}/{expected1})")


def _stage2_dual_engram_coexist(world_group, sub_group, *, timeout_secs: int, rank: int) -> None:
    import torch
    from deep_ep import EngramBuffer

    gpu_b, st_b = EngramBuffer.get_storage_size_hint(world_group, [256, 256], 256, 32, 24, dtype=torch.bfloat16)
    gpu_b = max(gpu_b, 8 * 1024 * 1024)
    st_b = max(st_b, 8 * 1024 * 1024)
    eb_world = EngramBuffer(
        world_group,
        gpu_b,
        st_b,
        False,
        0,
        0,
        num_gpu_timeout_secs=timeout_secs,
        explicitly_destroy=True,
        use_huge1g_page=True,
    )
    eb_sub = EngramBuffer(
        sub_group,
        gpu_b,
        st_b,
        False,
        0,
        0,
        num_gpu_timeout_secs=timeout_secs,
        explicitly_destroy=True,
        use_huge1g_page=False,
    )
    try:
        id_w = eb_world._domain.instance_id
        id_s = eb_sub._domain.instance_id
        if id_w == id_s:
            raise AssertionError(f"Dual EngramBuffers collided on instance_id={id_w}")
        _quick_cross_card_fetch(eb_world, world_group, label="dual_world")
        _quick_cross_card_fetch(eb_sub, sub_group, label="dual_sub")
        # Destroy WORLD EngramBuffer FIRST and verify sub-group EngramBuffer remains intact.
        eb_world.destroy()
        _quick_cross_card_fetch(eb_sub, sub_group, label="dual_sub_after_world_destroy")
        _log(rank, f"[Stage 2] PASS dual EngramBuffer diff-group coexist + out-of-order destroy (ids={id_w}, {id_s})")
    finally:
        if not eb_world._destroyed:
            eb_world.destroy()
        if not eb_sub._destroyed:
            eb_sub.destroy()


def _try_import_native_c():
    try:
        from deep_ep import _native

        return _native.load_native()
    except Exception:
        pass
    try:
        import deep_ep._C as native_c

        return native_c
    except Exception:
        return None


def _stage3_moe_coexist(
    world_group,
    sub_group,
    *,
    mode: str,
    use_udma: bool,
    timeout_secs: int,
    rank: int,
    world: int,
) -> None:
    import torch
    import torch.distributed as dist
    from deep_ep import EngramBuffer

    native_c = _try_import_native_c()
    if native_c is None:
        if mode == "always":
            raise RuntimeError("Stage 3 requested (--with-moe-session=always) but deep_ep._C is not installed/built")
        _log(rank, "[Stage 3] SKIP deep_ep._C not built/installed in this environment")
        return
    if world < 4 or not _is_power_of_two(world):
        if mode == "always":
            raise RuntimeError(f"Stage 3 requires power-of-two world_size >= 4, got {world}")
        _log(rank, f"[Stage 3] SKIP world_size={world} (requires power-of-two >= 4)")
        return

    def _gather_uid():
        uid = native_c.instance_unique_id() if rank == 0 else None
        gathered = [None] * world
        dist.all_gather_object(gathered, uid, group=world_group)
        return gathered[0]

    sess_a = native_c.Runtime(rank, world, 16 * 1024 * 1024, "", timeout_secs, use_udma, False, _gather_uid())
    eb_same = None
    eb_diff = None
    sess_b = None
    try:
        if native_c.runtime_busy():
            raise AssertionError("runtime_busy() unexpectedly True with active MoE Session")
        gpu_b, st_b = EngramBuffer.get_storage_size_hint(world_group, [256, 256], 256, 32, 24, dtype=torch.bfloat16)
        gpu_b = max(gpu_b, 8 * 1024 * 1024)
        st_b = max(st_b, 8 * 1024 * 1024)
        eb_same = EngramBuffer(
            world_group,
            gpu_b,
            st_b,
            False,
            0,
            0,
            num_gpu_timeout_secs=timeout_secs,
            explicitly_destroy=True,
            use_huge1g_page=True,
        )
        eb_diff = EngramBuffer(
            sub_group,
            gpu_b,
            st_b,
            False,
            0,
            0,
            num_gpu_timeout_secs=timeout_secs,
            explicitly_destroy=True,
            use_huge1g_page=False,
        )
        ids = (sess_a.instance_id, eb_same._domain.instance_id, eb_diff._domain.instance_id)
        if len(set(ids)) != 3:
            raise AssertionError(f"Instance ID collision across Session and EngramBuffers: {ids}")
        if native_c.runtime_busy():
            raise AssertionError("runtime_busy() unexpectedly True with active Session + EngramBuffers")

        sess_a.barrier()
        _quick_cross_card_fetch(eb_same, world_group, label="moe_coexist_same")
        _quick_cross_card_fetch(eb_diff, sub_group, label="moe_coexist_diff")

        # Online MoE smooth resize while both EngramBuffers remain live: create larger Session B, then close A.
        sess_b = native_c.Runtime(rank, world, 32 * 1024 * 1024, "", timeout_secs, use_udma, False, _gather_uid())
        id_b = sess_b.instance_id
        if id_b in ids:
            raise AssertionError(f"Replacement MoE Session collided on instance_id={id_b}")
        sess_a.close()
        sess_b.barrier()
        _quick_cross_card_fetch(eb_same, world_group, label="after_moe_resize_same")
        _quick_cross_card_fetch(eb_diff, sub_group, label="after_moe_resize_diff")

        # Destroy MoE Session B while EngramBuffers stay live and functional.
        sess_b.close()
        if native_c.runtime_busy():
            raise AssertionError("runtime_busy() unexpectedly True after closing Sessions with live EngramBuffers")
        _quick_cross_card_fetch(eb_diff, sub_group, label="after_all_sessions_closed")
        _log(
            rank,
            f"[Stage 3] PASS MoE _C.Runtime(udma={use_udma}) + same-group & diff-group EngramBuffer + "
            f"online MoE resize (ids={ids}, resized_id={id_b})",
        )
    finally:
        if sess_a is not None and not sess_a.closed:
            sess_a.close()
        if sess_b is not None and not sess_b.closed:
            sess_b.close()
        if eb_diff is not None and not eb_diff._destroyed:
            eb_diff.destroy()
        if eb_same is not None and not eb_same._destroyed:
            eb_same.destroy()
    if native_c.runtime_busy():
        raise AssertionError("runtime_busy() remained True after tearing down all instances")


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _parse_args(argv)
    if args.plan:
        plan = {
            "script": "scripts/validate_engram.py",
            "stages": [
                "Stage 0: Direct DT_NEEDED audit on libdeepep_ubmem.so (zero AddressInfo/HCOMM/HCCL)",
                "Stage 1: 0-ULP BF16 / FP8 col-SF / FP8 row-SF accuracy across 1 GiB and 2 MiB paths (T=0,6,96)",
                "Stage 2: Dual EngramBuffer coexistence on different ProcessGroups (WORLD + half-world) + out-of-order destroy",
                "Stage 3: Live coexistence with MoE deep_ep._C.Runtime (UDMA+MTE) + online MoE resize + out-of-order destroy",
            ],
            "with_moe_session": args.with_moe_session,
            "moe_udma": not args.no_moe_udma,
            "skip_2m": args.skip_2m,
            "timeout_secs": args.timeout_secs,
        }
        print(json.dumps(plan, indent=2))
        return 0

    import torch
    import torch.distributed as dist
    import torch_npu  # noqa: F401
    from deep_ep.buffers._ubmem import load_ubmem_runtime

    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.npu.set_device(local_rank)
    dist.init_process_group(backend="hccl")
    try:
        world = dist.get_world_size()
        rank = dist.get_rank()
        world_group = dist.group.WORLD

        lib = load_ubmem_runtime()
        _audit_dt_needed(Path(lib._name), rank)

        _stage1_accuracy(world_group, use_huge1g_page=True, timeout_secs=args.timeout_secs, rank=rank)
        if not args.skip_2m:
            _stage1_accuracy(world_group, use_huge1g_page=False, timeout_secs=args.timeout_secs, rank=rank)

        sub_group = None
        if world >= 4 and world % 2 == 0:
            half = world // 2
            g_low = dist.new_group(ranks=list(range(0, half)))
            g_high = dist.new_group(ranks=list(range(half, world)))
            sub_group = g_low if rank < half else g_high
            _stage2_dual_engram_coexist(world_group, sub_group, timeout_secs=args.timeout_secs, rank=rank)
        else:
            _log(rank, f"[Stage 2] SKIP world_size={world} (requires even world_size >= 4)")

        if args.with_moe_session != "never":
            _stage3_moe_coexist(
                world_group,
                sub_group,
                mode=args.with_moe_session,
                use_udma=not args.no_moe_udma,
                timeout_secs=args.timeout_secs,
                rank=rank,
                world=world,
            )

        dist.barrier()
        _log(rank, f"[ALL PASS] EngramBuffer SHMEM+UBMEM validation succeeded on world_size={world}")
        return 0
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    raise SystemExit(main())
