# Copyright (c) 2026, Lu Lu

"""CPU coverage for FlexBal row ownership, wave handoff and saved projection layout."""

from pathlib import Path
import random

import numpy as np
import pytest


def _synthetic_placement_cases():
    """Return synthetic [256, 32] placement matrices covering uniform, skewed, and sparse-hole layouts."""
    rng = np.random.default_rng(1214)
    uniform = np.zeros((256, 32), dtype=np.int32)
    for r in range(32):
        uniform[r * 8 : r * 8 + 8, r] = 1024
    skewed = np.zeros((256, 32), dtype=np.int32)
    for r in range(32):
        skewed[r * 8 : r * 8 + 8, r] = rng.integers(0, 2049, size=8)
        # Assign up to 3 guest replicas from other ranks.
        for g in range(3):
            guest = ((r + g + 1) % 32) * 8 + g
            skewed[guest, r] = int(rng.integers(257, 4097))
    holes = np.zeros((256, 32), dtype=np.int32)
    for r in range(32):
        holes[r * 8 : r * 8 + 8 : 2, r] = rng.integers(1, 1500, size=4)
        holes[((r + 5) % 32) * 8, r] = 777
    return [("uniform", uniform), ("skewed", skewed), ("holes", holes)]


def row_groups(counts):
    return [(e, start, min(256, n - start)) for e, n in enumerate(counts) for start in range(0, n, 256)]


def turns(n, ready_steps, budget):
    """Model the sliding sentAhead mask. The last turn is a blocking drain."""
    head = mask = 0
    sequence = []
    for step in range(5):
        blocking = step == 4
        distance = sent = 0
        while head + distance < n:
            idx = head + distance
            done = bool(mask & (1 << distance))
            miss = not done and not blocking and ready_steps[idx] > step
            if not done and not miss:
                sequence.append((idx, step))
                mask |= 1 << distance
                sent += 1
            if not distance and not miss:
                head += 1
                mask >>= 1
            else:
                distance += 1
                if distance == 3:
                    break
            if not blocking and sent == budget:
                break
        if head == n:
            break
    return sequence, mask


def test_forward_save_batch_mx_groups():
    """Whole-row batching preserves MX32 scales, RINT saturation and raw clip bits."""
    torch = pytest.importorskip("torch")
    from experiments.megamoe.tests.bf16.npu_baseline import _w8a8_saved_roundtrip

    def pack(values):
        rows = values.reshape(2, -1, 8, 32)
        maximum = rows.float().abs().amax(-1, keepdim=True)
        bits = maximum.contiguous().view(torch.int32)
        raw_biased = bits >> 23
        ceiled_biased = (bits + 0x001FFFFF) >> 23
        scales = torch.where(raw_biased == 255, 255, (ceiled_biased - 8).clamp_min(0))
        inv_scales = torch.where(scales == 255, 255, 254 - scales)
        factor = torch.where(scales == 0, 0.0, torch.exp2(inv_scales.float() - 127.0)).bfloat16()
        data = (rows * factor).bfloat16().float().clamp(-448, 448).to(torch.float8_e4m3fn)
        scale_val = torch.where(scales == 255, float("nan"), torch.exp2(scales.float() - 127.0))
        decoded = (data.float() * scale_val).bfloat16().reshape_as(values)
        assert torch.equal(decoded.view(torch.int16), _w8a8_saved_roundtrip(values).view(torch.int16))
        gate, up = values
        masks = torch.stack([gate > 1, up < -1, up > 1])
        return data.view(torch.uint8), scales.byte(), masks

    generator = torch.Generator().manual_seed(1216)
    for size in (1, 63, 64, 65, 119, 128):
        x = torch.randn((2, size, 256), generator=generator).bfloat16()
        x[:, :, :32] = 0
        x[:, :, 32:36] = torch.tensor([1.0, -1.0, 1.9921875, -1.9921875])
        x[:, :, 64:66] = torch.tensor([448.0, -508.0])
        # Canonical order is independent of the on-device, wave-ordered chunks.
        order = torch.randperm(size, generator=generator)
        reference = pack(x[:, order])
        batches = [pack(chunk) for chunk in x.split(64, dim=1)]
        for expected, pieces in zip(reference, zip(*batches)):
            assert torch.equal(torch.cat(pieces, dim=1)[:, order], expected)


def test_physical_wave_coverage():
    """Replay row-group ownership independent of hardware timings, including partial groups."""
    rng = random.Random(1214)
    for name, a in _synthetic_placement_cases():
        if True:
            for rank in range(32):
                home = a[rank * 8 : rank * 8 + 8, rank]
                guests = a[np.arange(256) // 8 != rank, rank]
                counts = np.r_[home, guests[guests > 0]]
                assert len(counts) <= 16
                groups = row_groups(counts)
                # A split final GMM1 wave and the six-group Dispatch cursor
                # must name identical rows even with holes in the home slots.
                produced, returned = [], []
                while len(produced) < len(groups):
                    index = len(produced)
                    width = 3 if len(groups) - index <= 6 else 6
                    produced.extend(groups[index : index + width])
                pending = 0
                for wave, first in enumerate(range(0, len(groups), 6)):
                    rows = groups[first : first + 6]
                    order, mask = turns(len(rows), [rng.randrange(5) for _ in rows], 2 + wave % 2)
                    assert not mask
                    for i, _ in order:
                        returned.append(rows[i])
                        # Rotated ownership sends at most ceil(valid / 32)
                        # rows per worker. Include one in-flight GET window.
                        pending += (rows[i][2] + 31) // 32
                        assert pending <= 192 and pending + 24 <= 216
                    if (wave + 1) % 4 == 0 or first + len(rows) == len(groups):
                        pending = 0
                assert pending == 0 and sorted(returned) == produced == groups, (name, rank)
                assert sum(n for _, _, n in returned) == int(a[:, rank].sum())
                # dP cannot borrow a page across a nonaligned home/guest split.
                split, total = int(sum(home)), int(sum(counts))
                first_guest = (split + 1023) // 1024 * 1024
                pages = list(range(first_guest, total - 1023, 1024)) + list(range(0, split - 1023, 1024))
                pages = pages[: rng.randrange(len(pages) + 1)]
                done = np.zeros(total, dtype=np.uint8)
                for page in pages:
                    assert page >= split or page + 1024 <= split
                    done[page : page + 1024] += 1
                for start in range(0, total, 1024):
                    if start not in pages:
                        done[start : start + 1024] += 1
                assert np.all(done == 1), (name, rank, split, total)


def test_g2_sequence_slot_isolation():
    """Verify G2_SEQUENCE handoff slots 0..5 cannot alias DB_SEQUENCE and host/device replay flags align."""
    stage = Path(__file__).resolve().parents[2] / "csrc/kernels/mega_moe/stage" / "mega_moe_w8a8_schedule_backward.hpp"
    source = stage.read_text(encoding="utf-8")
    # Both ownerDp (slots 2,3,5) and ownerFold (slot 4) must require a.experts >= 6U.
    dp_decl = source[source.index("const bool ownerDp =") : source.index(";", source.index("const bool ownerDp ="))]
    fold_decl = source[
        source.index("const bool ownerFold =") : source.index(";", source.index("const bool ownerFold ="))
    ]
    assert "a.experts >= 6U" in dp_decl, dp_decl
    assert "a.experts >= 6U" in fold_decl, fold_decl
    # Verify FlagAddress non-overlap for every legal experts >= 6.
    for experts in (6, 8, 16, 32):
        vcores = 64
        g2_lines = {(2 * experts + e) * vcores + w for e in range(6) for w in range(vcores)}
        db_lines = {(3 * experts + e) * vcores + w for e in range(experts) for w in range(vcores)}
        assert g2_lines.isdisjoint(db_lines), (experts, len(g2_lines & db_lines))
    # Verify a.pipeline zeroing matches backward.cpp has_replay_flags.
    assert "const bool hasReplayFlags = shared || replayByExpert || (SaveMode() == kSaveNone && a.replaySourceX);" in source
