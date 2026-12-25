# Adapted from DeepGEMM-Ascend-public 5b92e13. See vendor/native_a4/LICENSE.
"""Allocate and decode native MegaMoE traces. The decoder does not require torch."""

import argparse
from array import array
from bisect import bisect_right
import csv
import json
from pathlib import Path
import sys


# Keep in sync with include/deep_gemm/mega_moe_timer.hpp.
TIMER_PROTOCOL_VERSION = 11
FIXED_NAMES = [
    'KERNEL_TIMING', 'AIV_METADATA', 'AIC_METADATA_WAIT', 'AIC_END_SYNC',
    'AIV_FINAL_CROSS_RANK_WAIT', 'AIV_OUTPUT_SYNC', 'AIV_FINAL_REDUCE_POLL',
]
DYNAMIC_NAMES_V4 = [
    'AIV_DISPATCH_WAIT', 'AIV_DISPATCH_ISSUE', 'AIV_DISPATCH_SYNC',
    'AIV_GMM1_PROLOGUE_ISSUE', 'AIV_GMM2_PROLOGUE_ISSUE', 'AIC_GMM1_WAIT',
    'AIC_GMM2_WAIT', 'AIC_GMM1_ISSUE', 'AIC_GMM2_ISSUE', 'AIC_SHARED_GMM1_ISSUE',
    'AIC_SHARED_GMM2_ISSUE', 'AIV_SWIGLU_ISSUE', 'AIV_SHARED_SWIGLU_ISSUE',
    'AIV_COMBINE_WAIT', 'AIV_SHARED_GMM2_WAIT', 'AIV_COMBINE_ISSUE', 'AIV_REDUCE_ISSUE',
    'AIV1_SCHED_POLL',
]
WORK_FAMILIES = ('AIV_DISPATCH_BLOCK', 'AIV_SWIGLU_TILE', 'AIV_SHARED_SWIGLU_TILE', 'AIV_COMBINE_BLOCK')
LEGACY_ISSUES = ('AIV_DISPATCH_ISSUE', 'AIV_SWIGLU_ISSUE', 'AIV_SHARED_SWIGLU_ISSUE', 'AIV_COMBINE_ISSUE')
_REPLACEMENTS = dict(zip(LEGACY_ISSUES, WORK_FAMILIES))
DYNAMIC_NAMES_V8 = [_REPLACEMENTS.get(name, name) for name in DYNAMIC_NAMES_V4]
DYNAMIC_NAMES = DYNAMIC_NAMES_V8 + ['AIV_COMBINE_URMA_SEND', 'AIV_COMBINE_CQE_WAIT',
                                    'AIV_COMBINE_MTE_PREFIX', 'AIV_COMBINE_MTE_DRAIN']
OBS_FAMILIES = ('AIC_GMM1_WAIT', 'AIC_GMM2_WAIT', 'AIV_COMBINE_MTE_PREFIX')
MAX_DYNAMIC_ITER = 8192
N_CORE_COUNT = 96


def _counter_stride(families):
    return ((len(FIXED_NAMES) + len(families) * MAX_DYNAMIC_ITER) * 2 + 15) // 16 * 16


COUNTERS_PER_CORE = _counter_stride(DYNAMIC_NAMES)
V8_COUNTERS_PER_CORE = _counter_stride(DYNAMIC_NAMES_V8)
DYNAMIC_ITER_PER_CORE = (len(DYNAMIC_NAMES) + 15) // 16 * 16
N_TIMING_COUNTER = N_CORE_COUNT * COUNTERS_PER_CORE
N_TIMING_COUNT_END = N_TIMING_COUNTER + N_CORE_COUNT * DYNAMIC_ITER_PER_CORE
MAX_TAGGED_ITER = 256
TAG_FAMILIES_V4 = ('AIV_DISPATCH_WAIT', 'AIV_DISPATCH_ISSUE', 'AIV_DISPATCH_SYNC', 'AIC_GMM1_ISSUE')
TAG_FAMILIES = ('AIV_DISPATCH_WAIT', 'AIV_DISPATCH_SYNC', 'AIC_GMM1_ISSUE')
TAGS_PER_CORE = len(TAG_FAMILIES) * MAX_TAGGED_ITER
OLD_COUNT_END = N_CORE_COUNT * (V8_COUNTERS_PER_CORE + DYNAMIC_ITER_PER_CORE)
V4_BUFFER_SIZE = OLD_COUNT_END + N_CORE_COUNT * len(TAG_FAMILIES_V4) * MAX_TAGGED_ITER
WORK_TAG_BASE = N_TIMING_COUNT_END + N_CORE_COUNT * TAGS_PER_CORE
WORK_TAGS_PER_CORE = len(WORK_FAMILIES) * MAX_DYNAMIC_ITER
V8_BUFFER_SIZE = OLD_COUNT_END + N_CORE_COUNT * TAGS_PER_CORE + (N_CORE_COUNT // 3) * WORK_TAGS_PER_CORE
OBS_TAG_BASE = WORK_TAG_BASE + (N_CORE_COUNT // 3) * WORK_TAGS_PER_CORE
AIV0_WORK_TAG_BASE = OBS_TAG_BASE + (N_CORE_COUNT // 3) * len(OBS_FAMILIES) * MAX_DYNAMIC_ITER
V9_BUFFER_SIZE = V8_BUFFER_SIZE + (N_CORE_COUNT // 3) * 2 * MAX_DYNAMIC_ITER
TOTAL_BUFFER_SIZE = AIV0_WORK_TAG_BASE + (N_CORE_COUNT // 3) * 2 * MAX_DYNAMIC_ITER
VERSION_OFFSET = COUNTERS_PER_CORE - 1
CYCLES_PER_US = 1000  # asc_get_system_cycle uses the 1 GHz system counter.

LANES = ('AIC', 'AIV0', 'AIV1')
TRACKS = ('AIC_0', 'AIV_0', 'AIV_1_Dispatch', 'AIV_1_SwiGLU', 'AIV_1_Combine')
WORK_TRACK = dict(zip(WORK_FAMILIES, (2, 3, 3, 4)))
WORK_TRACK.update(AIV_COMBINE_URMA_SEND=4, AIV_COMBINE_CQE_WAIT=5)
AIV0_ONLY = {'AIV_METADATA', 'AIV_GMM1_PROLOGUE_ISSUE', 'AIV_GMM2_PROLOGUE_ISSUE'}
AIV_BOTH = {'AIV_REDUCE_ISSUE', 'AIV_FINAL_CROSS_RANK_WAIT', 'AIV_OUTPUT_SYNC', 'AIV_FINAL_REDUCE_POLL'}
ENVELOPES = {'KERNEL_TIMING', 'AIV1_SCHED_POLL', 'AIV_FINAL_REDUCE_POLL'}


def allocate_timer(device):
    import torch

    return torch.zeros(TOTAL_BUFFER_SIZE, dtype=torch.int64, device=device)


def category(family):
    if family in WORK_FAMILIES:
        return 'completion'
    if family == 'AIV_COMBINE_MTE_PREFIX':
        return 'flag_publication'
    if family == 'AIV_COMBINE_MTE_DRAIN':
        return 'native_sync'
    if family == 'AIV_COMBINE_URMA_SEND' or family.endswith('_ISSUE'):
        return 'issue'
    if family.endswith('_WAIT'):
        return 'native_wait'
    if family.endswith('_SYNC'):
        return 'native_sync'
    if family.endswith('_POLL'):
        return 'poll_envelope'
    return 'scalar_envelope'


def _work_tag(raw, core, family, index, base, protocol, lane_idx):
    pos = base + core * WORK_TAGS_PER_CORE + WORK_FAMILIES.index(family) * MAX_DYNAMIC_ITER + index
    if lane_idx == 1:
        pos = (V8_BUFFER_SIZE if protocol == 9 else AIV0_WORK_TAG_BASE) + (core * 2 + WORK_FAMILIES.index(family) - 1) * MAX_DYNAMIC_ITER + index
    tag = int(raw[pos])
    block, n = tag & 0xffffff, (tag >> 24) & 0xffff
    rows, phase, pairs = (tag >> 40) & 0x3ff, (tag >> 50) & 3, (tag >> 52) & 15
    urma = (tag >> 56) & 1
    if tag >> 57 or (protocol >= 10 and urma) or not 1 <= rows <= 256 or pairs * 2 > rows:
        raise ValueError(f'invalid {family}[{index}] work tag {tag}')
    args = dict(m_block=block, rows=rows)
    if family in ('AIV_SWIGLU_TILE', 'AIV_SHARED_SWIGLU_TILE'):
        args['n_block'] = n
    else:
        args['pass_id'] = phase
        if family == 'AIV_DISPATCH_BLOCK':
            args['dispatch_pairs'] = pairs
        elif protocol in (8, 9):
            args['completion'] = 'CQ+MTE3' if urma else 'MTE3'
    return args


def _decode(raw, rank):
    versions = {V4_BUFFER_SIZE: 4, V8_BUFFER_SIZE: 8, V9_BUFFER_SIZE: 9, AIV0_WORK_TAG_BASE: 10, TOTAL_BUFFER_SIZE: TIMER_PROTOCOL_VERSION}
    protocol = versions.get(len(raw))
    if protocol is None:
        raise ValueError(f'rank {rank}: unsupported length {len(raw)} int64 values')
    dynamic = {4: DYNAMIC_NAMES_V4, 8: DYNAMIC_NAMES_V8, 9: DYNAMIC_NAMES_V8, 10: DYNAMIC_NAMES, 11: DYNAMIC_NAMES}[protocol]
    stride = _counter_stride(dynamic)
    counters_end = stride * N_CORE_COUNT
    count_end = counters_end + N_CORE_COUNT * DYNAMIC_ITER_PER_CORE
    tags = TAG_FAMILIES_V4 if protocol == 4 else TAG_FAMILIES
    events = []
    for lane in range(N_CORE_COUNT):
        core, lane_idx = divmod(lane, len(LANES))
        base = lane * stride
        count_base = counters_end + lane * DYNAMIC_ITER_PER_CORE
        version = int(raw[base + stride - 1])
        if version != protocol:
            raise ValueError(f'rank {rank} lane {lane}: timer version {version}, expected {protocol}; '
                             'check that the kernel finished and the wheel/JIT headers match the decoder')
        first, last = int(raw[base]), int(raw[base + 1])
        if not 0 < first <= last:
            raise ValueError(f'rank {rank} lane {lane}: invalid kernel clock range {first}, {last}')

        def record(family, index, slot, optional=False):
            start, end = int(raw[base + slot * 2]), int(raw[base + slot * 2 + 1])
            if optional and start == end == 0:
                return
            if not first <= start <= end <= last:
                raise ValueError(f'rank {rank} lane {lane}: invalid {family}[{index}] range {start}, {end}')
            if protocol in (9, 11) and lane_idx == 2 and family == 'AIV_GMM1_PROLOGUE_ISSUE':
                family = 'AIV_SHARED_INPUT_EXPAND'
            if protocol in (9, 11) and family in ('AIV_SWIGLU_TILE', 'AIV_SHARED_SWIGLU_TILE'):
                allowed = (1, 2)
            elif family.startswith('AIC_'):
                allowed = (0,)
            elif family in AIV0_ONLY:
                allowed = (1,)
            elif family in AIV_BOTH:
                allowed = (1, 2)
            elif family.startswith(('AIV_', 'AIV1_')):
                allowed = (2,)
            else:
                allowed = (0, 1, 2)
            if lane_idx not in allowed:
                raise ValueError(f'rank {rank} lane {lane}: unexpected event {family}')
            tile, rows = None, None
            args = {}
            if family in WORK_FAMILIES:
                args = _work_tag(raw, core, family, index, count_end + N_CORE_COUNT * TAGS_PER_CORE, protocol, lane_idx)
                if family != 'AIV_SHARED_SWIGLU_TILE':
                    tile = args['m_block']
                if family == 'AIV_DISPATCH_BLOCK':
                    rows = args['rows']
            elif protocol >= 10 and family in OBS_FAMILIES:
                pos = OBS_TAG_BASE + (core * len(OBS_FAMILIES) + OBS_FAMILIES.index(family)) * MAX_DYNAMIC_ITER
                tag = int(raw[pos + index])
                if tag < 2:
                    raise ValueError(f'rank {rank} lane {lane}: missing {family}[{index}] observation tag')
                if family == 'AIV_COMBINE_MTE_PREFIX':
                    args['block_end'] = (tag >> 1) - 1
                    if tag & 1:
                        args['local_progress'] = True
                else:
                    args.update(m_block=(tag >> 1) - 1, shared=bool(tag & 1))
            elif family in tags and 0 <= index < MAX_TAGGED_ITER:
                tag = int(raw[count_end + (lane * len(tags) + tags.index(family)) * MAX_TAGGED_ITER + index])
                if tag < 2 or (family != 'AIV_DISPATCH_ISSUE' and tag & 1):
                    raise ValueError(f'rank {rank} lane {lane}: missing or invalid {family}[{index}] tile tag {tag}')
                tile = (tag >> 1) - 1
                if family == 'AIV_DISPATCH_ISSUE':
                    rows = 1 + (tag & 1)
            events.append((rank, core, LANES[lane_idx], family, index, start, end, tile, rows, args))

        for slot, family in enumerate(FIXED_NAMES):
            record(family, -1, slot, optional=slot != 0)
        for event_type, family in enumerate(dynamic):
            count = int(raw[count_base + event_type])
            if not 0 <= count <= MAX_DYNAMIC_ITER:
                raise ValueError(f'rank {rank} lane {lane}: {family} count {count} exceeds capacity '
                                 f'{MAX_DYNAMIC_ITER} or is invalid; refusing a truncated trace')
            offset = len(FIXED_NAMES) + event_type * MAX_DYNAMIC_ITER
            for index in range(count):
                record(family, index, offset + index)
    if protocol >= 10:
        _resolve_publications(events)
    return protocol, events


def _resolve_publications(events):
    """Use the native publication boundary for each work family."""
    dispatch, publications = {}, {}
    for _, core, _, family, index, _, end, tile, _, args in events:
        if family == 'AIV_DISPATCH_SYNC':
            # Each core publishes once per routed block in ascending order, including
            # zero-row owners. Early records also carry an explicit block tag.
            dispatch[core, tile if tile is not None else index] = end
        elif family == 'AIV_COMBINE_MTE_PREFIX':
            boundary = ('AIV1_combine_sent_submitted' if args.get('local_progress')
                        else 'AIV1_peer_prefix_stores_submitted')
            publications.setdefault(core, {})[args['block_end']] = (end, boundary)
    limits = {core: sorted(windows) for core, windows in publications.items()}

    for i, event in enumerate(events):
        _, core, _, family, _, start, producer_end, _, _, args = event
        if family not in WORK_FAMILIES:
            continue
        block = args['m_block']
        observed = producer_end
        if family == 'AIV_COMBINE_BLOCK':
            # With in-band sentinels, the row store itself publishes readiness.
            # A core without a recorded local flag also ends at its last row submission.
            boundary = 'AIV1_mte_row_stores_submitted'
            windows = limits.get(core, ())
            index = bisect_right(windows, block)
            if index < len(windows):
                limit = windows[index]
                observed, boundary = publications[core][limit]
                args['block_end'] = limit
        elif family == 'AIV_DISPATCH_BLOCK':
            boundary = 'AIV1_dispatched_submitted'
            observed = dispatch.get((core, block))
        else:
            boundary = 'AIV1_linear1_ready_submitted'
        if observed is None or observed < start:
            raise ValueError(f'core {core}: missing or invalid {boundary} for {family} block {block}')
        args.update(producer_end_cycle=producer_end, completion=boundary)
        events[i] = (*event[:6], observed, *event[7:])


def decode(raw, rank=0):
    """Preserve the nine-field event tuple used by offline analysis."""
    return [event[:9] for event in _decode(raw, rank)[1]]


def _track(lane, family):
    if lane == 'AIC':
        return None if family.endswith('_WAIT') else 0
    if lane == 'AIV0':
        return 1
    if family == 'AIV_SHARED_INPUT_EXPAND':
        return 2
    return WORK_TRACK.get(_REPLACEMENTS.get(family, family))


def export_trace(raw, directory, rank=0, clock_alignment=None):
    """Write a lossless cycle CSV and compact Chrome/Perfetto JSON for one rank."""
    protocol, events = _decode(raw, rank)
    offset = clock_alignment['offset_cycles'] if clock_alignment else 0
    origin = clock_alignment['reference_cycle'] if clock_alignment else min(event[5] for event in events)
    tracks = (*TRACKS, 'AIV_1_Combine_CQE') if protocol >= 10 else TRACKS
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    stem = f'rank{rank:04d}_timer'
    with (directory / f'{stem}.csv').open('w', encoding='utf-8', newline='') as out:
        writer = csv.writer(out)
        details = ('m_block', 'n_block', 'pass_id', 'rows', 'dispatch_pairs', 'completion')
        if protocol >= 10:
            details += ('producer_end_cycle', 'shared', 'block_end')
        writer.writerow(('rank', 'core', 'lane', 'family', 'local_index', 'start_cycle', 'end_cycle',
                         'routed_tile', 'dispatch_rows', 'category', *details))
        for event in events:
            writer.writerow((*event[:9], category(event[3]), *(event[9].get(k) for k in details)))

    with (directory / f'{stem}.json').open('w', encoding='utf-8') as out:
        # Stream JSON records: don't keep a second full list of Python event objects.
        out.write('{"traceEvents":[')
        for lane in range(N_CORE_COUNT // len(LANES) * len(tracks)):
            core, lane_idx = divmod(lane, len(tracks))
            label = tracks[lane_idx]
            for name, args in (('thread_name', {'name': f'group_{core:02d}_{label}'}),
                               ('thread_sort_index', {'sort_index': lane})):
                if lane or name != 'thread_name':
                    out.write(',')
                json.dump(dict(ph='M', name=name, pid=rank, tid=lane, args=args), out, separators=(',', ':'))
        visible = 0
        for _, core, lane, family, index, start, end, tile, rows, details in events:
            track = _track(lane, family)
            if track is None:
                continue
            name = family if index < 0 else f'{family}_{index}'
            tid = core * len(tracks) + track
            duration = (end - start) / CYCLES_PER_US
            event = dict(ph='X', name=name, cat=category(family), pid=rank, tid=tid,
                         ts=(start + offset - origin) / CYCLES_PER_US)
            if family in ENVELOPES:
                # 包络与实际工作重叠，用同轨标记保留区间，避免查看器再堆一层泳道。
                event.update(ph='i', s='t', args={'duration_us': duration})
            else:
                event['dur'] = duration
            if details:
                event['args'] = details
            if tile is not None:
                event.setdefault('args', {})['routed_tile'] = tile
                if rows is not None:
                    event['args']['dispatch_rows'] = rows
            out.write(',')
            json.dump(event, out, separators=(',', ':'))
            visible += 1
        out.write('],"metadata":')
        json.dump(dict(timer_protocol=protocol, cycles_per_us=CYCLES_PER_US,
                       raw_event_count=len(events), visible_event_count=visible,
                       origin_cycle=origin, clock_alignment=clock_alignment,
                       kernel_span_us=(max(event[6] for event in events if event[3] == 'KERNEL_TIMING') -
                                       min(event[5] for event in events if event[3] == 'KERNEL_TIMING')) / CYCLES_PER_US,
                       envelopes='Thread markers carry the full interval in args.duration_us',
                       clock='rank0-calibrated' if clock_alignment else 'rank-relative; not synchronized across ranks',
                       issue='Scalar command issue, not hardware completion',
                       poll='Scalar polling envelopes can include useful work; gaps are not proof of idle hardware',
                       dispatch_sync='producer AIV1 submitted its block progress after payload stores' if protocol >= 10 else
                                     'payload drain and progress submission; GMM1 issue marks consumer observation',
                       tags=f'Work spans carry full M/N or pass tags. Early issue/wait tags cover {MAX_TAGGED_ITER} records.',
                       index='sequence within this lane and event family, not a global tile ID'),
                  out, separators=(',', ':'))
        out.write('}\n')
    return len(events)


def main():
    parser = argparse.ArgumentParser(description='Decode a little-endian int64 timer buffer without an NPU')
    parser.add_argument('raw', type=Path, help='raw snapshot, e.g. timer.cpu().numpy().tofile(path)')
    parser.add_argument('--out-dir', required=True, type=Path)
    parser.add_argument('--rank', default=0, type=int)
    args = parser.parse_args()
    size = args.raw.stat().st_size
    if size not in (V4_BUFFER_SIZE * 8, V8_BUFFER_SIZE * 8, V9_BUFFER_SIZE * 8, AIV0_WORK_TAG_BASE * 8, TOTAL_BUFFER_SIZE * 8):
        parser.error(f'expected a v4, v8, v9, v10 or v{TIMER_PROTOCOL_VERSION} timer buffer')
    raw = array('q')
    with args.raw.open('rb') as stream:
        raw.fromfile(stream, size // 8)
    if sys.byteorder != 'little':
        raw.byteswap()
    print(f'{export_trace(raw, args.out_dir, args.rank)} events written to {args.out_dir}')


if __name__ == '__main__':
    main()
