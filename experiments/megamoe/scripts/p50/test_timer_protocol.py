"""Binary capture fixtures deliberately use small slot counts. They are never benchmark results."""

from array import array
from pathlib import Path
import gzip
import json
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest

import protocol
import render


SOURCE = Path(__file__).resolve().parents[4]


class TimerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.before = dict(sys.modules)
        cls.p, cls.parser, cls.bench = render.decoder(SOURCE)

    @classmethod
    def tearDownClass(cls):
        for name in (
            "ascend_deepep",
            "ascend_deepep._timer",
            "_captured",
            "_captured.protocol",
            "_captured.trace_parser",
            "_profile",
        ):
            if name in cls.before:
                sys.modules[name] = cls.before[name]
            else:
                sys.modules.pop(name, None)

    def binary(self, backward=False, families=46, flags=0x10102, overflow=False, missing=False, *, forward_wave=0):
        p = self.p
        size = p.layout(96, 16, with_waves=True, dynamic_count=families)
        data = array("q", [0]) * size["elements"]
        data[:16] = array(
            "q",
            [
                p.MAGIC,
                3 if backward else 2,
                96,
                16,
                int(backward),
                len(p.FIXED_NAMES),
                families,
                7,
                78080,
                4096,
                3584,
                1792,
                16,
                8,
                0,
                flags,
            ],
        )
        data[size["waves"] :] = array("q", [-1]) * (size["elements"] - size["waves"])

        def add(core, name, start, end, tag=0, *, wave_id=-1):
            family = p.dynamic_names(families).index(name)
            pos = size["counts"] + size["count_stride"] * core + family
            slot = data[pos]
            data[pos] += 1
            # The device stores one Wave ID per timing slot, not per timestamp word.
            timing_id = len(p.FIXED_NAMES) + family * size["capacity"] + slot
            base = p.HEADER_WORDS + core * size["stride"] + timing_id * 2
            data[base : base + 2] = array("q", [start, end])
            data[size["waves"] + core * size["wave_stride"] + timing_id] = wave_id
            meta = size["metadata"] + ((core * families + family) * 16 + slot) * 7
            data[meta : meta + 7] = array("q", [1 << 32, 1, 0, 0, 0, tag, 0])

        for core in range(96 - int(missing)):
            pos = 16 + core * size["stride"]
            data[pos : pos + 2] = array("q", [100000, 160000])
        add(0, "AIC_BW_DHP_WAIT" if backward else "AIC_GMM1_WAIT", 110000, 120000)
        if families == 42 and flags == 0x10002:
            names = ("AIC_BW_DW1", "AIC_BW_DW2", "AIC_BW_DX") if backward else ("AIC_GMM1", "AIC_GMM2")
            for i, name in enumerate(names):
                add(0, name, 121000 + i * 1000, 121500 + i * 1000, wave_id=-1 if backward else forward_wave)
        if families == 46:
            if backward:
                add(0, "AIC_BW_DW1", 111000, 113000, 0x4268)
                add(1, "AIV_BW_SWIGLU_GRAD", 121000, 129000)
                add(1, "AIV_BW_SWIGLU_GRAD", 122000, 122100, 0x4276)
                add(1, "AIV_BW_SWIGLU_GRAD", 124000, 124100, 0x4264)
                add(1, "AIV_BW_SWIGLU_GRAD", 128000, 128100, 0x4277)
                add(1, "AIV_REPLICA_W1", 130000, 131000, 0x4278)
                add(2, "AIV_BW_COMBINE_WAIT", 120000, 120500, 0x4271)
                add(2, "AIV_BW_DP_SEND", 123000, 125000, 0x4404)
            else:
                for c in range(96):
                    if c % 3:
                        for g in range(16):
                            add(c, "AIV_PIPELINE_PUBLISH", 121000 + g * 100, 121010 + g * 100, 0x10087)
                add(2, "AIV_PIPELINE_WAIT", 150000, 151000, 0x85)
        if overflow:
            data[size["counts"]] = 17
        return data.tobytes()

    def test_plain_forward_wave_ids(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "forward.bin"
            path.write_bytes(self.binary(families=42, flags=0x10002, forward_wave=3))
            rows, header = self.parser.decode(path, 0)
            self.assertIs(header["detail"], False)
            waves = {row["name"]: row["wave_id"] for row in rows if row["core_id"] == 0}
            self.assertEqual((waves["AIC_GMM1"], waves["AIC_GMM2"]), (3, 3))
            self.assertEqual(waves["KERNEL_TIMING"], -1)
            self.assertEqual(waves["AIC_GMM1_WAIT"], -1)
            path.write_bytes(self.binary(families=42, flags=0x10002, forward_wave=-1))
            with self.assertRaisesRegex(ValueError, r"AIC_GMM1: invalid Wave ID -1"):
                self.parser.decode(path, 0)

    def test_legacy_and_invalid_schema(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "timer"
            for count, compliance in ((42, False), (36, None), (46, True)):
                path.write_bytes(self.binary(families=count, flags=2))
                rows, header = self.parser.decode(path, 0)
                self.assertIs(header["detail"], compliance)
                wait = next(e for e in rows if e["name"] == "AIC_GMM1_WAIT")
                self.assertEqual(bool(wait["task"].get("wait_tile_detail")), bool(compliance))
            for data in (
                self.binary(overflow=True),
                self.binary(flags=0x20000),
                self.binary(flags=0x10002),
                self.binary()[:-8],
            ):
                path.write_bytes(data)
                with self.assertRaises(ValueError):
                    self.parser.decode(path, 0)

    def test_borrow_does_not_count_as_wait(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "timer"
            path.write_bytes(self.binary(True))
            rows, _ = self.parser.decode(path, 0)
            net = []
            stat = render.lane_stats([e for e in rows if e["core_id"] == 0], net)
            self.assertEqual(stat["visible_wait_ns"], 8000)
            self.assertEqual(stat["net_work_ns"], 2000)
            self.assertEqual(len(net), 1)
            self.assertEqual(stat["unmarked_ns"], 50000)

    def test_placement(self):
        copies = [[-1] * 8 for _ in range(32)]
        copies[1][0] = 2
        reports = [
            dict(
                rank=i,
                plan_digest="b" * 64,
                timer_plan_digest="b" * 64,
                replica_copies=copies,
                physical_slot_counts=[10] * 8 + [0] * 8,
            )
            for i in range(32)
        ]
        reports[1]["physical_slot_counts"][8] = 12
        self.assertEqual(render.placement(reports)["counts"][1][8], 12)
        copies[1][0] = 8  # A remote slot cannot be owned locally.
        with self.assertRaises(ValueError):
            render.placement(reports)
        copies[1][0] = 2
        reports[2]["timer_plan_digest"] = "a" * 64
        with self.assertRaises(ValueError):
            render.placement(reports)

    @unittest.skipUnless(shutil.which("node"), "JS runtime unavailable")
    def test_viewer_flex_roles(self):
        template = (render.HERE / "viewer.tpl").read_text(encoding="utf8")
        classify = template[template.index("const P=D.placement") : template.index("const valid=")]
        script = (
            """
        const assert=require('assert').strict;
        const D={blocks:[0,1],direction:'backward',names:[],placement:{
          home:2,copies:[[-1,-1],[0,-1]],counts:[[0,14,0,0],[4,6,9,0]]}};
        """
            + classify
            + """
        function role(r,n,x,a=0,b=1,f=0){
          return classify(r)([1,2,D.names.push(n)-1,x,a,b,0,-1,9,f]).role;
        }
        assert.equal(role(1,'AIC_BW_DW2',2),'part');
        assert.equal(role(1,'AIV_BW_COMBINE_PUT',2),'dx');
        assert.equal(role(1,'AIV_BW_DP_SEND_BATCH',0,10,8),'dp');
        assert.equal(role(1,'AIV_BW_DP_SEND_BATCH',0,8,8),'mixed');
        assert.equal(role(1,'AIV_BW_DP_SEND_BATCH',0,0,8),null);
        assert.equal(role(0,'AIV_BW_OWNER_DW1_SUM',0),'sum');
        assert.equal(role(1,'AIV_BW_EMPTY_EXPERT_RETIRE',3),undefined);
        assert.equal(role(1,'AIC_BW_DX_EARLY_GUEST_COUNT',1),null);
        assert.equal(role(1,'AIV_REPLICA_W1',0,0,1,0x4722),'weight');
        assert.equal(role(1,'AIV_BW_DISPATCH',2,0,128,0x2053),'vec');
        function event(t,name,x,a,b,flags=0){
          return [t,1,D.names.push(name)-1,x,a,b,-1,19,0,flags,32,3584,24];
        }
        const put=event(1,'AIV_BW_COMBINE_PUT',2,0,4);
        const home=event(2,'AIV_BW_COMBINE_PUT',1,3,2);
        const quiet=event(3,'AIV_BW_DX_QUIET_EVICT_WAIT',2,0,6,0x4272);
        resolveQuiet([quiet,home,put]);
        assert.equal(quiet.meta.role,'mixed');
        assert.deepEqual(quiet.meta.slots,[2,1]);
        assert.ok(describe(quiet).includes('24'));
        assert.ok(!describe(quiet).includes('K'));
        assert.equal(displayName(event(1,'AIC_BW_DX',2,0,1,0x4239)),'AIC_BW_DX_COLUMN_READY');
        assert.equal(displayName(event(1,'AIV_BW_DISPATCH',2,0,1,0x2053)),'AIV_BW_X_REQUANT_FIRST_TILE');
        assert.equal(displayName(event(1,'AIC_BW_DX_EARLY_GUEST_COUNT',1,0,5)),'AIC_BW_DX_EARLY_LOCAL_COUNT');
        """
        )
        subprocess.run(["node", "-"], input=script.encode(), check=True)
        forward = script.split("assert.equal(role")[0].replace("'backward'", "'forward'")
        subprocess.run(
            ["node", "-"],
            input=(
                forward
                + """
        assert.equal(role(1,'AIV_DISPATCH',1,3,6),'mixed');
        assert.equal(role(1,'AIC_GMM1',2),'cube');
        assert.equal(role(1,'AIV_SWIGLU',2),'vec');
        assert.equal(role(1,'AIV_COMBINE',2),'output');
        assert.equal(role(1,'AIV_EARLY_FOLD_PUBLISH',2),undefined);
        assert.equal(role(1,'AIV_COMBINE_QUIET_WAIT',2),undefined);
        assert.equal(role(1,'HIST_CORE',0),'plan');
        const get=[0,1,D.names.push('AIV_REPLICA_W1')-1,2,0,512,0,5,1,0x4711,32,3584,3584];
        assert.ok(describe(get,()=> 'rows').includes('QP 32'));
        const fold=[0,1,D.names.push('AIV_EARLY_FOLD_PUBLISH')-1,4,0,1,-1,-1,0,0x20287];
        assert.ok(describe(fold,(_,a,b)=>a+'+'+b).includes('1032+4'));
        assert.equal(displayName(fold),'AIV_POST_FENCE_FOLD');
        """
            ).encode(),
            check=True,
        )

    def test_final_packed_requires_one_fold_per_vector_lane(self):
        lanes = [[dict(name="AIV_UNPERMUTE")] if i % 3 else [] for i in range(96)]
        counts = dict(EARLY_FOLD=0, POST_FENCE_FOLD=0)
        render.check_final_fold(lanes, counts)
        with self.assertRaisesRegex(ValueError, "per-group fold"):
            render.check_final_fold(lanes, dict(counts, EARLY_FOLD=1))
        lanes[-1].clear()
        with self.assertRaisesRegex(ValueError, "AIV lane 95"):
            render.check_final_fold(lanes, counts)
        lanes[-1] = lanes[1] * 2
        with self.assertRaisesRegex(ValueError, "AIV lane 95"):
            render.check_final_fold(lanes, counts)

    def test_raw_to_views(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            raw = folder / "raw"
            out = folder / "out"
            timer = raw / "timer"
            timer.mkdir(parents=True)
            values = dict.fromkeys(protocol.OUTPUTS, "d" * 64)
            row = dict(
                entry_exact=True,
                timer_exact=True,
                output_sha256=values,
                timer_output_sha256=values,
                timer_output_tensor_specs={},
                output_tensor_specs={},
                plan_digest="e" * 64,
                timer_plan_digest="e" * 64,
                kernel_ms=dict(forward=[0.06], backward=[0.06]),
            )
            report = dict(
                ep=32,
                passed=True,
                ranks=[dict(rank=i, **row) for i in range(32)],
                config=dict(timer=True, timer_detail=True, warmup=0, loops=1, seq=4096, hidden=3584, ffn=1792, topk=8),
                wheel_sha256="c" * 64,
                source=dict(pipeline="optimized"),
            )
            (raw / "report.json").write_bytes(protocol.json_bytes(report))
            trace = [
                dict(name=name, ts=i * 1000, dur=60, ph="X", args={"Task Type": "KERNEL"})
                for i, name in enumerate(
                    (
                        "barrier_on_stream_kernel",
                        protocol.KERNELS["forward"],
                        "barrier_on_stream_kernel",
                        protocol.KERNELS["backward"],
                    )
                )
            ]
            profile = self.bench.extract_intervals(trace, protocol.KERNELS, 0, 1, "device")
            marks = self.p.RANK_PLANNER_MARKS
            planner = struct.pack("<" + "Q" * len(marks), *range(1, len(marks) + 1)) * 32
            forward, backward = self.binary(), self.binary(True)
            for rank in range(32):
                prefix = f"rank_{rank}_"
                capture = dict(
                    rank=rank,
                    world_size=32,
                    phases=["forward", "backward"],
                    planner_marks=marks,
                    libraries=dict(host={"sha256": "a" * 64}, device={"sha256": "b" * 64}),
                )
                (raw / (prefix + "profiler.json")).write_bytes(protocol.json_bytes(trace))
                (raw / (prefix + "profiler.intervals.json")).write_bytes(protocol.json_bytes(profile))
                (timer / (prefix + "capture.json")).write_bytes(protocol.json_bytes(capture))
                (timer / (prefix + "planner_time.bin")).write_bytes(planner)
                (timer / (prefix + "forward_time.bin")).write_bytes(forward)
                (timer / (prefix + "backward_time.bin")).write_bytes(backward)
            render.run(raw, out, SOURCE)
            audit = protocol.read_json(out / "timer_audit.json")
            self.assertEqual(audit["phases"]["forward"]["triggers"]["EARLY_FOLD"], 32 * 1024)
            for key in ("HP_STRIPE_READY", "DZ_ROW_READY", "DZ_TOKEN_READY", "W1_INTERLEAVED"):
                self.assertEqual(audit["phases"]["backward"]["triggers"][key], 32)
            for name in ("forward", "backward"):
                with gzip.open(out / (name + ".json.gz")) as f:
                    flat = json.load(f)
                self.assertEqual(len(flat["otherData"]["origins_ns"]), 32)
                self.assertEqual(flat["otherData"]["view"], "work-only")
                tracks = {(e["pid"], e["tid"]) for e in flat["traceEvents"] if e["name"] == "thread_name"}
                self.assertEqual(len(tracks), 32 * 96)
                stops = {}
                for e in flat["traceEvents"]:
                    if e["ph"] != "X":
                        continue
                    self.assertNotEqual(e["name"], "KERNEL_TIMING")
                    self.assertFalse(e["name"].endswith("WAIT"))
                    self.assertNotEqual(e["cat"], "planner")
                    key = (e["pid"], e["tid"])
                    lo, hi = (e["args"][v] for v in ("start_cycle", "end_cycle"))
                    self.assertGreaterEqual(lo, stops.get(key, 0))
                    stops[key] = hi
                with gzip.open(out / (name + "_full.json.gz")) as f:
                    self.assertTrue(any(e["name"] == "KERNEL_TIMING" for e in json.load(f)["traceEvents"]))
                for end in (".html", "_full.html"):
                    self.assertNotIn("__DATA__", (out / (name + end)).read_text("utf-8"))
            (timer / "rank_0_forward_time.bin").write_bytes(self.binary(missing=True))
            with self.assertRaises(ValueError):
                render.run(raw, folder / "failed", SOURCE)
            self.assertFalse((folder / "failed/timer_audit.json").exists())
            report["config"]["timer_detail"] = False
            report["source"]["timer_detail"] = False
            (raw / "report.json").write_bytes(protocol.json_bytes(report))
            for phase in ("forward", "backward"):
                data = self.binary(phase == "backward", families=42, flags=0x10002)
                for rank in range(32):
                    (timer / f"rank_{rank}_{phase}_time.bin").write_bytes(data)
            render.run(raw, folder / "plain", SOURCE)
            self.assertIs(protocol.read_json(folder / "plain/timer_audit.json")["detail"], False)
            (timer / "rank_0_forward_time.bin").write_bytes(forward)
            with self.assertRaises(ValueError):
                render.run(raw, folder / "mixed", SOURCE)

    def test_perfetto_wait_leaves_holes_and_keeps_borrowed_work(self):
        lane = [
            dict(name=n, start_cycle=a, end_cycle=b, task=task, core_id=0)
            for n, a, b, task in [
                ("KERNEL_TIMING", 0, 100, {}),
                ("PARENT", 10, 90, {}),
                ("AIC_WAIT", 20, 50, {}),
                ("BORROW_DW1", 30, 40, {}),
                ("AIV_INPUT_CROSS_RANK_SYNC", 60, 70, {}),
                ("AIV_REPLICA_W1", 75, 80, {"task_flags": 0x4722}),
            ]
        ]
        work = []
        stats = render.lane_stats(lane, work, render.perfetto_wait)
        self.assertEqual(work, [[1, 10, 20], [3, 30, 40], [1, 50, 60], [1, 70, 75], [1, 80, 90]])
        self.assertEqual(stats["visible_wait_ns"], 35)


if __name__ == "__main__":
    unittest.main()
