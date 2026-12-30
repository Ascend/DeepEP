"""Mocked orchestration, device admission, scheduling, and measurement checks."""

import contextlib
import gzip
import io
import json
import shlex
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import build_release
import compare
import controller
import host
import protocol
import quality
import verify
import worker


class BuildRecipeTest(unittest.TestCase):
    def test_cache_requires_requested_profile_even_with_same_source(self):
        lock = source()
        candidate = dict(perf_release="/releases/perf", build_mode="flexbal_dev")
        proof = dict(
            commit=lock["commit"],
            tree=lock["tree"],
            wheel_sha256="a" * 64,
            native_payload=dict.fromkeys(protocol.native_payload_names("full"), "b" * 64),
            build=dict(megamoe=dict(build_mode="full")),
        )
        with tempfile.TemporaryDirectory() as tmp:
            config = dict(root="/share", inputs=lock, candidate=candidate)
            bench = controller.Benchmark(config, controller.arguments(["--perf-only"]), Path(tmp))
            bench.lock, bench.write, bench.ssh.run = lock, Mock(), Mock()
            bench.ssh.run.return_value = SimpleNamespace(returncode=0, stdout=json.dumps(proof).encode())
            with self.assertRaisesRegex(ValueError, "wheel mode"):
                bench.cache("perf")
            bench.write.assert_not_called()
            proof["build"]["megamoe"]["build_mode"] = "flexbal_dev"
            proof["native_payload"] = dict.fromkeys(protocol.native_payload_names("flexbal_dev"), "b" * 64)
            bench.ssh.run.return_value.stdout = json.dumps(proof).encode()
            bench.cache("perf")
            self.assertEqual(bench.phase_data["perf"]["wheel_sha256"], proof["wheel_sha256"])

    def test_all_payloads_are_required_and_identified(self):
        lock = source()
        for mode, count in (("full", 3), ("w8a8_train", 3), ("flexbal_train", 3), ("flexbal_dev", 3)):
            payload = {
                p.replace("_C.so", "_C.cpython-312-aarch64-linux-gnu.so"): "b" * 64
                for p in protocol.native_payload_names(mode)
            }
            self.assertEqual(len(payload), count)
            proof = dict(
                commit=lock["commit"],
                tree=lock["tree"],
                wheel_sha256="a" * 64,
                native_payload=payload,
                build=dict(megamoe=dict(build_mode=mode)),
            )
            protocol.validate_proof(proof, lock)
            payload.pop("deep_ep_experimental/megamoe/libmegamoe_kernel.so")
            with self.assertRaisesRegex(ValueError, "native payloads"):
                protocol.validate_proof(proof, lock)
            payload["deep_ep_experimental/megamoe/unrelated.so"] = "b" * 64
            with self.assertRaisesRegex(ValueError, "Invalid native payload"):
                protocol.validate_proof(proof, lock)

    def test_runtime_barrier_and_timer_modes(self):
        script = (
            "commit=" + "a" * 40 + "\ntree=" + "b" * 40 + "\n"
            "export DEEPEP_MEGAMOE_BENCH_LAUNCH_BARRIER=ON DEEPEP_MEGAMOE_TIMER_DETAIL=OFF\n"
            "from deep_ep_experimental.megamoe import _C\n"
            'for f in (Path(core.__file__),Path(_C.__file__),Path(_C.__file__).with_name("libmegamoe_kernel.so")):\n'
            "    pass\n"
            'assert meta["megamoe"]["udma"] and meta["megamoe"]["bench_launch_barrier"] '
            'and not meta["megamoe"]["timer_detail"]\n'
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "build").mkdir()
            (root / "build/candidate.sh").write_bytes(script.encode())
            (root / "build/precompile-native.py").write_bytes(b"")
            (root / "build-dependencies.sha256").write_bytes(b"hash  /reference/input\n")
            locked = {key: build_release.sha256(root / key) for key in build_release.TEMPLATES}
            with patch.dict(build_release.TEMPLATES, locked):
                for kind, detail in (("perf", True), ("timer", True), ("timer", False)):
                    candidate = dict(commit="c" * 40, tree="d" * 40, timer_detail=detail)
                    files = build_release.render(root, kind, candidate, "e" * 64)
                    recipe = files["build/candidate.sh"].decode()
                    self.assertNotIn("bench_launch_barrier", recipe.lower())
                    enabled = kind == "timer" and detail
                    self.assertIn("export DEEPEP_MEGAMOE_TIMER_DETAIL=" + ("ON" if enabled else "OFF"), recipe)
                    self.assertIn('assert meta["megamoe"]["udma"] and meta["megamoe"]["timer_detail"] ==', recipe)
                    self.assertIn("assert bool(_C.timer_detail_enabled) ==", recipe)
                    self.assertIn("from deep_ep_experimental.megamoe._flexbal.api import _extension", recipe)
                    self.assertIn('Path(_C.__file__).parent.glob("*.so")', recipe)
                    self.assertIn("export DEEPEP_MEGAMOE_BUILD_MODE=full\n", recipe)
                    candidate["build_mode"] = "flexbal_dev"
                    fast = build_release.render(root, kind, candidate, "e" * 64)["build/candidate.sh"].decode()
                    self.assertIn("export DEEPEP_MEGAMOE_BUILD_MODE=flexbal_dev\n", fast)
                    self.assertIn('assert _C.build_mode == meta["megamoe"]["build_mode"] == "flexbal_dev"', fast)
                with self.assertRaisesRegex(ValueError, "W8A8 training"):
                    build_release.render(root, "perf", dict(candidate, build_mode="bf16_train"), "e" * 64)


class PulseTest(unittest.TestCase):
    def test_control_frames(self):
        reader = host.ControlReader()
        with (
            patch.object(host.sys, "stdin") as stream,
            patch.object(host.select, "select") as wait,
            patch.object(host.os, "read") as recv,
        ):
            stream.fileno.return_value = 7
            wait.return_value = ([7], [], [])
            recv.side_effect = [b"go\npulse\npu", b"lse\npulse\n", b"pul", b"se\n", b""]
            self.assertEqual(reader(1), "go")
            self.assertEqual(reader(1), "pulse")
            self.assertIsNone(reader(0))
            self.assertEqual(reader(1), "pulse")
            with self.assertRaisesRegex(RuntimeError, "disconnected"):
                reader(1)
            for bad in (b"pulse\ngo\n", b"bad\n", b"x" * 7):
                recv.side_effect = [bad]
                with self.assertRaises(RuntimeError):
                    host.ControlReader()(1)


def state(*, healthy=True, mount="nfs 192.0.2.1:/share /share", **extra):
    snapshot = dict(
        ok=list("01234567") if healthy else list("1234567"),
        idle=list("01234567"),
        npu_pids=[],
        fuser_pids=[],
        reserved={},
    )
    snapshot.update(extra)
    return dict(snapshot=snapshot, environment=dict(mount=mount, uid=1001, gid=1001))


def source():
    return dict(
        commit="1" * 40,
        tree="2" * 40,
        nodes=list(protocol.NODE_ORDER[:4]),
        bwd_qp4=False,
        bwd_w1_mte=False,
        timer_detail=True,
        image="sha256:" + "3" * 64,
        pipeline="auto",
        planner="device",
        protocol="4" * 64,
        route_sha256=protocol.ROUTE_SHA256,
        meta_sha256=protocol.META_SHA256,
        capacity=78080,
        frames=1,
    )


class TrainReplayTests(unittest.TestCase):
    def test_native_defaults_and_source_identity(self):
        for policy, fwd, bwd in (("fp32_baseline", 14839, 2494980), ("fp32_replay", 16119, 2208527)):
            lock = dict(source(), train_policy=policy, capacity=37888)
            config = protocol.phase_config(lock, "perf")
            self.assertEqual(protocol.expected_forward_flags(lock), fwd)
            self.assertEqual(config["backward_transport_flags"], bwd)
            self.assertEqual(config["weight_grad_dtype"], "fp32")
            self.assertEqual(config["weight_provider"], "slot0")
            self.assertEqual((config["swiglu_limit"], config["routed_scaling_factor"]), (10, 2.5))
            self.assertEqual(protocol.identity(lock)["train_policy"], policy)
            for bad in [dict(model="1t"), dict(capacity=78080), dict(pipeline="legacy")]:
                with self.assertRaises(ValueError):
                    protocol.phase_config(dict(lock, **bad), "perf")


class SelectionTests(unittest.TestCase):
    def test_probe_waits_before_using_busy_cohort(self):
        nodes = list(protocol.NODE_ORDER[:4])
        args = controller.arguments(["--nodes", ",".join(nodes), "--wait-for-idle", "20", "--perf-only"])
        with tempfile.TemporaryDirectory() as folder:
            bench = controller.Benchmark(dict(root="/share/bin", inputs=source()), args, Path(folder))
            bench.nodes = nodes
            bench.admission_environment = {node: state()["environment"] for node in nodes}
            elapsed, reads = [0], []

            def status(node, task):
                self.assertEqual(task, "status")
                reads.append(node)
                return state(npu_pids=[20]) if elapsed[0] == 0 else state()

            def advance(seconds):
                elapsed[0] += seconds

            with (
                patch.object(bench, "host_json", side_effect=status),
                patch.object(controller.time, "monotonic", side_effect=lambda: elapsed[0]),
                patch.object(controller.time, "sleep", side_effect=advance),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                bench.wait_for_idle()
            self.assertEqual(elapsed[0], 6)
            self.assertCountEqual(reads, nodes * 2)

    def test_frozen_p90_is_distinct_and_perf_only(self):
        lock = dict(source(), route_sha256=protocol.P90_ROUTE_SHA256, meta_sha256=protocol.P90_META_SHA256)
        self.assertEqual(protocol.phase_config(lock, "perf")["routes"], "/runbench/routes/dev_p90.npy")
        self.assertEqual(protocol.workload(lock)[2], 77889)
        with self.assertRaises(ValueError):
            protocol.workload(dict(lock, meta_sha256=protocol.META_SHA256))
        with tempfile.TemporaryDirectory() as folder:
            config = dict(root="/share/bin", inputs=lock)
            with self.assertRaisesRegex(ValueError, "P90 supports"):
                controller.Benchmark(config, controller.arguments([]), Path(folder))
            bench = controller.Benchmark(config, controller.arguments(["--perf-only"]), Path(folder))
            self.assertIn("-ep32-p90-", bench.run_id)

    def test_prepares_the_exact_protocol_from_the_controller(self):
        node = "lab1-1"
        runner = object.__new__(controller.Benchmark)
        runner.nodes, runner.lead, runner.run_id = [node], node, "test-run"
        runner.root, runner.run = "/share/bench", "/share/bench/results/test-run"
        runner.config = dict(account="runner", group=1001, inputs={"directory": "/share/inputs"})
        runner.lock = source()
        runner.ssh, runner.write, runner.publish = Mock(), Mock(), Mock()
        payload = {"controller.py": b"local controller version\n", "worker.py": b"local worker version\n"}
        with contextlib.redirect_stdout(io.StringIO()):
            runner.prepare(payload, {node: state()})
        staging = runner.ssh.run.call_args_list[1]
        with tarfile.open(fileobj=io.BytesIO(staging.kwargs["data"]), mode="r:gz") as archive:
            for name, expected in payload.items():
                self.assertEqual(archive.extractfile(name).read(), expected)
            self.assertEqual(json.load(archive.extractfile("source_lock.json")), runner.lock)
        self.assertNotIn("/share/bench/p50/", staging.args[1])

    def test_atomic_metadata_failover_preserves_device_order(self):
        cohort = list(protocol.NODE_ORDER[:4])
        runner = object.__new__(controller.Benchmark)
        runner.nodes, runner.lead, runner.run = cohort[:], cohort[0], "/share/run"
        runner.ssh = Mock()
        runner.ssh.run.side_effect = [RuntimeError("transport interrupted"), None]
        runner.write("summary.json", b"payload")
        self.assertEqual(runner.nodes, cohort)
        self.assertEqual(runner.lead, cohort[1])
        a, b = runner.ssh.run.call_args_list
        self.assertNotEqual(a.args[1], b.args[1])
        self.assertIn("sha256sum -c", b.args[1])
        self.assertEqual(gzip.decompress(b.kwargs["data"]), b"payload")

    def test_auto_uses_healthy_idle_common_share(self):
        states = dict.fromkeys(protocol.NODE_ORDER, state())
        states["lab1-5"] = state(fuser_pids=[4321])
        states["lab1-6"] = state(reserved={"0": ["reserved"]})
        states["lab1-7"] = state(healthy=False)
        states["lab1-3"] = state(mount="nfs 192.0.2.2:/share /share")
        with self.assertRaises(controller.BusyError):
            controller.select_cohort(states, None)
        states["lab1-6"] = state()
        self.assertEqual(controller.select_cohort(states, None), ["lab1-1", "lab1-2", "lab1-6", "lab1-8"])

    def test_explicit_cohort_preserves_order_or_fails(self):
        states = dict.fromkeys(protocol.NODE_ORDER, state())
        order = ["lab1-6", "lab1-1", "lab1-5", "lab1-2"]
        self.assertEqual(controller.select_cohort(states, order), order)
        states["lab1-1"] = state(healthy=False, npu_pids=[1234])
        with self.assertRaises(controller.BusyError):
            controller.select_cohort(states, order)
        self.assertEqual(controller.select_cohort(states, order, probe_only=True), order)

    def test_fallback_rack_requires_four_nodes_and_keeps_lab1_priority(self):
        primary = ["lab1-1", "lab1-2", "lab1-5", "lab1-6"]
        alternate = ["lab11-1", "lab11-2", "lab11-5", "lab11-8"]
        states = dict.fromkeys(primary + alternate[:-1], state())
        states[primary[-1]] = state(healthy=False)
        with self.assertRaises(controller.BusyError):
            controller.select_cohort(states, None)
        states[alternate[-1]] = state()
        self.assertEqual(controller.select_cohort(states, None), alternate)
        states[primary[-1]] = state()
        self.assertEqual(controller.select_cohort(states, None), primary)

    def test_cli_modes_and_eligibility(self):
        args = controller.arguments(
            ["--timer-only", "--reference", "p50-pass", "--pipeline", "legacy", "--planner", "owner_cost"]
        )
        self.assertEqual((args.reference, args.pipeline, args.planner), ("p50-pass", "legacy", "owner_cost"))
        invalid = (
            ("--timer-only",),
            ("--reference", "a"),
            ("--timer-only", "--reference", "../a"),
            ("--pipeline", "legacy", "--bwd-qp4"),
            ("--pipeline", "legacy", "--bwd-w1-mte"),
            ("--bwd-qp4", "--no-bwd-qp4"),
            ("--probe", "--perf-only"),
            ("--nodes", "lab1-1,lab1-2,lab1-4,lab1-5"),
            ("--nodes", "lab11-1,lab11-2,lab1-5,lab11-6"),
            ("--nodes", "lab1-1,lab1-1,lab1-5,lab1-6"),
        )
        for argv in invalid:
            with self.subTest(argv=argv), contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                controller.arguments(argv)

    def test_timer_reference_source_and_order(self):
        original = source()
        plain = dict(original, timer_detail=False)
        self.assertFalse(protocol.phase_config(plain, "perf")["timer_detail"])
        self.assertFalse(protocol.phase_config(plain, "timer")["timer_detail"])
        self.assertTrue(protocol.phase_config(plain, "timer")["timer"])
        self.assertTrue(protocol.phase_config(original, "timer")["timer_detail"])
        with self.assertRaises(ValueError):
            protocol.validate_reference(plain, original)
        protocol.validate_reference(source(), original)
        for change in (
            dict(nodes=original["nodes"][::-1]),
            dict(commit="b" * 40),
            dict(planner="owner_cost"),
            dict(pipeline="legacy"),
            dict(route_sha256="1" * 64),
            dict(protocol="0" * 64),
        ):
            with self.assertRaises(ValueError):
                protocol.validate_reference(dict(original, **change), original)


class TransportTests(unittest.TestCase):
    def discover(self, argv, prior=None, *, build_mode=None, train_policy=None, owner_all_peer_get=None):
        lock = source()
        nodes = {node: dict(ssh_host=node, data_host=f"192.0.2.{i}") for i, node in enumerate(lock["nodes"], 1)}
        config = dict(
            root="/bench",
            account="runner",
            group=1001,
            interface="data0",
            image=lock["image"],
            inputs=lock,
            nodes=nodes,
            candidate=dict(lock, perf_release="/perf", timer_release="/timer"),
        )
        if build_mode:
            config["candidate"]["build_mode"] = build_mode
        if owner_all_peer_get is not None:
            config["candidate"]["owner_all_peer_get"] = owner_all_peer_get
        if train_policy:
            config["train_policy"] = train_policy
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
            bench = controller.Benchmark(config, controller.arguments(argv), Path(directory))
            bench.ssh.authenticate = Mock()
            bench.host_json, bench.prepare = Mock(return_value=state()), Mock()
            bench.read = Mock(
                side_effect=[json.dumps(dict(performance_verified=True, release=dict(perf=True))), json.dumps(prior)]
            )
            bench.discover()
            return bench

    def test_slot0_baseline_candidate_single_and_timer(self):
        opts = ["--perf-only", "--model", "200b", "--production-policy"]
        baseline = self.discover([*opts, "--train-policy", "fp32_bf16_baseline"], build_mode="flexbal_train").lock
        candidate = self.discover(opts, build_mode="flexbal_train").lock
        self.assertEqual(candidate["train_policy"], "fp32_bf16_replay")
        self.assertEqual(
            candidate, self.discover(opts, build_mode="flexbal_train", train_policy="fp32_bf16_replay").lock
        )
        pairs = []
        for lock, masks in ((baseline, (14839, 2494980)), (candidate, (15607, 2732815))):
            self.assertEqual((protocol.expected_forward_flags(lock), protocol.expected_transport_flags(lock)), masks)
            inherited = self.discover(["--timer-only", "--reference", "p50-pass"], lock, build_mode="flexbal_train")
            self.assertEqual(inherited.lock, lock)
            for phase in ("perf", "timer"):
                cfg = protocol.phase_config(lock, phase)
                self.assertEqual(
                    (
                        cfg["max_recv_tokens"],
                        cfg["routed_scaling_factor"],
                        cfg["weight_provider"],
                        cfg["kernel_gap_ms"],
                    ),
                    (37888, 2.5, "slot0", 2),
                )
                self.assertEqual(
                    (
                        cfg["topk_weight_dtype"],
                        cfg["topk_weight_values"],
                        cfg["weight_grad_dtype"],
                        cfg["save_gmm1_output"],
                        cfg["shared_gmm1_save_type"],
                        cfg["swiglu_limit"],
                    ),
                    ("fp32", "full", "fp32", "bf16", "bf16", 10),
                )
            pairs.append(compare.slot0_context(protocol.identity(lock), protocol.phase_config(lock, "perf")))
        self.assertEqual(*pairs)

        def record(i, lock, rev):
            source = protocol.identity(lock)
            del source["commit"], source["tree"]
            config = protocol.phase_config(lock, "perf")
            times = {
                scope: {phase: {"p50_ms": 10.0, "p95_ms": 10.0} for phase in protocol.SCOPES}
                for scope in ("event", "main_kernel")
            }
            return f"{rev}-{i}", (rev, "tree", "wheel"), (source, config), ["stable"], times

        ab = [(record(i, baseline, "old"), record(i, candidate, "new")) for i in range(3)]
        self.assertTrue(compare.compare([], ab)["passed"])
        prior = self.discover(opts, build_mode="flexbal_train", owner_all_peer_get=False).lock
        self.assertNotIn("owner_all_peer_get", prior)
        self.assertEqual(protocol.expected_transport_flags(prior), 2208527)
        self.assertTrue(
            compare.compare([], [(record(i, prior, "prev"), record(i, candidate, "new")) for i in range(3)])["passed"]
        )
        inherited = self.discover(["--timer-only", "--reference", "p50-pass"], prior, build_mode="flexbal_train")
        self.assertEqual(inherited.lock, prior)
        for a, b in ((prior, candidate), (candidate, prior)):
            with self.assertRaisesRegex(ValueError, "owner_all_peer_get"):
                protocol.validate_reference(a, b)
        with self.assertRaises(ValueError):
            protocol.expected_transport_flags(dict(baseline, owner_all_peer_get=True))
        ab[-1][1][2][1]["routed_scaling_factor"] = 1
        with self.assertRaisesRegex(ValueError, "differ"):
            compare.compare([], ab)
        with self.assertRaises(ValueError):
            compare.slot0_context(candidate, dict(protocol.phase_config(candidate, "perf"), routed_scaling_factor=1))
        with self.assertRaises(ValueError):
            compare.slot0_context(dict(candidate, bwd_qp4=False), protocol.phase_config(candidate, "perf"))
        single = self.discover([*opts, "--train-policy", "single"], build_mode="w8a8_train").lock
        self.assertNotIn("train_policy", single)
        self.assertEqual(protocol.phase_config(single, "perf")["max_recv_tokens"], 78080)
        self.assertEqual(single, self.discover(opts, build_mode="flexbal_dev").lock)
        self.assertEqual(candidate, self.discover(opts, build_mode="w8a8_train").lock)
        self.assertEqual(candidate, self.discover(opts, build_mode="full").lock)
        with self.assertRaises(ValueError):
            self.discover(opts, build_mode="flexbal_dev", train_policy="fp32_bf16_replay")
        with self.assertRaises(ValueError):
            self.discover(["--train-policy", "fp32_bf16_replay", "--bwd-qp4"], build_mode="w8a8_train")
        old = self.discover(["--perf-only"], build_mode="flexbal_train", train_policy="fp32_replay").lock
        cfg = protocol.phase_config(old, "perf")
        self.assertEqual(
            (cfg["topk_weight_dtype"], cfg["weight_grad_dtype"], cfg["save_gmm1_output"]), ("bf16", "fp32", "mxfp8")
        )
        self.assertNotIn("kernel_gap_ms", cfg)
        with self.assertRaises(ValueError):
            protocol.validate_reference(candidate, old)

    def test_aligned_entry(self):
        calls = []
        torch = SimpleNamespace(npu=SimpleNamespace(synchronize=lambda: calls.append("sync")))
        dist = SimpleNamespace(barrier=lambda group: calls.append(group))
        with patch.object(worker.time, "sleep", side_effect=lambda duration: calls.append(duration)):
            worker.aligned_entry(torch, dist, "group", 2)
        self.assertEqual(calls, ["sync", 0.002, "group"])

    def test_fp32_policy_inherits_and_protects_native_defaults(self):
        for model, expected in (("200b", 15607), ("1t", 7415)):
            bench = self.discover(["--model", model])
            lock = bench.lock
            self.assertEqual(lock, self.discover(["--model", model, "--production-policy"]).lock)
            timer = self.discover(["--timer-only", "--reference", "p50-pass"], lock)
            self.assertEqual(lock, timer.lock)
            self.assertEqual(protocol.expected_forward_flags(lock), expected)
            self.assertEqual(protocol.expected_transport_flags(lock), 2732815 if model == "200b" else 3084804)
            old = self.discover(["--model", model], owner_all_peer_get=False).lock
            self.assertEqual(protocol.expected_transport_flags(old), 2208527 if model == "200b" else 2560516)
            cfg = protocol.phase_config(lock, "perf")
            self.assertEqual(
                (
                    cfg["topk_weight_dtype"],
                    cfg["topk_weight_values"],
                    cfg["weight_grad_dtype"],
                    cfg["save_gmm1_output"],
                    cfg["swiglu_limit"],
                ),
                ("fp32", "full", "fp32", "bf16", 10),
            )
            self.assertEqual(cfg["shared_gmm1_save_type"], "bf16")
            args = json.loads(shlex.split(bench.host_argv(bench.nodes[0], "run", "perf")[-1])[-1])
            with (
                patch.object(host.os, "getuid", return_value=1, create=True),
                patch.object(host.os, "getgid", return_value=1, create=True),
            ):
                docker = host.docker_args(args, "test")
            self.assertFalse(
                any(
                    value.startswith(("DEEPEP_MEGAMOE_FLEXBAL_BWD_", "DEEPEP_MEGAMOE_FLEXBAL_FWD_")) for value in docker
                )
            )
            with self.assertRaises(ValueError):
                protocol.validate_reference(lock, self.discover(["--numeric-profile", "legacy"]).lock)

    def test_fp32_launch_rejects_stale_overrides_or_missing_dp_overlap(self):
        lock = self.discover([]).lock
        prefix = "/job/installed/perf/"
        native = SimpleNamespace(
            __file__=prefix + "native.so",
            w8a8_balance_protocol=5,
            BalancePlan=object,
            timer_enabled=False,
            timer_detail_enabled=False,
            flexbal_pipeline_masks=lambda: (31, 15),
            flexbal_forward_transport_flags=lambda: 15607,
            flexbal_backward_transport_flags=Mock(return_value=2732815),
        )
        modules = {
            "ascend_deepep": SimpleNamespace(__file__=prefix + "ascend_deepep/__init__.py"),
            "deep_ep_experimental.megamoe._flexbal.api": SimpleNamespace(_extension=lambda: native),
        }
        with patch.dict(sys.modules, modules), patch.dict(worker.os.environ, {}, clear=True):
            worker.runtime("perf", lock)
            with patch.dict(worker.os.environ, {"DEEPEP_MEGAMOE_FLEXBAL_BWD_OWNER_DP": "0"}):
                with self.assertRaisesRegex(ValueError, "Container setting"):
                    worker.runtime("perf", lock)
            worker.runtime("perf", lock, launched=True)
            native.flexbal_backward_transport_flags.return_value = 2208527
            with self.assertRaisesRegex(ValueError, "backward transport flags"):
                worker.runtime("perf", lock, launched=True)
            native.flexbal_backward_transport_flags.return_value = 2732815
            native.flexbal_backward_transport_flags.return_value ^= 1 << 16
            with self.assertRaisesRegex(ValueError, "backward transport flags"):
                worker.runtime("perf", lock, launched=True)

    def test_final_fold_excludes_early_cutoff(self):
        with self.assertRaises(SystemExit):
            self.discover(["--fwd-final-packed", "--fwd-fold-cutoff"])
        with self.assertRaises(SystemExit):
            self.discover(["--fwd-shared-early"])

    def test_wide_window_excludes_coalesced_dx(self):
        with self.assertRaises(SystemExit):
            self.discover(["--bwd-dx-32", "--bwd-dx-wide"])

    def test_transport_cli_to_docker_and_native(self):
        for flags in range(131072):
            if flags & 1024 and flags & 16:
                continue
            options = [
                key
                for i, key in enumerate(
                    (
                        "--bwd-qp4",
                        "--bwd-w1-mte",
                        "--bwd-owner-dp",
                        "--bwd-owner-fold",
                        "--bwd-dx-32",
                        "--bwd-owner-sum",
                        "--bwd-guest-pipe",
                        "--bwd-dy-pipe",
                        "--bwd-owner-balance",
                        "--bwd-hp-pipe",
                        "--bwd-dx-wide",
                        "--bwd-packed-partials",
                        "--bwd-grad-first",
                        "--bwd-dp-handoff",
                        "--bwd-owner-prefetch",
                        "--bwd-tail-x",
                        "--bwd-dp-overlap",
                    )
                )
                if flags & (1 << i)
            ]
            if flags & 16:
                options.append("--fwd-meta-batch")
            if flags & 8:
                options.append("--fwd-fix-carry")
            if flags & 4096 and flags & 32:
                options.append("--fwd-shared-early")
            if flags & 2048:
                options.append("--fwd-burst8")
            if flags & 1024:
                options.append("--fwd-route-split")
            if flags & 512:
                options.append("--fwd-gmm2-lag2")
            if flags & 256:
                options.append("--fwd-save-batch")
            if flags & 128:
                options.append("--fwd-peer-cut")
            if flags & 64:
                options.append("--fwd-guest-prefix")
            if flags & 32:
                options.append("--fwd-final-packed")
            elif flags & 4:
                options.append("--fwd-fold-cutoff")
            if flags & 2:
                options.append("--fwd-frontload")
            if flags & 1:
                options.append("--no-fwd-defer-quiet")
            if flags & 16384 and (flags & 2080) != 2080:
                continue
            if flags & (256 | 4096 | 8192) and not flags & 4:
                with self.assertRaises(SystemExit):
                    self.discover(options)
                continue
            bench = self.discover(["--numeric-profile", "legacy", *options])
            lock = bench.lock
            self.assertEqual(protocol.expected_transport_flags(lock), flags)
            for kind in ("perf", "timer"):
                with self.subTest(kind=kind, flags=flags):
                    command = bench.host_argv(bench.nodes[0], "run", kind)[-1]
                    args = json.loads(shlex.split(command)[-1])
                    with (
                        patch.object(host.os, "getuid", return_value=1, create=True),
                        patch.object(host.os, "getgid", return_value=1, create=True),
                    ):
                        docker = host.docker_args(args, "test")
                    env = dict(arg.split("=", 1) for arg in docker if arg.startswith("DEEPEP_MEGAMOE_FLEXBAL_BWD_"))
                    self.assertEqual(
                        env,
                        {
                            "DEEPEP_MEGAMOE_FLEXBAL_BWD_QP4": str(flags & 1),
                            "DEEPEP_MEGAMOE_FLEXBAL_BWD_W1_MTE": str((flags >> 1) & 1),
                            "DEEPEP_MEGAMOE_FLEXBAL_BWD_OWNER_DP": str((flags >> 2) & 1),
                            "DEEPEP_MEGAMOE_FLEXBAL_BWD_OWNER_FOLD": str((flags >> 3) & 1),
                            "DEEPEP_MEGAMOE_FLEXBAL_BWD_DX_32": str((flags >> 4) & 1),
                            "DEEPEP_MEGAMOE_FLEXBAL_BWD_OWNER_SUM": str((flags >> 5) & 1),
                            "DEEPEP_MEGAMOE_FLEXBAL_BWD_GUEST_PIPE": str((flags >> 6) & 1),
                            "DEEPEP_MEGAMOE_FLEXBAL_BWD_DY_PIPE": str((flags >> 7) & 1),
                            "DEEPEP_MEGAMOE_FLEXBAL_BWD_OWNER_BALANCE": str((flags >> 8) & 1),
                            "DEEPEP_MEGAMOE_FLEXBAL_BWD_HP_PIPE": str((flags >> 9) & 1),
                            "DEEPEP_MEGAMOE_FLEXBAL_BWD_DX_WIDE": str((flags >> 10) & 1),
                            "DEEPEP_MEGAMOE_FLEXBAL_BWD_PACKED_PARTIALS": str((flags >> 11) & 1),
                            "DEEPEP_MEGAMOE_FLEXBAL_BWD_GRAD_FIRST": str((flags >> 12) & 1),
                            "DEEPEP_MEGAMOE_FLEXBAL_BWD_DP_HANDOFF": str((flags >> 13) & 1),
                            "DEEPEP_MEGAMOE_FLEXBAL_BWD_OWNER_PREFETCH": str((flags >> 14) & 1),
                            "DEEPEP_MEGAMOE_FLEXBAL_BWD_TAIL_X": str((flags >> 15) & 1),
                            "DEEPEP_MEGAMOE_FLEXBAL_BWD_DP_OVERLAP": str(flags >> 16),
                        },
                    )
                    key = "DEEPEP_MEGAMOE_FLEXBAL_FWD_DEFER_QUIET"
                    env[key] = str(int(not (flags & 1)))
                    self.assertIn(key + "=" + env[key], docker)
                    key = "DEEPEP_MEGAMOE_FLEXBAL_FWD_FRONTLOAD"
                    env[key] = str(int(bool(flags & 2)))
                    self.assertIn(key + "=" + env[key], docker)
                    key = "DEEPEP_MEGAMOE_FLEXBAL_FWD_SHARED_EARLY"
                    env[key] = str(int(bool(flags & 4096 and flags & 32)))
                    self.assertIn(key + "=" + env[key], docker)
                    key = "DEEPEP_MEGAMOE_FLEXBAL_FWD_BURST8"
                    env[key] = str(int(bool(flags & 2048)))
                    self.assertIn(key + "=" + env[key], docker)
                    key = "DEEPEP_MEGAMOE_FLEXBAL_FWD_ROUTE_SPLIT"
                    env[key] = str(int(bool(flags & 1024)))
                    self.assertIn(key + "=" + env[key], docker)
                    key = "DEEPEP_MEGAMOE_FLEXBAL_FWD_GMM2_LAG2"
                    env[key] = str(int(bool(flags & 512)))
                    self.assertIn(key + "=" + env[key], docker)
                    key = "DEEPEP_MEGAMOE_FLEXBAL_FWD_SAVE_BATCH"
                    env[key] = str(int(bool(flags & 256)))
                    self.assertIn(key + "=" + env[key], docker)
                    key = "DEEPEP_MEGAMOE_FLEXBAL_FWD_PEER_CUT"
                    env[key] = str(int(bool(flags & 128)))
                    self.assertIn(key + "=" + env[key], docker)
                    key = "DEEPEP_MEGAMOE_FLEXBAL_FWD_GUEST_PREFIX"
                    env[key] = str(int(bool(flags & 64)))
                    self.assertIn(key + "=" + env[key], docker)
                    key = "DEEPEP_MEGAMOE_FLEXBAL_FWD_FINAL_PACKED"
                    env[key] = str(int(bool(flags & 32)))
                    self.assertIn(key + "=" + env[key], docker)
                    key = "DEEPEP_MEGAMOE_FLEXBAL_FWD_FOLD_CUTOFF"
                    env[key] = str(int(bool(flags & 4) and not (flags & 32)))
                    self.assertIn(key + "=" + env[key], docker)
                    key = "DEEPEP_MEGAMOE_FLEXBAL_FWD_META_BATCH"
                    env[key] = str(int(bool(flags & 16)))
                    self.assertIn(key + "=" + env[key], docker)
                    key = "DEEPEP_MEGAMOE_FLEXBAL_FWD_FIX_CARRY"
                    env[key] = str(int(bool(flags & 8)))
                    self.assertIn(key + "=" + env[key], docker)
                    prefix = f"/job/installed/{kind}/"
                    native = SimpleNamespace(
                        __file__=prefix + "native.so",
                        w8a8_balance_protocol=5,
                        BalancePlan=object,
                        timer_enabled=kind == "timer",
                        timer_detail_enabled=kind == "timer",
                        flexbal_pipeline_masks=lambda: (31, 15),
                        flexbal_forward_transport_flags=Mock(
                            return_value=(1 if flags & 1 else 3) | ((flags & 8186 if flags & 32 else flags & 4062) << 1)
                        ),
                        flexbal_backward_transport_flags=Mock(return_value=flags),
                    )
                    modules = {
                        "ascend_deepep": SimpleNamespace(__file__=prefix + "ascend_deepep/__init__.py"),
                        "deep_ep_experimental.megamoe._flexbal.api": SimpleNamespace(_extension=lambda: native),
                    }
                    with patch.dict(sys.modules, modules), patch.dict(worker.os.environ, env):
                        worker.runtime(kind, lock)
                        native.flexbal_backward_transport_flags.assert_not_called()
                        self.assertEqual(worker.runtime(kind, lock, launched=True)["backward_transport_flags"], flags)
                        native.flexbal_forward_transport_flags.return_value ^= 2
                        with self.assertRaisesRegex(ValueError, "forward transport flags"):
                            worker.runtime(kind, lock, launched=True)
                        native.flexbal_forward_transport_flags.return_value ^= 2
                        native.flexbal_backward_transport_flags.return_value = flags ^ 1
                        with self.assertRaisesRegex(ValueError, "transport flags"):
                            worker.runtime(kind, lock, launched=True)
                        del native.flexbal_backward_transport_flags
                        with self.assertRaisesRegex(ValueError, "Missing native"):
                            worker.runtime(kind, lock)

    def test_reference_inherits_switches_and_rejects_conflicts(self):
        prior = self.discover(["--perf-only", "--bwd-qp4"]).lock
        argv = ["--timer-only", "--reference", "prior"]
        self.assertEqual(self.discover(argv, prior).lock, prior)
        for option in (
            "--fwd-shared-early",
            "--bwd-dp-overlap",
            "--fwd-burst8",
            "--bwd-tail-x",
            "--fwd-route-split",
            "--bwd-owner-prefetch",
            "--fwd-gmm2-lag2",
            "--bwd-dp-handoff",
            "--fwd-save-batch",
            "--bwd-grad-first",
            "--bwd-packed-partials",
            "--bwd-dx-wide",
            "--fwd-peer-cut",
            "--fwd-guest-prefix",
            "--bwd-hp-pipe",
            "--fwd-final-packed",
            "--bwd-owner-balance",
            "--fwd-meta-batch",
            "--bwd-dy-pipe",
            "--bwd-guest-pipe",
            "--fwd-fix-carry",
            "--fwd-fold-cutoff",
            "--bwd-owner-sum",
            "--fwd-frontload",
            "--bwd-dx-32",
            "--no-fwd-defer-quiet",
            "--no-bwd-qp4",
            "--bwd-w1-mte",
            "--bwd-owner-dp",
            "--bwd-owner-fold",
        ):
            with self.assertRaisesRegex(ValueError, "Performance reference differs"):
                self.discover([*argv, option], prior)

    def test_offline_verification_rejects_one_bad_rank(self):
        lock = dict(source(), bwd_w1_mte=True)
        for kind, stage in (("perf", "event"), ("timer", "timer")):
            ranks = [
                dict(
                    rank=i,
                    kernel_alignment="device_barrier_before_native_launch",
                    native=dict(forward_mask=31, backward_mask=15, backward_transport_flags=2, abi=5),
                    transport_samples={"kernel": 2, stage: 2},
                )
                for i in range(32)
            ]
            report = dict(
                passed=True,
                ep=32,
                source=protocol.identity(lock),
                config=protocol.phase_config(lock, kind),
                wheel_sha256="1" * 64,
                ranks=ranks,
                guard={},
            )
            with (
                patch.object(
                    verify, "read_json", side_effect=lambda path: report if path.name == "report.json" else {}
                ),
                patch.object(verify, "accuracy", return_value={}),
            ):
                verify.validated_report(Path("."), lock, kind)
                for field, key in (
                    ("native", "backward_transport_flags"),
                    ("transport_samples", stage),
                    ("transport_samples", "kernel"),
                ):
                    with patch.dict(ranks[-1][field], {key: 0}), self.assertRaisesRegex(ValueError, "Rank 31"):
                        verify.validated_report(Path("."), lock, kind)


class HostSafetyTests(unittest.TestCase):
    def test_admission_selects_nfs_past_autofs(self):
        args = dict(root="/share/p50", image="sha256:abcd", interface="data0.172", data_host="192.0.2.3")
        with (
            patch.object(host.Path, "is_dir", return_value=True),
            patch.object(host.os, "access", return_value=True),
            patch.object(host.os, "getuid", return_value=1001, create=True),
            patch.object(host.os, "getgid", return_value=1001, create=True),
            patch.object(
                host,
                "read",
                side_effect=[
                    "autofs systemd-1 /share\nnfs 192.0.2.2:/share /share",
                    args["image"],
                    "data0.172 UP 192.0.2.3/24",
                ],
            ),
        ):
            self.assertEqual(host.environment(args)["mount"], "nfs 192.0.2.2:/share /share")

    def test_release_only_removes_exact_owned_id(self):
        full_id = "a" * 64
        running = dict(returncode=0, stdout=f"{full_id} other-owner 1234\n", stderr="")
        removed = dict(returncode=0, stdout="", stderr="")
        with patch.object(host.subprocess, "run", return_value=SimpleNamespace(**running)) as popen:
            with self.assertRaises(RuntimeError):
                host.stop_own("candidate", "this-run")
            self.assertEqual(popen.call_count, 1)
        running["stdout"] = f"{full_id} this-run 1234\n"
        with patch.object(
            host.subprocess, "run", side_effect=[SimpleNamespace(**running), SimpleNamespace(**removed)]
        ) as popen:
            host.stop_own("candidate", "this-run")
            self.assertEqual(popen.call_args.args[0], ["docker", "rm", "-f", full_id])

    def test_externally_owned_device_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            proc = base / "101"
            proc.mkdir()
            cid = "a" * 64
            (proc / "stat").write_text("101 (python) S " + "0 " * 18 + "12345")
            (proc / "cgroup").write_text(f"0::/docker/{cid}\n")
            owned = {}
            self.assertEqual(host.verify_holders([101], cid, owned, base), {101})
            self.assertEqual(owned, {101: "12345"})
            (proc / "cgroup").write_text("0::/foreign\n")
            with self.assertRaisesRegex(RuntimeError, "External"):
                host.verify_holders([101], cid, owned, base)

    def test_driver_inventory_and_reservation(self):
        raw = "\n".join(f"udevid {index} details\n" for index in range(8))
        found = host.driver_reservations(raw + "shared dev used by ns id 4921\n")
        self.assertEqual(found["7"], ["shared dev used by ns id 4921"])
        with self.assertRaisesRegex(RuntimeError, "Incomplete"):
            host.driver_reservations(raw.split("udevid 7")[0])
        occupied = dict(reserved={"7": found["7"]}, npu_processes={})
        with patch.object(host.os, "readlink", return_value="pid:[4921]"):
            host.verify_reservations(occupied, "a" * 64, 1001)
        with patch.object(host.os, "readlink", return_value="pid:[5555]"):
            with self.assertRaisesRegex(RuntimeError, "Unverified driver reservation"):
                host.verify_reservations(occupied, "a" * 64, 1001)

    def test_transient_host_mapping_never_proves_ownership(self):
        snap = dict(
            state()["snapshot"],
            npu_processes={},
            reserved={d: ["has used by container, ns id 128"] for d in host.DEVICES},
        )
        with patch.object(host, "driver_namespaces", return_value={"128": 1}):
            self.assertTrue(host.pending_host_mapping(snap, 3))
            self.assertFalse(host.pending_host_mapping(snap, 18))
            self.assertFalse(host.pending_host_mapping(dict(snap, fuser_pids=[42]), 3))
            self.assertFalse(host.pending_host_mapping(dict(snap, reserved={"0": snap["reserved"]["0"]}), 3))
            with self.assertRaises(host.UnverifiedReservation):
                host.verify_reservations(snap, "a" * 64, 0)
        with patch.object(host, "driver_namespaces", return_value={"128": 73}):
            self.assertFalse(host.pending_host_mapping(snap, 3))

    def test_driver_owner_needs_continuous_pid_evidence(self):
        claim = {"0": ["has used by container, ns id 0"]}
        cid = "a" * 64
        with tempfile.TemporaryDirectory() as directory:
            proc = Path(directory)
            holder = proc / "71"
            holder.mkdir()
            (holder / "stat").write_text("71 (worker) S " + "0 " * 18 + "12345")
            (holder / "cgroup").write_text(f"0::/docker/{cid}\n")
            with patch.object(host, "driver_namespaces", return_value={"0": 71}):
                host.verify_reservations(dict(reserved=claim, npu_processes={}), cid, 0, proc)
            with patch.object(host, "driver_namespaces", return_value={}):
                host.verify_reservations(dict(reserved=claim, npu_processes={"0": [71]}), cid, 0, proc)
                with self.assertRaises(host.UnverifiedReservation):
                    host.verify_reservations(dict(reserved=claim, npu_processes={"1": [71]}), cid, 0, proc)
                (holder / "cgroup").write_text("0::/unrelated\n")
                with self.assertRaises(host.UnverifiedReservation):
                    host.verify_reservations(dict(reserved=claim, npu_processes={"0": [71]}), cid, 0, proc)


class TeardownTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root, token = Path(directory.name), "a" * 16
        run = root / "results" / ("20261215T110508Z-ep32-p50-" + token)
        for path in ("logs", "payload", "perf/raw", "timer/raw"):
            (run / path).mkdir(parents=True)
        lock = source()
        (run / "payload/source_lock.json").write_bytes(protocol.json_bytes(lock))
        self.args = dict(
            lock,
            root=str(root),
            run=str(run),
            token=token,
            kind="perf",
            release="/job",
            interface="data0",
            port=1234,
            node=lock["nodes"][0],
            group=1001,
            data_hosts=dict.fromkeys(lock["nodes"], "192.0.2.1"),
        )
        self.empty = dict(state()["snapshot"], npu_processes={})
        self.tail = dict(self.empty, reserved={d: [host.ANONYMOUS] for d in host.DEVICES})
        self.active = dict(
            self.tail, idle=[], npu_pids=list(range(20, 28)), npu_processes={d: [20 + int(d)] for d in host.DEVICES}
        )

    def report(self, kind):
        self.args["kind"] = kind
        phase = Path(self.args["run"]) / kind
        job = dict(kind=kind, wheel_sha256="1" * 64, release="/job")
        (phase / "job.json").write_bytes(protocol.json_bytes(job))
        guard = dict(passed=True, ranks=32, checks=256, plan_digest="b" * 64)
        (phase / "raw/accuracy_before_warmup.json").write_bytes(protocol.json_bytes(guard))
        config = protocol.phase_config(source(), kind)
        series = dict.fromkeys(protocol.SCOPES, [1.0] * config["loops"])
        hashes = dict.fromkeys(protocol.OUTPUTS, "c" * 64)
        stages = ("kernel", "event" if kind == "perf" else "timer")
        ranks = [
            dict(
                rank=i,
                native=dict(forward_mask=31, backward_mask=15, backward_transport_flags=0),
                transport_samples=dict.fromkeys(stages, 0),
                plan_digest=guard["plan_digest"],
                output_sha256=hashes,
                kernel_ms=series,
                event_ms=series,
                entry_exact=True,
                timer_exact=True,
                timer_output_sha256=hashes,
            )
            for i in range(32)
        ]
        data = dict(
            guard=guard,
            config=config,
            source=protocol.identity(source()),
            wheel_sha256=job["wheel_sha256"],
            passed=True,
            ep=32,
            ranks=ranks,
        )
        path = phase / "raw/report.json"
        path.write_bytes(protocol.json_bytes(data))
        return path, data

    def test_only_complete_matching_reports(self):
        self.assertFalse(host.complete_report(self.args))
        for kind in ("perf", "timer"):
            path, data = self.report(kind)
            self.assertTrue(host.complete_report(self.args))
            self.assertFalse(host.complete_report(dict(self.args, token="b" * 16)))
            for changes in (
                dict(passed=False),
                dict(source=dict(source(), tree="a" * 40)),
                dict(config=dict(data["config"], timer=kind != "timer")),
                dict(wheel_sha256="f" * 64),
                dict(ranks=data["ranks"][:-1]),
            ):
                path.write_bytes(protocol.json_bytes(dict(data, **changes)))
                self.assertFalse(host.complete_report(self.args))
            data["ranks"][-1]["kernel_ms"]["complete"] = []
            path.write_bytes(protocol.json_bytes(data))
            self.assertFalse(host.complete_report(self.args))
            path.write_bytes(b"{")
            self.assertFalse(host.complete_report(self.args))

    def test_only_shrinking_anonymous_reservations(self):
        with patch.object(host, "driver_namespaces", return_value={}) as namespaces:
            self.assertTrue(host.idle_tail(self.tail, set(host.DEVICES)))
            self.assertFalse(host.idle_tail(self.tail, {"0"}))
            for changed in (
                dict(ok=[]),
                dict(idle=[]),
                dict(fuser_pids=[20]),
                dict(npu_pids=[20]),
                dict(npu_processes={"0": [20]}),
                dict(reserved={"0": ["shared dev used by ns id 0"]}),
                dict(reserved={"0": [host.ANONYMOUS, host.ANONYMOUS]}),
            ):
                self.assertFalse(host.idle_tail(dict(self.tail, **changed), set(host.DEVICES)))
            namespaces.return_value = {"0": 71}
            self.assertFalse(host.idle_tail(self.tail, set(host.DEVICES)))

    def simulate(self, *, late=None, exit_code=0, live=range(20, 28), report=True):
        process, clock = Mock(), Mock()
        process.poll.return_value = None
        process.wait.return_value = process.returncode = exit_code
        self.elapsed = 0
        clock.monotonic.side_effect = lambda: self.elapsed
        states = iter([self.empty, self.empty, self.active, self.tail])

        def control(seconds):
            if seconds == 35:
                return "go"
            if seconds == 2:
                self.elapsed += 10
                if self.elapsed == 20 and report:
                    self.report("perf")
            else:
                self.elapsed += seconds
                if exit_code is not None:
                    process.poll.return_value = exit_code
            return "pulse"

        with contextlib.ExitStack() as stack:
            stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
            stack.enter_context(patch.object(host, "signal", Mock()))
            stack.enter_context(patch.object(host.subprocess, "Popen", return_value=process))
            stack.enter_context(
                patch.multiple(
                    host,
                    time=clock,
                    claim=Mock(return_value=contextlib.nullcontext()),
                    control=control,
                    docker_args=Mock(return_value=[]),
                    snapshot=lambda: next(states, late or self.tail),
                    container=Mock(return_value=("a" * 64, 0)),
                    verify_holders=Mock(return_value=set(live)),
                    own_live_pid=Mock(return_value=True),
                    driver_namespaces=Mock(return_value={}),
                    stop_own=Mock(),
                )
            )
            host.run_stage(self.args, "candidate")

    def test_successful_container_exit_during_teardown(self):
        self.simulate()
        self.assertLess(self.elapsed, 24)
        self.assertFalse(host.free(self.tail))

    def test_reservations_clear_before_deadline(self):
        self.simulate(late=self.empty)
        self.assertLess(self.elapsed, 24)

    def test_stale_report_cannot_admit_a_run(self):
        self.report("perf")
        with self.assertRaisesRegex(RuntimeError, "existing phase report"):
            self.simulate()

    def test_no_grace_without_prior_eight_card_ownership(self):
        with self.assertRaises(host.UnverifiedReservation):
            self.simulate(live=range(20, 27))

    def test_no_grace_before_complete_report(self):
        with self.assertRaises(host.UnverifiedReservation):
            self.simulate(report=False)

    def test_external_activity_during_teardown(self):
        with self.assertRaises(host.UnverifiedReservation):
            self.simulate(late=dict(self.tail, fuser_pids=[100]))

    def test_nonzero_exit_is_still_fatal(self):
        with self.assertRaisesRegex(RuntimeError, "Benchmark container failed"):
            self.simulate(exit_code=2)

    def test_persistent_reservations_still_fail(self):
        with self.assertRaises(host.UnverifiedReservation):
            self.simulate(exit_code=None)
        self.assertAlmostEqual(self.elapsed, 24)


class BenchmarkOrderTests(unittest.TestCase):
    def simulate(self, argv, failure=None):
        with tempfile.TemporaryDirectory() as directory:
            args = controller.arguments(argv)
            bench = controller.Benchmark(dict(root="/share/bin", inputs=source()), args, Path(directory))
            recorder = Mock()
            for action in ("discover", "cache", "probe", "supervise", "cpu_action", "read", "publish", "host_logs"):
                recorder.attach_mock(Mock(name=action), action)
                setattr(bench, action, getattr(recorder, action))
            bench.read.return_value = json.dumps({"accuracy": {}})
            if failure:
                getattr(bench, failure).side_effect = ValueError("invalid stage")
                with self.assertRaises(ValueError):
                    bench.execute()
            else:
                with contextlib.redirect_stdout(io.StringIO()):
                    bench.execute()
            return [
                (item[0], item[1]) for item in recorder.mock_calls if item[0] not in ("publish", "read", "host_logs")
            ]

    def test_default_orders_perf_then_timer_and_render(self):
        self.assertEqual(
            self.simulate([]),
            [
                ("discover", ()),
                ("cache", ("perf",)),
                ("probe", ("perf",)),
                ("cache", ("timer",)),
                ("probe", ("timer",)),
                ("supervise", ("perf",)),
                ("cpu_action", ("perf", "verify", None)),
                ("supervise", ("timer",)),
                ("cpu_action", ("timer", "verify", None)),
                ("cpu_action", ("timer", "render", None)),
            ],
        )

    def test_cpu_only_and_failed_perf_cannot_launch_timer(self):
        self.assertEqual(self.simulate(["--status"]), [("discover", ())])
        for kind in ("perf", "timer"):
            self.assertEqual(
                self.simulate(["--probe", "--probe-kind", kind]),
                [("discover", ()), ("cache", (kind,)), ("probe", (kind,))],
            )
        self.assertNotIn("supervise", dict(self.simulate(["--probe"])))
        self.assertEqual(self.simulate([], "supervise")[-1], ("supervise", ("perf",)))
        self.assertEqual(self.simulate(["--perf-only"])[-1], ("cpu_action", ("perf", "verify", None)))


class VerificationTests(unittest.TestCase):
    def test_production_performance_gate(self):

        def run(tag, revision, milliseconds, output="stable"):
            statistics = {
                scope: {phase: {"p50_ms": milliseconds, "p95_ms": milliseconds} for phase in protocol.SCOPES}
                for scope in ("event", "main_kernel")
            }
            return tag, (revision, "tree", "wheel"), ({"model": "1t"}, {}), [output], statistics

        aa = [(run(f"a{i}", "old", 10), run(f"a{i + 3}", "old", 10.05)) for i in range(3)]
        ab = [(run(f"x{i}", "old", 10), run(f"b{i}", "new", 10.04)) for i in range(3)]
        self.assertTrue(compare.compare(aa, ab)["passed"])
        faster = [(left, run(right[0], "new", 9.99)) for left, right in ab]
        self.assertTrue(compare.compare([], faster)["passed"])
        self.assertEqual(compare.compare([], faster)["noise_source"], "ab_control_spread")
        changed = [(left, run(right[0], "new", 10.06)) for left, right in ab]
        self.assertFalse(compare.compare(aa, changed)["passed"])
        changed[-1] = (changed[-1][0], run(changed[-1][1][0], "new", 10.04, output="drifted"))
        with self.assertRaisesRegex(ValueError, "outputs"):
            compare.compare(aa, changed)

    def test_all_256_timer_hashes_and_dtypes(self):
        hashes = dict.fromkeys(protocol.OUTPUTS, "a" * 64)
        specs = dict.fromkeys(protocol.OUTPUTS, dict(dtype="torch.bfloat16", shape=[1]))
        reference = [
            dict(
                rank=rank,
                output_sha256=hashes,
                output_tensor_specs=specs,
                plan_digest="b" * 64,
                native=dict(forward_mask=31, backward_mask=15, abi=5),
            )
            for rank in range(32)
        ]
        timer = [
            dict(
                item,
                entry_exact=True,
                timer_exact=True,
                timer_output_sha256=hashes,
                timer_output_tensor_specs=specs,
                timer_plan_digest="b" * 64,
            )
            for item in reference
        ]
        verify.same_hashes(reference, timer)
        timer[-1]["timer_output_sha256"] = dict(hashes, shared_dw2="c" * 64)
        with self.assertRaisesRegex(ValueError, "Rank 31"):
            verify.same_hashes(reference, timer)

    def test_unsplit_dw_gate_keeps_v23_tolerance(self):
        hashes = dict.fromkeys(protocol.OUTPUTS, "a" * 64)
        report = dict(
            rank=0,
            bitwise_equal=dict.fromkeys(protocol.OUTPUTS, True),
            outputs_finite=True,
            output_sha256=hashes,
            output_tensor_specs=dict.fromkeys(protocol.OUTPUTS, {}),
            weight_grad_dtypes=dict.fromkeys(("dw1", "dw2", "shared_dw1", "shared_dw2"), "torch.bfloat16"),
            udma_stages=31,
            registered_weight_planes=8,
            identity_execution=False,
            fixed_owner_dw={
                name: [dict(expert=index, max_abs=1, nonfinite=0, relative_l2=0.02) for index in range(8)]
                for name in ("dw1", "dw2")
            },
        )
        self.assertEqual(quality.validate_numeric(report), [0.02] * 16)
        fp32 = dict(weight_grad_dtype="fp32", topk_weight_dtype="fp32")
        with self.assertRaisesRegex(ValueError, "gradient dtypes"):
            quality.validate_numeric(report, fp32)
        current = dict(
            report,
            weight_grad_dtypes=dict.fromkeys(report["weight_grad_dtypes"], "torch.float32"),
            output_tensor_specs={k: dict(dtype="torch.float32") for k in protocol.OUTPUTS},
        )
        self.assertEqual(quality.validate_numeric(current, fp32), [0.02] * 16)
        slot = dict(fp32, weight_provider="slot0", kernel_gap_ms=2)
        with self.assertRaisesRegex(ValueError, "phase registration"):
            quality.validate_numeric(current, slot)
        current["registered_weight_phases"] = {"forward": 4, "backward": 4}
        self.assertEqual(quality.validate_numeric(current, slot), [0.02] * 16)
        current["output_tensor_specs"]["dtopk_weights"]["dtype"] = "torch.bfloat16"
        with self.assertRaisesRegex(ValueError, "FP32 dP"):
            quality.validate_numeric(current, fp32)
        with self.assertRaisesRegex(ValueError, "missing unsplit"):
            quality.validate_numeric(dict(report, identity_execution=True, fixed_owner_dw={}))
        report["fixed_owner_dw"]["dw2"][7]["relative_l2"] = 0.0200001
        with self.assertRaisesRegex(ValueError, "limit=0.02"):
            quality.validate_numeric(report)

    def test_paired_max_and_mfu(self):
        try:
            import numpy  # noqa: F401
        except ImportError:
            self.skipTest("NumPy timing aggregation runs in the locked CPU image")
        ranks = []
        for rank in range(32):
            forward = 4 if rank == 0 else 2
            backward = 5 if rank == 1 else 1
            series = dict(forward=[forward] * 30, backward=[backward] * 30, complete=[forward + backward] * 30)
            ranks.append(dict(kernel_ms=series, event_ms=series))
        with tempfile.TemporaryDirectory() as directory:
            results = verify.performance(ranks, Path(directory), protocol.phase_config(source(), "perf"))
            self.assertTrue((Path(directory) / "samples.csv").is_file())
            one_t = protocol.phase_config(dict(source(), model="1t"), "perf")
            wider = verify.performance(ranks, Path(directory), one_t)
        metrics = results["main_kernel"]
        self.assertEqual(
            (metrics["forward"]["p50_ms"], metrics["backward"]["p50_ms"], metrics["complete"]["p50_ms"]), (4, 5, 7)
        )
        self.assertAlmostEqual(metrics["complete"]["mfu_pct"], 100 * 4.932501504 / 7)
        self.assertAlmostEqual(wider["main_kernel"]["complete"]["mfu_pct"], 100 * 14.09286144 / 7)

    def test_model_identity_and_transport_capabilities(self):
        base = dict(source(), fwd_defer_quiet=True, fwd_final_packed=True, fwd_shared_early=True, bwd_tail_x=True)
        wider = dict(base, model="1t")
        self.assertEqual((7168, 2560), protocol.model_shape(wider["model"]))
        self.assertEqual(protocol.expected_forward_flags(base) ^ protocol.expected_forward_flags(wider), 8192)
        self.assertEqual(protocol.expected_transport_flags(base) ^ protocol.expected_transport_flags(wider), 32768)
        with self.assertRaisesRegex(ValueError, "model"):
            protocol.validate_reference(wider, base)

    def test_production_policy_for_both_shapes(self):
        for model, forward, backward in (("200b", 16119, 111407), ("1t", 7927, 78639)):
            args = controller.arguments(["--production-policy", "--numeric-profile", "legacy", "--model", model])
            lock = dict(
                source(),
                **{
                    key: value
                    for key, value in vars(args).items()
                    if key in (*protocol.FWD_FLAGS, *protocol.EXTRA_BWD_FLAGS, "bwd_qp4", "bwd_w1_mte", "model")
                },
            )
            self.assertEqual(protocol.expected_forward_flags(lock), forward)
            self.assertEqual(protocol.expected_transport_flags(lock), backward)


if __name__ == "__main__":
    unittest.main()
