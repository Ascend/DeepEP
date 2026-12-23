# Copyright (c) 2026, Lu Lu
# Modified by ryan_li 2026

"""CPU regressions for independent workers and sanitizer admission."""

import importlib.util
import json
import os
from pathlib import Path
import struct
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

spec = importlib.util.spec_from_file_location("ll_st", Path(__file__).with_name("test_ep_low_latency.py"))
st = importlib.util.module_from_spec(spec)
spec.loader.exec_module(st)


class SanitizerHostTest(unittest.TestCase):
    def args(self, *extra):
        return st.parse_args(
            [
                "--num-processes",
                "16",
                "--hidden",
                "3840",
                "--num-experts",
                "384",
                "--dispatch-only",
                "--sanitizer",
                "memcheck",
                *extra,
            ]
        )

    def test_rejects_instrumented_performance_and_disabled_correctness(self):
        with self.assertRaisesRegex(ValueError, "instrumented durations"):
            st.validate_args(self.args(), 16)
        with self.assertRaisesRegex(ValueError, "correctness"):
            st.validate_args(self.args("--skip-perf-test", "--skip-check"), 16)
        st.validate_args(self.args("--skip-perf-test"), 16)

    def test_workspace_uses_native_unbiased_range(self):
        wire = bytearray(529944)
        base = 0x124000000000
        struct.pack_into("<iii", wire, 0, 3, 3, 16)
        struct.pack_into("<Q", wire, 24 + 3 * 8, base + 3 * 1024)
        struct.pack_into("<Q", wire, 529888, 8 << 30)
        struct.pack_into("<Q", wire, 529904, base)
        self.assertEqual(st.sanitizer_workspace_range(wire, 3, 16), (base, 8 << 30))
        struct.pack_into("<Q", wire, 529904, 0)
        self.assertEqual(st.sanitizer_workspace_range(wire, 3, 16), (base, 8 << 30))
        with self.assertRaises(ValueError):
            st.sanitizer_workspace_range(wire, -1, 16)
        with self.assertRaises(ValueError):
            st.sanitizer_workspace_range(wire[:-1], 3, 16)
        struct.pack_into("<Q", wire, 24 + 3 * 8, 0)
        with self.assertRaisesRegex(ValueError, "unbiased"):
            st.sanitizer_workspace_range(wire, 3, 16)

    def test_workspace_is_withdrawn_only_after_all_ranks_complete(self):
        with tempfile.TemporaryDirectory() as directory:
            events = []
            scope = st.SanitizerMemcheckScope.__new__(st.SanitizerMemcheckScope)
            scope.args, scope.pointer, scope.size = None, 1024, 4096
            scope.records, scope.path = [], Path(directory) / "scope.json"
            scope.allocate = lambda *a: events.append("report_malloc")
            scope.release = lambda *a: events.append("report_free")
            event = SimpleNamespace(current_stream_wait=lambda: events.append("event_wait"))

            def operation():
                events.append("dispatch")
                return (event,)

            with patch.object(st, "completion_boundary", side_effect=lambda *a: events.append("all_rank_complete")):
                scope.invoke(operation)
            self.assertEqual(
                events,
                [
                    "all_rank_complete",
                    "report_malloc",
                    "dispatch",
                    "event_wait",
                    "all_rank_complete",
                    "report_free",
                ],
            )
            self.assertEqual(json.loads(scope.path.read_text())[0]["status"], "completed")

    def test_racecheck_waits_for_remote_analysis_even_after_local_finish(self):
        with tempfile.TemporaryDirectory() as directory:
            args = st.parse_args(["--sanitizer", "racecheck", "--skip-perf-test", "--sanitizer-log-dir", directory])
            log = Path(directory) / "racecheck_rank_000.log"
            calls = []

            def gather(local, stage):
                calls.append((local["completed"], stage))
                return [
                    local,
                    dict(started=1, completed=int(len(calls) > 1), record_errors=[], expired=False),
                ]

            args.sanitizer_control_group = SimpleNamespace(all_gather=gather)
            scope = st.SanitizerRacecheckScope(args, 0)
            scope.expected = 1
            log.write_text(
                "[mssanitizer] Start racecheck sanitizer on kernel dispatch_jit\n"
                "====== WARNING: protocol RAW\n"
                "[mssanitizer] Sanitizer finished on kernel dispatch_jit.\n"
            )
            with patch.object(st.time, "sleep") as pause:
                scope.wait_analysis()
            self.assertEqual(calls, [(1, "racecheck.analysis.1")] * 2)
            pause.assert_called_once_with(1)

    def test_racecheck_deadline_does_not_allow_another_launch(self):
        with tempfile.TemporaryDirectory() as directory:
            args = st.parse_args(["--sanitizer", "racecheck", "--skip-perf-test", "--sanitizer-log-dir", directory])
            args.sanitizer_analysis_timeout_secs = 1
            args.sanitizer_control_group = SimpleNamespace(all_gather=lambda local, stage: [local])
            scope = st.SanitizerRacecheckScope(args, 0)
            scope.expected = 1
            with patch.object(st.time, "monotonic", side_effect=[0, 2, 2]):
                with self.assertRaisesRegex(TimeoutError, "pending ranks=\\[0\\]"):
                    scope.wait_analysis()

    def test_discarded_records_never_count_as_coverage(self):
        text = (
            "[mssanitizer] Start racecheck sanitizer on kernel dispatch_jit\n"
            "[mssanitizer] [error] Some records were discarded, the detection result maybe unreliable!\n"
            "[mssanitizer] Sanitizer finished on kernel dispatch_jit. No error detected.\n"
        )
        evidence = st.sanitizer_log_evidence(text, "racecheck", "dispatch_jit")
        self.assertEqual(evidence["coverage"], "missing")
        self.assertEqual(evidence["diagnostics_status"], "error")
        self.assertEqual(len(evidence["record_errors"]), 1)

    def test_partial_or_unrelated_checks_are_not_coverage(self):
        for text in (
            "[mssanitizer] initialized",
            "[mssanitizer] Start memcheck sanitizer on kernel dispatch_jit",
            "[mssanitizer] Start memcheck sanitizer on kernel other\n"
            "[mssanitizer] Sanitizer finished on kernel other. No error detected.",
        ):
            self.assertEqual(
                st.sanitizer_log_evidence(text, "memcheck", "dispatch_jit")["diagnostics_status"],
                "coverage_missing",
            )

    def test_warning_or_corrupt_records_cannot_be_hidden_by_clean_summary(self):
        for diagnostic in (
            "====== WARNING: out of bounds of size 32",
            "====== ERROR: illegal write of size 128",
            "[mssanitizer] [error] Parse record failed, Unknown RecordType(4096)",
        ):
            text = (
                "[mssanitizer] Start memcheck sanitizer on kernel dispatch_jit\n" + diagnostic + "\n"
                "[mssanitizer] Sanitizer finished on kernel dispatch_jit. No error detected."
            )
            self.assertEqual(st.sanitizer_log_evidence(text, "memcheck", "dispatch_jit")["diagnostics_status"], "error")

    def test_zero_exit_requires_worker_success_and_completed_target_checks(self):
        for worker_success in (False, True):
            with tempfile.TemporaryDirectory() as directory:
                args = self.args("--skip-perf-test", "--sanitizer-log-dir", directory)

                def run(command, env):
                    self.assertEqual(env["RANK"], "3")
                    self.assertEqual(env["DEEPEP_JIT_SANITIZER"], "1")
                    self.assertEqual(env["PYTORCH_NO_NPU_MEMORY_CACHING"], "1")
                    Path(command[command.index("--log-file") + 1]).write_text(
                        "[mssanitizer] Start memcheck sanitizer on kernel dispatch_jit\n"
                        "[mssanitizer] Sanitizer finished on kernel dispatch_jit. No error detected."
                    )
                    if worker_success:
                        Path(env["DEEPEP_ST_SANITIZER_SUCCESS_FILE"]).write_text(
                            json.dumps({"rank": 3, "status": "passed"})
                        )
                    return SimpleNamespace(returncode=0)

                with (
                    patch.dict(os.environ, LOCAL_RANK="3", RANK="3", DEEPEP_EP16_STATIC_TEST_ROOT=""),
                    patch.object(st.shutil, "which", return_value="/cann/bin/mssanitizer"),
                    patch.object(st.subprocess, "run", side_effect=run),
                ):
                    if worker_success:
                        st.launch_sanitizer(args, [])
                    else:
                        with self.assertRaisesRegex(RuntimeError, "worker did not finish"):
                            st.launch_sanitizer(args, [])

    def test_report_only_preserves_errors_and_requires_complete_coverage(self):
        for report_only, complete in ((False, True), (True, True), (True, False)):
            with tempfile.TemporaryDirectory() as directory:
                extra = ["--sanitizer-report-only"] if report_only else []
                args = self.args("--skip-perf-test", "--sanitizer-log-dir", directory, *extra)

                def run(command, env):
                    Path(command[command.index("--log-file") + 1]).write_text(
                        "[mssanitizer] Start memcheck sanitizer on kernel dispatch_jit\n"
                        "====== ERROR: illegal write of size 32\n"
                        + ("[mssanitizer] Sanitizer finished on kernel dispatch_jit.\n" if complete else "")
                    )
                    Path(env["DEEPEP_ST_SANITIZER_SUCCESS_FILE"]).write_text(
                        json.dumps({"rank": 3, "status": "passed"})
                    )
                    return SimpleNamespace(returncode=0)

                with (
                    patch.dict(os.environ, LOCAL_RANK="3", RANK="3", DEEPEP_EP16_STATIC_TEST_ROOT=""),
                    patch.object(st.shutil, "which", return_value="/cann/bin/mssanitizer"),
                    patch.object(st.subprocess, "run", side_effect=run),
                ):
                    if report_only and complete:
                        st.launch_sanitizer(args, [])
                    else:
                        with self.assertRaises(RuntimeError):
                            st.launch_sanitizer(args, [])
                evidence = json.loads((Path(directory) / "memcheck_rank_003.json").read_text())
                self.assertEqual(evidence["diagnostics_status"], "error")
                self.assertEqual(evidence["clean_checks"], 0)
                self.assertEqual(evidence["diagnostics"], ["====== ERROR: illegal write of size 32"])


if __name__ == "__main__":
    unittest.main()
