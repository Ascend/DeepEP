# Copyright (c) 2026, Lu Lu
from itertools import product
import json
from pathlib import Path
import runpy
import subprocess
import tempfile
import unittest
from unittest import mock

import yaml

ROOT = Path(__file__).resolve().parents[2]
runner = runpy.run_path(str(ROOT / "ci/run_a5.py"))
NPU_RUNNER_LABELS = ["self-hosted", "linux", "ascend950", "deepep-ci"]
MESH_PCIE_RUNNER = "linux-amd64-a5-4"
MESH_PCIE_IMAGE = "swr.cn-south-1.myhuaweicloud.com/ascendhub/torch-npu:2.12.0.post3-cann9.2.0-950-ubuntu22.04-py3.12"


class GateTests(unittest.TestCase):
    def test_shmem_dependency_update_requires_matching_gitlink_lock_and_sdk(self):
        check = runner["check_shmem_pin"]
        commands = check.__globals__["subprocess"]
        revision = "a" * 40
        entry = f"160000 commit {revision}\tthird-party/shmem\n"
        with tempfile.TemporaryDirectory() as location, mock.patch.object(commands, "check_output") as tree:
            source = Path(location)
            sdk = source / "sdk"
            sdk.mkdir()
            lock = source / "dependencies.lock.json"
            lock.write_text(json.dumps({"shmem": {"revision": revision}}))
            manifest = sdk / "deepep-sdk.json"
            tree.return_value = entry
            with self.assertRaises(FileNotFoundError):
                check(source, sdk)
            manifest.write_text(json.dumps({"revision": "b" * 40}))
            with self.assertRaisesRegex(ValueError, "SDK revision"):
                check(source, sdk)
            manifest.write_text(json.dumps({"revision": revision}))
            self.assertEqual(check(source, sdk), revision)
            for invalid in ("", entry.replace("160000 commit", "040000 tree"), entry.replace(revision, "c" * 40)):
                tree.return_value = invalid
                with self.assertRaisesRegex(ValueError, "gitlink"):
                    check(source, sdk)

    def test_pure_aot_skips_jit_dependencies(self):
        prepare = runner["prepare_jit_dependencies"]
        for env in ({}, {"DEEPEP_BUILD_MEGAMOE": "OFF"}, {"DEEPEP_DISPATCH_JIT": "OFF", "DEEPEP_BUILD_MEGAMOE": "OFF"}):
            with self.subTest(env=env), mock.patch.object(prepare.__globals__["subprocess"], "check_output") as git:
                with mock.patch.dict(prepare.__globals__, run=mock.Mock()) as scope:
                    prepare(Path("/ci/source"), Path("/ci/output"), env)
                    git.assert_not_called()
                    scope["run"].assert_not_called()

    def test_jit_dependencies_use_trusted_urls_and_pr_gitlinks(self):
        prepare = runner["prepare_jit_dependencies"]
        source, output = Path("/ci/source"), Path("/ci/output")
        names = ("third-party/deep_jit", "third-party/fmt")
        calls = []

        def git(args, *, env, text):
            self.assertNotIn("LD_LIBRARY_PATH", env)
            self.assertNotIn("LD_PRELOAD", env)
            calls.append(args)
            if args[3] == "remote":
                name = Path(args[2]).relative_to(source).as_posix()
                if len(args) == 4:
                    return "origin\nalternate\n"
                self.assertEqual(args[4], "set-url")
                self.assertIn(args[5], {"origin", "alternate"})
                self.assertEqual(args[6], f"https://trusted.example/{Path(name).name}.git")
                return ""
            self.assertEqual(args[3:6], ["config", "--blob=HEAD:.gitmodules", "--get"])
            key = args[-1]
            name = key.removeprefix("submodule.").rsplit(".", 1)[0]
            if key.endswith(".path"):
                self.assertEqual(args[2], str(source))
                return name
            self.assertEqual(args[2], str(ROOT))
            return f"https://trusted.example/{Path(name).name}.git"

        modes = (("ON", "OFF"), ("OFF", "ON"), ("ON", "ON"))
        for (jit, megamoe), reused in product(modes, (False, True)):
            calls.clear()
            env = {"PATH": "/usr/bin", "DEEPEP_DISPATCH_JIT": jit, "DEEPEP_BUILD_MEGAMOE": megamoe}
            with self.subTest(env=env, reused=reused), mock.patch.object(Path, "exists", return_value=reused):
                with mock.patch.object(prepare.__globals__["subprocess"], "check_output", side_effect=git):
                    with mock.patch.dict(prepare.__globals__, run=mock.Mock()) as scope:
                        prepare(source, output, {**env, "LD_LIBRARY_PATH": "/sdk", "LD_PRELOAD": "/driver"})
                        command = scope["run"].call_args.args[0]
                        self.assertEqual(command[-7:], ["submodule", "update", "--init", "--checkout", "--", *names])
                        for name in names:
                            self.assertIn(
                                f"submodule.{name}.url=https://trusted.example/{Path(name).name}.git", command
                            )
                        self.assertNotIn("--remote", command)
                        self.assertNotIn("--recursive", command)
                        self.assertEqual(scope["run"].call_args.kwargs["env"], env)
                        self.assertEqual(scope["run"].call_args.kwargs["log"], output / "jit-dependencies.log")
            self.assertEqual(len(calls), 10 if reused else 4)

    def test_jit_dependency_path_changes_fail_before_fetch(self):
        prepare = runner["prepare_jit_dependencies"]
        with mock.patch.object(prepare.__globals__["subprocess"], "check_output", return_value="other/path"):
            with mock.patch.dict(prepare.__globals__, run=mock.Mock()) as scope:
                with self.assertRaisesRegex(ValueError, "Unexpected JIT dependency path"):
                    prepare(Path("/ci/source"), Path("/ci/output"), {"DEEPEP_DISPATCH_JIT": "ON"})
                scope["run"].assert_not_called()

    def test_device_and_port_configuration(self):
        good = dict(
            DEEPEP_CI_DEVICES="0,1", DEEPEP_CI_MASTER_PORT="19090", DEEPEP_CI_SHMEM_PORT="19091", CI_MODE="quick"
        )
        self.assertEqual(runner["configuration"](good), (2, [19090, 19091]))
        self.assertEqual(runner["configuration"](good | {"CI_MODE": "auto"}), (2, [19090, 19091]))
        for key, value in (
            ("DEEPEP_CI_DEVICES", ""),
            ("DEEPEP_CI_DEVICES", "0,00"),
            ("DEEPEP_CI_DEVICES", "0,1,2"),
            ("DEEPEP_CI_DEVICES", "0,x"),
            ("DEEPEP_CI_MASTER_PORT", "19091"),
            ("DEEPEP_CI_MASTER_PORT", "1"),
            ("CI_MODE", "scoped"),
        ):
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                runner["configuration"](good | {key: value})

    def test_container_runtime_uses_logical_ids_for_assigned_cards(self):
        ids = runner["runtime_device_ids"]
        self.assertEqual(ids((4, 5, 6, 7), assigned="4,5,6,7"), "0,1,2,3")
        self.assertEqual(ids((2, 6), assigned="2,6"), "0,1")
        self.assertEqual(ids((6, 7), assigned="4,5,6,7"), "2,3")
        self.assertEqual(ids((7, 5), assigned="4,5,6,7"), "3,1")
        self.assertEqual(ids((2, 6)), "2,6")

    def test_container_rejects_invalid_allocations_and_unassigned_cards(self):
        ids = runner["runtime_device_ids"]
        for assigned in ("", "all", "4,,6", "4,5,05,6"):
            with self.subTest(assigned=assigned), self.assertRaisesRegex(ValueError, "ASCEND_VISIBLE_DEVICES"):
                ids((4, 6), assigned=assigned)
        with self.assertRaisesRegex(ValueError, "must be a subset"):
            ids((4, 8), assigned="4,5,6,7")

    def test_container_wrapper_preserves_allocation_with_custom_runner_env(self):
        with tempfile.TemporaryDirectory() as location:
            root = Path(location)
            config = root / "deepep-ci/runner.env"
            config.parent.mkdir()
            config.write_text("DEEPEP_CI_DEVICES=6,7\n")
            (root / "source").mkdir()
            launcher = root / "trusted-ci/ci/run_a5.sh"
            launcher.parent.mkdir(parents=True)
            launcher.write_text(
                'source "$HOME/deepep-ci/runner.env"\necho "$DEEPEP_CI_ASSIGNED_DEVICES $DEEPEP_CI_DEVICES"\n'
            )
            output = subprocess.check_output(
                [
                    "bash",
                    "-c",
                    'mktemp() { mkdir "$HOME/work" && echo "$HOME/work"; }; source "$1"',
                    "test",
                    ROOT / "ci/run_a5_container.sh",
                ],
                cwd=root,
                env=dict(
                    HOME=location,
                    GITHUB_WORKSPACE=location,
                    GITHUB_RUN_ID="1",
                    GITHUB_RUN_ATTEMPT="1",
                    ASCEND_VISIBLE_DEVICES="4,5,6,7",
                ),
                text=True,
            )
            self.assertEqual(output.strip(), "4,5,6,7 6,7")
            self.assertEqual(config.read_text(), "DEEPEP_CI_DEVICES=6,7\n")

    def test_discovers_idle_healthy_pair_across_all_runner_devices(self):
        topology = """\
     NPU0 NPU1 NPU2 NPU3 NPU4 NPU5 NPU6 NPU7 CPU Affinity
NPU0 X    PHB  PHB  PHB  SYS  SYS  SYS  SYS  0-63,128-191
NPU1 PHB  X    PHB  PHB  SYS  SYS  SYS  SYS  0-63,128-191
NPU2 PHB  PHB  X    PHB  SYS  SYS  SYS  SYS  0-63,128-191
NPU3 PHB  PHB  PHB  X    SYS  SYS  SYS  SYS  0-63,128-191
NPU4 SYS  SYS  SYS  SYS  X    PHB  PHB  PHB  64-127,192-255
NPU5 SYS  SYS  SYS  SYS  PHB  X    PHB  PHB  64-127,192-255
NPU6 SYS  SYS  SYS  SYS  PHB  PHB  X    PHB  64-127,192-255
NPU7 SYS  SYS  SYS  SYS  PHB  PHB  PHB  X    64-127,192-255
"""
        snapshot = """\
| 0 | Ascend950PR | Alarm | 415.0 101 0 / 0 |
| 1 | Ascend950PR | OK    | 270.0  65 0 / 0 |
| 2 | Ascend950PR | OK    | 215.0  60 0 / 0 |
| 3 | Ascend950PR | OK    | 216.0  68 0 / 0 |
| 4 | Ascend950PR | OK    | 217.0  64 0 / 0 |
| 5 | Ascend950PR | OK    | 218.0  62 0 / 0 |
| 6 | Ascend950PR | OK    | 218.0  62 0 / 0 |
| 7 | Ascend950PR | OK    | 218.0  63 0 / 0 |
| No running processes found in NPU 0 |
| 1 | 4567 | python | 128 |
| No running processes found in NPU 2 |
| 3 | 4568 | python | 128 |
| 4 | 4569 | python | 128 |
| No running processes found in NPU 5 |
| No running processes found in NPU 6 |
| No running processes found in NPU 7 |
"""
        select = runner["select_device_pair"]
        commands = select.__globals__["subprocess"]
        clock = select.__globals__["time"]
        with mock.patch.object(commands, "check_output", side_effect=[topology, snapshot]) as command:
            self.assertEqual(select(), (5, 6))
            self.assertEqual(
                command.call_args_list,
                [
                    mock.call(["npu-smi", "info", "-t", "topo"], text=True, timeout=15),
                    mock.call(["npu-smi", "info"], text=True, timeout=15),
                ],
            )

        cross_only = snapshot.replace("| No running processes found in NPU 5 |\n", "").replace(
            "| No running processes found in NPU 6 |\n", ""
        )
        with (
            mock.patch.object(commands, "check_output", side_effect=[topology, cross_only, snapshot]),
            mock.patch.object(clock, "monotonic", side_effect=[0, 0]),
            mock.patch.object(clock, "sleep") as sleep,
        ):
            self.assertEqual(select(wait_seconds=15), (5, 6))
            sleep.assert_called_once_with(15)

        with (
            mock.patch.object(commands, "check_output", side_effect=[topology, cross_only, cross_only]),
            mock.patch.object(clock, "monotonic", side_effect=[0, 0, 15]),
            mock.patch.object(clock, "sleep") as sleep,
            mock.patch("builtins.print") as message,
        ):
            self.assertEqual(select(wait_seconds=15), (5, 7))
            sleep.assert_called_once_with(15)
            warning = message.call_args.args[0]
            self.assertTrue(warning.startswith("::warning::"))
            self.assertIn("Parallel tasks may still be running", warning)

        all_busy = "\n".join(line for line in snapshot.splitlines() if "No running processes" not in line)
        with (
            mock.patch.object(commands, "check_output", side_effect=[topology, all_busy]),
            mock.patch("builtins.print"),
        ):
            self.assertEqual(select(wait_seconds=0), (5, 6))

        cold_warning = snapshot.replace("| OK    | 218.0  62", "| Warning | 218.0  49", 1)
        two_warnings = cold_warning.replace("| OK    | 218.0  63", "| WARNING | 218.0  48")
        no_idle_ok = two_warnings.replace("| OK    | 218.0  62", "| Alarm | 218.0  35")
        for reading, expected in (
            (cold_warning, (6, 7)),
            (two_warnings, (6, 7)),
            (no_idle_ok, (5, 7)),
        ):
            with (
                self.subTest(expected=expected),
                mock.patch.object(commands, "check_output", side_effect=[topology, reading]),
            ):
                self.assertEqual(select(), expected)

        idle_warnings = cross_only.replace("| OK    | 215.0  60", "| WARNING | 215.0  31").replace(
            "| OK    | 218.0  63", "| WARNING | 218.0  32"
        )
        with (
            mock.patch.object(commands, "check_output", side_effect=[topology, idle_warnings]),
            mock.patch("builtins.print"),
        ):
            self.assertEqual(select(wait_seconds=0), (5, 6))

        no_usable_pair = all_busy.replace("| OK    |", "| Alarm |")
        with (
            mock.patch.object(commands, "check_output", side_effect=[topology, no_usable_pair]) as command,
            mock.patch.object(clock, "sleep") as sleep,
            self.assertRaisesRegex(RuntimeError, "No OK or WARNING NPU pair in one CPU locality"),
        ):
            select()
        self.assertEqual(command.call_count, 2)
        sleep.assert_not_called()

    def test_failed_device_attempts_do_not_supply_reports_to_a_retry(self):
        retry = runner["retry_device_case"]
        with tempfile.TemporaryDirectory() as location:
            directory = Path(location) / "dispatch"

            def check(attempt):
                directory.mkdir()
                (directory / "rank-0.json").write_text(str(attempt))
                if attempt < 3:
                    raise ValueError("Missing or unexpected rank reports")

            action = mock.Mock(side_effect=check)
            with mock.patch("builtins.print") as warning:
                retry("dispatch", directory, action)

            self.assertEqual(action.call_args_list, [mock.call(1), mock.call(2), mock.call(3)])
            self.assertEqual(warning.call_count, 2)
            for attempt in (1, 2):
                report = directory.with_name(f"dispatch-attempt-{attempt}") / "rank-0.json"
                self.assertEqual(report.read_text(), str(attempt))
            self.assertEqual((directory / "rank-0.json").read_text(), "3")

    def test_device_case_fails_after_three_retries_and_does_not_retry_cancellation(self):
        retry = runner["retry_device_case"]
        with tempfile.TemporaryDirectory() as location, mock.patch("builtins.print") as warning:
            directory = Path(location) / "combine"
            action = mock.Mock(side_effect=ValueError("Incorrect result"))
            with self.assertRaisesRegex(RuntimeError, "combine failed after 4 attempts: Incorrect result"):
                retry("combine", directory, action)
            self.assertEqual(action.call_args_list, [mock.call(i) for i in range(1, 5)])
            self.assertEqual(warning.call_count, 3)

            action = mock.Mock(side_effect=runner["CIInterrupted"]("CI interrupted"))
            with self.assertRaises(runner["CIInterrupted"]):
                retry("combine", directory, action)
            action.assert_called_once_with(1)
            self.assertEqual(warning.call_count, 3)

    def test_matrix_runs_independent_dispatch_and_combine_checks(self):
        for world in (2, 4, 8):
            for mode, tokens in (("quick", 32), ("full", 257)):
                self.assertEqual(runner["cases"](world, mode), [("dispatch", tokens), ("combine", tokens)])

    def test_auto_uses_the_original_scripts_at_32_tokens(self):
        for world in (2, 4, 8):
            cases = runner["auto_cases"](world)
            self.assertEqual(len(cases), 8 if world == 8 else 4)
            for name, script, flags in cases:
                self.assertEqual(flags[flags.index("--tokens") + 1], "32")
                self.assertNotIn("--machine-type", flags)
                if name.startswith("dispatch-"):
                    self.assertEqual(script, "test_dispatch.py")
                    self.assertIn("both", flags)
                else:
                    self.assertEqual(script, "test_combine.py")
                    self.assertIn("--with-dispatch", flags)
                    self.assertIn("--no-use-1g-huge-pages", flags)

    def test_auto_combine_requires_real_dispatch_and_notify_evidence(self):
        with tempfile.TemporaryDirectory() as location:
            directory = Path(location)
            rank_paths = [directory / f"rank-{rank}.json" for rank in range(2)]
            data = dict(
                world_size=2,
                tokens=32,
                checks=1,
                passed=True,
                source_sha256="sha",
                dispatch_checked=True,
                notify_checked=True,
            )
            for rank, path in enumerate(rank_paths):
                path.write_text(json.dumps(data | {"rank": rank}))
            verify = runner["verify_ranks"]
            verify(directory, 2, "sha", "combine-server-bf16", 32, auto=True)
            rank_paths[0].write_text(json.dumps(data | {"rank": 0, "notify_checked": False}))
            with self.assertRaisesRegex(ValueError, "Auto Combine did not validate"):
                verify(directory, 2, "sha", "combine-server-bf16", 32, auto=True)

    def test_rank_reports_fail_closed(self):
        with tempfile.TemporaryDirectory() as location:
            directory = Path(location)
            data = dict(
                world_size=2,
                passed=True,
                checks=4,
                source_sha256="sha",
                machine_type="mesh_pcie",
                transport="mte",
                check="combine",
                tokens=32,
            )
            first = directory / "rank-0.json"
            second = directory / "rank-1.json"
            first.write_text(json.dumps(data | {"rank": 0}))
            second.write_text(json.dumps(data | {"rank": 1}))
            verify = runner["verify_ranks"]
            verify(directory, 2, "sha", "combine", 32)
            for mutation in (
                {"passed": False},
                {"checks": 0},
                {"checks": True},
                {"source_sha256": "old"},
                {"machine_type": "mesh_clos"},
                {"transport": "udma"},
                {"check": "dispatch"},
                {"tokens": 33},
                {"rank": 1},
                {"world_size": 4},
            ):
                with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                    first.write_text(json.dumps(data | {"rank": 0} | mutation))
                    verify(directory, 2, "sha", "combine", 32)
            first.write_text(json.dumps(data | {"rank": 0}))
            second.unlink()
            with self.assertRaisesRegex(ValueError, "Missing or unexpected rank reports"):
                verify(directory, 2, "sha", "combine", 32)

    def test_cleanup_finds_nested_and_adopted_children(self):
        self.assertEqual(runner["descendants"]({2: 1, 3: 2, 4: 1, 5: 99, 6: 3}, 1), {2, 3, 4, 6})

    def test_timeout_also_reclaims_nested_sessions(self):
        run = runner["run"]
        process = mock.Mock()
        process.wait.side_effect = TimeoutError("timed out")
        group, children = mock.Mock(), mock.Mock()
        with tempfile.TemporaryDirectory() as directory:
            with mock.patch.dict(run.__globals__, stop_group=group, stop_children=children):
                with mock.patch.object(run.__globals__["subprocess"], "Popen", return_value=process):
                    with self.assertRaises(TimeoutError):
                        run(["test"], cwd=directory, env={}, log=Path(directory) / "test.log", timeout=1)
        group.assert_called_once_with(process)
        children.assert_called_once_with()

    def test_issue_check_uses_trusted_code_on_description_edits_without_polling(self):
        path = ROOT / ".github/workflows/issue-link.yml"
        workflow = yaml.load(path.read_text(), Loader=yaml.BaseLoader)
        triggers = workflow["on"]
        self.assertEqual(set(triggers), {"pull_request_target", "issue_comment", "workflow_dispatch"})
        self.assertEqual(triggers["workflow_dispatch"]["inputs"]["pr_number"]["required"], "true")
        self.assertNotIn("branches", triggers["pull_request_target"])
        self.assertNotIn("branches-ignore", triggers["pull_request_target"])
        self.assertTrue(
            {"opened", "edited", "synchronize", "reopened", "ready_for_review"}
            <= set(triggers["pull_request_target"]["types"])
        )
        job = workflow["jobs"]["verify"]
        self.assertEqual(
            job["permissions"],
            {"contents": "read", "issues": "read", "pull-requests": "read", "statuses": "write"},
        )
        self.assertIn("github.ref == format('refs/heads/{0}', github.event.repository.default_branch)", job["if"])
        self.assertIn("!cancelled()", job["if"])
        self.assertIn("github.event_name == 'workflow_dispatch'", job["if"])
        self.assertIn("github.event_name == 'pull_request_target'", job["if"])
        checkout, check = job["steps"]
        self.assertEqual(checkout["with"]["ref"], "${{ github.workflow_sha }}")
        self.assertEqual(checkout["with"]["persist-credentials"], "false")
        # Keep retries in the script to avoid multiplying attempts at the action level.
        self.assertEqual(check["with"].get("retries", "0"), "0")
        self.assertIn("checkLinkedIssues", check["with"]["script"])

    def test_issue_comment_requires_authorization_before_entering_the_pr_queue(self):
        path = ROOT / ".github/workflows/issue-link.yml"
        workflow = yaml.load(path.read_text(), Loader=yaml.BaseLoader)
        self.assertEqual(workflow["on"]["issue_comment"]["types"], ["created"])
        self.assertNotIn("concurrency", workflow)
        self.assertEqual(workflow["permissions"], {"contents": "read"})
        auth = workflow["jobs"]["authorize_comment"]
        self.assertNotIn("permissions", auth)
        self.assertIn("github.ref == format('refs/heads/{0}', github.event.repository.default_branch)", auth["if"])
        self.assertIn("github.event.issue.pull_request", auth["if"])
        self.assertIn("github.event.issue.state == 'open'", auth["if"])
        self.assertIn("contains(github.event.comment.body, '/check-issue')", auth["if"])
        checkout, access = auth["steps"]
        self.assertEqual(checkout["with"]["ref"], "${{ github.workflow_sha }}")
        self.assertEqual(checkout["with"]["persist-credentials"], "false")
        self.assertIn("canRecheckFromComment", access["with"]["script"])
        self.assertIn("core", access["with"]["script"])
        self.assertNotIn("${{", access["with"]["script"])
        self.assertEqual(access["id"], "access")
        self.assertEqual(auth["outputs"]["allowed"], "${{ steps.access.outputs.result }}")
        job = workflow["jobs"]["verify"]
        self.assertEqual(job["needs"], "authorize_comment")
        self.assertIn("github.event_name == 'issue_comment'", job["if"])
        self.assertIn("needs.authorize_comment.result == 'success'", job["if"])
        self.assertIn("needs.authorize_comment.outputs.allowed == 'true'", job["if"])
        self.assertEqual(job["concurrency"]["cancel-in-progress"], "false")
        self.assertEqual(
            job["concurrency"]["group"],
            "linked-issue-${{ github.event.pull_request.number || github.event.issue.number || inputs.pr_number }}",
        )

    def test_workflow_trust_and_finalization(self):
        workflows = ROOT / ".github/workflows"

        def read(name):
            return yaml.load((workflows / name).read_text(), Loader=yaml.BaseLoader)

        workflow = read("npu-ci.yml")
        self.assertEqual(workflow["name"], "DeepEP Single-host NPU CI")
        self.assertEqual(set(workflow["on"]), {"workflow_dispatch"})
        inputs = workflow["on"]["workflow_dispatch"]["inputs"]
        self.assertEqual(inputs["ci_mode"]["options"], ["quick", "full", "auto"])
        self.assertEqual(inputs["pr_number"]["required"], "true")
        self.assertIn("inputs.ci_mode == 'auto'", workflow["concurrency"]["group"])
        jobs = workflow["jobs"]
        default_labels = json.dumps([MESH_PCIE_RUNNER])
        auto_labels = json.dumps([*NPU_RUNNER_LABELS, "deepep-auto-ht"], separators=(",", ":"))
        self.assertEqual(
            jobs["a5"]["runs-on"],
            f"${{{{ fromJSON(inputs.ci_mode == 'auto' && '{auto_labels}' || '{default_labels}') }}}}",
        )
        self.assertEqual(jobs["a5"]["container"], f"${{{{ inputs.ci_mode != 'auto' && '{MESH_PCIE_IMAGE}' || '' }}}}")
        build = jobs["a5"]["steps"][2]
        self.assertEqual(build["shell"], "bash")
        self.assertIn('if [[ "$CI_MODE" == auto ]]', build["run"])
        self.assertIn("exec bash trusted-ci/ci/run_a5.sh", build["run"])
        self.assertIn("bash trusted-ci/ci/run_a5_container.sh", build["run"])
        self.assertIn("/auto/**/*.json", jobs["a5"]["steps"][3]["with"]["path"])
        self.assertEqual(jobs["a5"]["permissions"], {"contents": "read"})
        self.assertIn("always()", jobs["finalize"]["if"])
        self.assertEqual(jobs["finalize"]["runs-on"], "ubuntu-24.04")
        self.assertEqual(workflow["concurrency"]["cancel-in-progress"], "false")
        self.assertEqual(jobs["a5"]["steps"][1]["with"]["fetch-depth"], "0")
        for job in jobs.values():
            for step in job["steps"]:
                if step.get("uses", "").startswith("actions/checkout"):
                    self.assertEqual(step["with"]["persist-credentials"], "false")
        pending = read("npu-status.yml")
        self.assertIn("pull_request_target", pending["on"])
        self.assertIn("default_branch", pending["jobs"]["pending"]["if"])
        comments = read("npu-comment.yml")
        self.assertEqual(set(comments["on"]), {"issue_comment"})
        self.assertIn("issue.pull_request", comments["jobs"]["dispatch"]["if"])
        for job in (pending["jobs"]["pending"], comments["jobs"]["dispatch"]):
            checkout = job["steps"][0]["with"]
            self.assertEqual(checkout, {"ref": "${{ github.workflow_sha }}", "persist-credentials": "false"})
        for name in ("cpu-ci.yml", "ci-contract.yml"):
            automatic = read(name)
            self.assertIn("pull_request", automatic["on"])
            self.assertFalse(
                any("paths" in trigger for trigger in automatic["on"].values() if isinstance(trigger, dict))
            )

    def test_daily_workflow_targets_only_the_default_branch_mesh_pcie_run(self):
        workflow = ROOT / ".github/workflows/Nightly-CI-v1.0.0_dev-pipeline_deepep.yml"
        daily = yaml.load(workflow.read_text(), Loader=yaml.BaseLoader)
        self.assertEqual(daily["name"], "DeepEP Nightly CI")
        self.assertEqual(set(daily["on"]), {"workflow_dispatch"})
        inputs = daily["on"]["workflow_dispatch"]["inputs"]
        self.assertEqual(set(inputs), {"ci_mode"})
        self.assertEqual(inputs["ci_mode"]["options"], ["quick", "full"])
        self.assertEqual(daily["env"]["CI_PR"], "")
        self.assertEqual(daily["env"]["CI_HEAD_SHA"], "${{ github.sha }}")
        self.assertEqual(daily["env"]["CI_BASE_SHA"], daily["env"]["CI_HEAD_SHA"])
        self.assertEqual(daily["env"]["CI_TRUSTED_SHA"], "${{ github.workflow_sha }}")
        self.assertEqual(daily["permissions"], {"contents": "read"})
        jobs = daily["jobs"]
        self.assertEqual(jobs["mesh-pcie"]["needs"], "prepare")
        self.assertEqual(jobs["mesh-pcie"]["runs-on"], MESH_PCIE_RUNNER)
        self.assertEqual(jobs["mesh-pcie"]["container"], {"image": MESH_PCIE_IMAGE})
        self.assertEqual(jobs["mesh-pcie"]["steps"][2]["run"], "bash trusted-ci/ci/run_a5_container.sh")
        self.assertEqual(jobs["summarize"]["permissions"], {"contents": "read", "actions": "read"})
        for job in jobs.values():
            for step in job["steps"]:
                if step.get("uses", "").startswith("actions/checkout"):
                    self.assertEqual(step["with"]["persist-credentials"], "false")


if __name__ == "__main__":
    unittest.main()
