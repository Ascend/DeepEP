# Copyright (c) 2026, Lu Lu
import hashlib
from itertools import product
import json
import os
from pathlib import Path
import runpy
import shutil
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

    @unittest.skipUnless(shutil.which("bash") and os.name == "posix", "Requires Linux shell tools")
    def test_pr_container_builds_changed_shmem_pin_in_job_directory(self):
        with tempfile.TemporaryDirectory() as location:
            root = Path(location)
            source = root / "source"
            (source / "ci").mkdir(parents=True)
            launcher = source / "ci/run_a5.sh"
            shutil.copyfile(ROOT / "ci/run_a5.sh", launcher)
            config = root / "deepep-ci/runner.env"
            config.parent.mkdir()
            config.write_text(
                "DEEPEP_CI_DEVICES=0,1 DEEPEP_CI_MASTER_PORT=19090 DEEPEP_CI_SHMEM_PORT=19091\n"
                'SHMEM_ROOT="$HOME/shared" ASCEND_HOME_PATH="$HOME/cann" DEEPEP_CI_LOCK="$HOME/lock"\n'
                'DEEPEP_CI_PYTHON="$HOME/bin/ci-python"\n'
            )
            tools = root / "bin"
            tools.mkdir()
            scripts = {
                "g++": "exit 0",
                "git": 'case "$*" in *base:third-party/shmem) printf "%040d\\n" 1;; '
                '*HEAD:third-party/shmem) printf "%040d\\n" 2;; *"submodule update"*) :;; *) exit 1;; esac',
                "ci-python": 'case "$1" in */build_shmem.py) sdk="$HOME/source/third-party/shmem/install/shmem"; '
                'mkdir -p "$sdk"; echo built > "$sdk/deepep-sdk.json";; '
                '*/record_shmem_sdk.py) test -f "$3/deepep-sdk.json";; '
                '*/run_a5.py) printf "%s\\n" "$SHMEM_ROOT";; *) exit 1;; esac',
            }
            for name, code in scripts.items():
                executable = tools / name
                executable.write_text(f"#!/bin/bash\n{code}\n")
                executable.chmod(0o700)
            env = dict(os.environ, HOME=location, PATH=f"{tools}{os.pathsep}{os.environ['PATH']}", CI_PR="101")
            env.update(CI_BASE_SHA="base", CI_MODE="auto")
            command = ["bash", str(launcher), str(source), str(root / "results")]
            host = subprocess.check_output(command, env=env, text=True).splitlines()
            self.assertEqual(host[-1], str(root / "deepep-ci/shmem-sdks" / f"{2:040d}"))
            self.assertFalse((source / "third-party/shmem/install").exists())

            sdk = root / "container/shmem-sdk"
            container = subprocess.check_output(
                command, env=dict(env, CI_MODE="default", DEEPEP_CI_PR_SHMEM_ROOT=str(sdk)), text=True
            ).splitlines()
            self.assertEqual(container[-1], str(sdk))
            self.assertEqual((sdk / "deepep-sdk.json").read_text(), "built\n")
            self.assertFalse((root / "shared").exists())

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

    def test_mesh_ht_capacity_checks_every_visible_card_before_launch(self):
        check = runner["check_mesh_ht"]
        with tempfile.TemporaryDirectory() as location, mock.patch.dict(check.__globals__, stop_children=mock.Mock()):
            output = Path(location)
            # Exercise the runner's compile, link and launch commands with a two-device ACL stub.
            header = output / "include/acl/acl.h"
            header.parent.mkdir(parents=True)
            header.write_text(
                (ROOT / "tests/runtime/stubs/acl/acl.h").read_text()
                + "\nint aclInit(const char*);\nint aclFinalize();\nint aclrtGetDeviceCount(uint32_t*);\n"
            )
            stubs = output / "acl_stubs.cpp"
            stubs.write_text(
                """#include <acl/acl.h>
#include <cstdlib>
int aclInit(const char*) { return ACL_SUCCESS; }
int aclFinalize() { return ACL_SUCCESS; }
int aclrtGetDeviceCount(uint32_t* count) { *count = 2; return ACL_SUCCESS; }
int aclrtGetDeviceInfo(int device, aclDeviceInfo attr, int64_t* value) {
    if (attr != ACL_DEV_ATTR_VECTOR_CORE_NUM || device < 0 || device > 1) return 1;
    *value = device == 0 ? 64 : std::atoi(std::getenv("SECOND_AIV"));
    return ACL_SUCCESS;
}
"""
            )
            library = output / "lib64/libascendcl.so"
            library.parent.mkdir()
            subprocess.run(
                ["g++", "-std=c++17", "-shared", "-fPIC", "-I", output / "include", stubs, "-o", library],
                check=True,
            )
            env = {"PATH": os.environ["PATH"], "ASCEND_HOME_PATH": location, "LD_LIBRARY_PATH": str(library.parent)}
            log = output / "mesh-ht-capacity.log"
            for expected, second, error in ((2, 64, ""), (2, 56, "at least 64"), (4, 64, "expected 4")):
                with self.subTest(expected=expected, second=second):
                    env["SECOND_AIV"] = str(second)
                    if error:
                        with self.assertRaises(subprocess.CalledProcessError):
                            check(expected, output, env)
                        self.assertIn(error, log.read_text())
                    else:
                        check(expected, output, env)
                        self.assertIn("logical device 1: 64 available AIVs", log.read_text())

    def test_device_and_port_configuration(self):
        good = dict(
            DEEPEP_CI_DEVICES="0,1", DEEPEP_CI_MASTER_PORT="19090", DEEPEP_CI_SHMEM_PORT="19091", CI_MODE="default"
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
            ("CI_MODE", "direct"),
            ("CI_MODE", "quick"),
            ("CI_MODE", "full"),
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
            launcher = root / "source/ci/run_a5.sh"
            launcher.parent.mkdir()
            launcher.write_text(
                'test "$DEEPEP_CI_PR_SHMEM_ROOT" = "$DEEPEP_CI_WORK/shmem-sdk" || exit 1\n'
                'source "$HOME/deepep-ci/runner.env"\necho "$DEEPEP_CI_ASSIGNED_DEVICES $DEEPEP_CI_DEVICES"\n'
                'mkdir -p "$2/default/mesh_pcie-dispatch-t32"\n'
                'echo "{}" > "$2/default/mesh_pcie-dispatch-t32/rank-0.json"\n'
            )
            output = subprocess.check_output(
                [
                    "bash",
                    "-c",
                    'mktemp() { mkdir "$HOME/work" && echo "$HOME/work"; }; source "$1" "$2"',
                    "test",
                    ROOT / "ci/run_a5_container.sh",
                    "source",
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
            self.assertTrue((root / "deepep-1-1/default/mesh_pcie-dispatch-t32/rank-0.json").is_file())
            self.assertFalse((root / "deepep-1-1/daily-cann.log").exists())

    def test_container_preserves_daily_cann_output_and_installer_exit_code(self):
        for status in (12, 0):
            with self.subTest(status=status), tempfile.TemporaryDirectory() as location:
                root = Path(location)
                (root / "source").mkdir()
                ci = root / "trusted-ci/ci"
                ci.mkdir(parents=True)
                (ci / "install_daily_cann.py").write_text(
                    "import os, sys\nfrom pathlib import Path\n"
                    'work = Path(os.environ["DEEPEP_CI_WORK"])\n'
                    'parent = Path("/opt") if os.geteuid() == 0 else Path.home()\n'
                    "assert Path(sys.argv[1]) == parent / work.name\n"
                    'assert os.environ["DEEPEP_CI_DAILY_ROOT"] == sys.argv[1]\n'
                    "assert work.stat().st_mode & 0o777 == 0o700\n"
                    'print("download", flush=True)\nprint("installer", file=sys.stderr)\n'
                    f"sys.exit({status})\n"
                )
                (ci / "run_a5.sh").write_text('touch "$HOME/a5-started"\n')
                result = subprocess.run(
                    [
                        "bash",
                        "-c",
                        'mktemp() { mkdir -p -m 700 "$HOME/tmp/deepep.test" && '
                        'echo "$HOME/tmp/deepep.test"; }; script=$1; shift; source "$script"',
                        "test",
                        ROOT / "ci/run_a5_container.sh",
                    ],
                    cwd=root,
                    env=dict(
                        HOME=location,
                        GITHUB_WORKSPACE=location,
                        GITHUB_RUN_ID="42",
                        GITHUB_RUN_ATTEMPT="2",
                        ASCEND_VISIBLE_DEVICES="0,1",
                        DEEPEP_CI_DAILY_CANN="true",
                    ),
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                )
                self.assertEqual(result.returncode, status, result.stdout)
                self.assertEqual((root / "a5-started").exists(), status == 0)
                self.assertEqual(result.stdout, "download\ninstaller\n")
                self.assertEqual((root / "deepep-42-2/daily-cann.log").read_text(), result.stdout)

    def test_daily_cann_overrides_the_runner_sdk_only_for_daily_builds(self):
        with tempfile.TemporaryDirectory() as location:
            root = Path(location)
            config = root / "deepep-ci/runner.env"
            config.parent.mkdir()
            # Stop at the machine lock, before building SHMEM or touching any devices.
            config.write_text(
                'export ASCEND_HOME_PATH="$HOME/image" ASCEND_OPP_PATH="$HOME/image/opp"\n'
                "DEEPEP_CI_DEVICES=0,1 DEEPEP_CI_MASTER_PORT=19090 DEEPEP_CI_SHMEM_PORT=19091\n"
                'SHMEM_ROOT="$HOME/shmem" DEEPEP_CI_LOCK="$HOME/lock"\n'
                'flock() { echo "$ASCEND_HOME_PATH"; exit 0; }\n'
            )

            def selected_sdk(daily, daily_root=str(root / "Ascend")):
                return subprocess.check_output(
                    ["bash", ROOT / "ci/run_a5.sh"],
                    env=dict(
                        PATH=os.environ["PATH"],
                        HOME=location,
                        DEEPEP_CI_DAILY_ROOT=daily_root,
                        DEEPEP_CI_DAILY_CANN=daily,
                    ),
                    stderr=subprocess.STDOUT,
                    text=True,
                ).splitlines()[-1]

            for layout in ("ascend-toolkit", "cann"):
                sdk = root / "Ascend" / layout
                compiler = sdk / "tools/bisheng_compiler/bin/bisheng"
                compiler.parent.mkdir(parents=True)
                compiler.touch()
                (sdk / "opp").mkdir()
                (sdk / "set_env.sh").write_text(
                    f'export ASCEND_HOME_PATH="$HOME/Ascend/{layout}"\nexport ASCEND_OPP_PATH="$ASCEND_HOME_PATH/opp"\n'
                )
                self.assertEqual(selected_sdk("true"), str(sdk))
            self.assertEqual(selected_sdk("false"), str(root / "image"))

            alias = root / "sdk-link"
            alias.symlink_to(root / "Ascend", target_is_directory=True)
            for daily_root in (str(alias), f"{location}//Ascend"):
                with self.subTest(daily_root=daily_root):
                    self.assertEqual(selected_sdk("true", daily_root), str(root / "Ascend/cann"))

            outside = root / "image"
            outside.mkdir()
            opp = root / "Ascend/cann/opp"
            opp.rmdir()
            opp.symlink_to(outside, target_is_directory=True)
            with self.assertRaises(subprocess.CalledProcessError) as error:
                selected_sdk("true", str(alias))
            self.assertIn("Daily CANN path missing or outside", error.exception.output)
            self.assertIn(str(opp), error.exception.output)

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

    def test_direct_uses_backend_specific_shapes(self):
        ops = ("dispatch", "combine")
        expected = list(product(("mesh_pcie",), ops, (32, 257), (7168,)))
        expected.extend(product(("global_clos",), ops, (8192, 16384), (2816, 6144, 7168)))
        for world in (2, 4, 8):
            self.assertCountEqual(runner["direct_cases"](world), expected)
        for matrix in ("direct_cases", "auto_cases"):
            with self.subTest(matrix=matrix), self.assertRaises(ValueError):
                runner[matrix](3)

    def run_default_failure(self, case, error, expected_error, message):
        main = runner["main"]
        env = dict(
            CI_MODE="default",
            CI_HEAD_SHA="a" * 40,
            CI_BASE_SHA="b" * 40,
            SHMEM_ROOT="/sdk",
            DEEPEP_CI_DEVICES="0,1,2,3",
            DEEPEP_CI_MASTER_PORT="19090",
            DEEPEP_CI_SHMEM_PORT="19091",
        )
        with tempfile.TemporaryDirectory() as location:
            root = Path(location)
            output = root / "out"
            args = ["run_a5.py", "--source", str(root / "src"), "--output", str(output)]

            def run(command, *, log, **kwargs):
                if log.name == "package.log":
                    package = output / "package"
                    (package / "dist").mkdir(parents=True)
                    (package / "dist/test.whl").write_bytes(b"wheel")
                    info = {"shmem": {"revision": "pin"}, "megamoe": {"enabled": True}, "source_sha256": "src"}
                    data = {
                        "wheel_sha256": hashlib.sha256(b"wheel").hexdigest(),
                        "runtime_ranks": 0,
                        "build_info": info,
                    }
                    (package / "validation.json").write_text(json.dumps(data))
                if "--machine-type" in command:
                    self.assertEqual(command[command.index("--machine-type") - 1], ROOT / "ci/run_direct.py")
                if log.name.startswith("global_clos-"):
                    tokens = command[command.index("--tokens") + 1]
                    hidden = command[command.index("--hidden") + 1]
                    self.assertIn(f"-t{tokens}-h{hidden}-", log.name)
                if log.name.startswith(f"{case}-attempt-"):
                    self.assertEqual(command[command.index("--output") + 1], output / "default" / case)
                    log.write_text("failed")
                    raise error

            with (
                mock.patch.dict("os.environ", env, clear=True),
                mock.patch("sys.argv", args),
                mock.patch("builtins.print"),
                mock.patch.object(subprocess, "check_output", return_value=env["CI_HEAD_SHA"]),
                mock.patch.object(subprocess, "run", return_value=mock.Mock(returncode=0)),
                mock.patch.dict(
                    main.__globals__,
                    signal=mock.Mock(),
                    ctypes=mock.Mock(),
                    run=run,
                    verify_ranks=mock.Mock(),
                    check_shmem_pin=mock.Mock(return_value="pin"),
                ),
            ):
                main.__globals__["ctypes"].CDLL.return_value.prctl.return_value = 0
                with self.assertRaisesRegex(expected_error, message):
                    main()
            self.assertEqual(len(list(output.glob(f"{case}-attempt-*.log"))), 4)
            report = json.loads((output / "result.json").read_text())
            self.assertEqual(report["status"], "failure")
            self.assertRegex(report["error"], message)
            return {s["name"]: s["status"] for s in report["stages"]}

    def test_direct_failure_keeps_later_results_but_fails_the_job(self):
        case = "mesh_pcie-dispatch-t32"
        stages = self.run_default_failure(
            case, subprocess.CalledProcessError(1, "torchrun"), RuntimeError, f"Failed NPU cases: {case}$"
        )
        self.assertEqual(stages[case], "failure")
        self.assertEqual(stages["global_clos-combine-t16384-h7168"], "success")
        self.assertEqual(stages["megamoe"], "success")

    def test_device_timeout_stops_after_retries_and_saves_partial_results(self):
        case = "global_clos-dispatch-t8192-h2816"
        stages = self.run_default_failure(
            case,
            subprocess.TimeoutExpired("torchrun", 1200),
            TimeoutError,
            f"{case} timed out after 1200s on attempt 4",
        )
        self.assertEqual(stages["mesh_pcie-combine-t257"], "success")
        self.assertEqual(stages[case], "failure")
        self.assertEqual(list(stages)[-1], case)

    def test_auto_uses_the_original_scripts_at_32_tokens(self):
        for world in (2, 4, 8):
            cases = runner["auto_cases"](world)
            dedups = ["server", "rank"] if world == 8 else ["server"]
            self.assertCountEqual(
                [name for name, _, _ in cases],
                [f"dispatch-{d}" for d in dedups]
                + [f"combine-{d}-{variant}" for d in dedups for variant in ("bf16", "fp8", "no-weights")],
            )
            for name, script, flags in cases:
                self.assertIn(f"--{name.split('-')[1]}-dedup", flags)
                self.assertEqual(flags[flags.index("--tokens") + 1], "32")
                self.assertEqual(flags[flags.index("--route") + 1], "all")
                self.assertEqual(flags[flags.index("--repeat") + 1], "3")
                self.assertNotIn("--machine-type", flags)
                if name.startswith("dispatch-"):
                    self.assertEqual(script, "test_dispatch.py")
                    self.assertEqual(flags[flags.index("--dtype") + 1], "both")
                else:
                    self.assertEqual(script, "test_combine.py")
                    self.assertIn("--with-dispatch", flags)
                    self.assertIn("--no-use-1g-huge-pages", flags)
                    if name.endswith("-no-weights"):
                        self.assertIn("--without-weights", flags)
                    else:
                        self.assertIn("--with-weights", flags)
                        self.assertEqual(flags[flags.index("--dispatch-dtype") + 1], name.split("-")[-1])

    def test_auto_reports_require_discovered_backend_and_full_coverage(self):
        with tempfile.TemporaryDirectory() as location:
            directory = Path(location)
            verify = runner["verify_ranks"]
            common = dict(
                world_size=2,
                tokens=32,
                passed=True,
                source_sha256="sha",
                machine_type="mesh_clos",
                selection_source="rootinfo",
                hidden=7168,
                topk=6,
                experts=256,
                route="all",
                deduplication="server",
            )

            def check_reports(name, data, mutations):
                for rank in range(2):
                    (directory / f"rank-{rank}.json").write_text(json.dumps(data | {"rank": rank}))
                verify(directory, 2, "sha", name, 32, machine="mesh_clos")
                for mutation in mutations:
                    with self.subTest(name=name, mutation=mutation), self.assertRaises(ValueError):
                        (directory / "rank-1.json").write_text(json.dumps(data | {"rank": 1} | mutation))
                        verify(directory, 2, "sha", name, 32, machine="mesh_clos")

            check_reports(
                "dispatch-server",
                dict(common, dtype="both", checks=72),
                [
                    {"machine_type": "global_clos"},
                    {"selection_source": "explicit"},
                    {"deduplication": "rank"},
                    {"route": "normal"},
                    {"hidden": 128},
                    {"topk": 1},
                    {"experts": 128},
                    {"dtype": "bf16"},
                    {"checks": 71},
                ],
            )
            combine = dict(
                common,
                selection_source="dcmi_board_rule",
                checks=21,
                dispatch_checked=True,
                notify_checked=True,
            )
            for variant, dtype, weighted in (
                ("bf16", "bf16", True),
                ("fp8", "fp8", True),
                ("no-weights", "bf16", False),
            ):
                check_reports(
                    f"combine-server-{variant}",
                    dict(combine, dispatch_dtype=dtype, with_weights=weighted),
                    [
                        {"notify_checked": False},
                        {"dispatch_checked": False},
                        {"dispatch_dtype": "bf16" if dtype == "fp8" else "fp8"},
                        {"with_weights": not weighted},
                        {"checks": 20},
                    ],
                )

    def test_rank_reports_fail_closed(self):
        with tempfile.TemporaryDirectory() as location:
            directory = Path(location)
            data = dict(
                world_size=2,
                passed=True,
                checks=4,
                source_sha256="sha",
                machine_type="mesh_pcie",
                selection_source="dcmi_board_rule",
                transport="mte",
                check="combine",
                tokens=32,
                hidden=7168,
            )
            first = directory / "rank-0.json"
            second = directory / "rank-1.json"
            first.write_text(json.dumps(data | {"rank": 0}))
            second.write_text(json.dumps(data | {"rank": 1}))
            verify = runner["verify_ranks"]
            verify(directory, 2, "sha", "combine", 32, machine="mesh_pcie")
            for mutation in (
                {"passed": False},
                {"checks": 0},
                {"checks": True},
                {"checks": 3},
                {"source_sha256": "old"},
                {"machine_type": "mesh_clos"},
                {"selection_source": "explicit"},
                {"selection_source": None},
                {"transport": "udma"},
                {"check": "dispatch"},
                {"tokens": 33},
                {"hidden": 2816},
                {"hidden": None},
                {"rank": 1},
                {"world_size": 4},
            ):
                with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                    first.write_text(json.dumps(data | {"rank": 0} | mutation))
                    verify(directory, 2, "sha", "combine", 32, machine="mesh_pcie")
            first.write_text(json.dumps(data | {"rank": 0}))
            second.unlink()
            with self.assertRaisesRegex(ValueError, "Missing or unexpected rank reports"):
                verify(directory, 2, "sha", "combine", 32, machine="mesh_pcie")

            udma = dict(
                data,
                machine_type="global_clos",
                selection_source="explicit",
                transport="udma",
                tokens=8192,
                hidden=2816,
            )
            first.write_text(json.dumps(udma | {"rank": 0}))
            second.write_text(json.dumps(udma | {"rank": 1}))
            verify(directory, 2, "sha", "combine", 8192, machine="global_clos", hidden=2816)
            for mutation in (
                {"transport": "mte"},
                {"selection_source": "rootinfo"},
                {"selection_source": None},
                {"hidden": 6144},
                {"hidden": None},
            ):
                second.write_text(json.dumps(udma | {"rank": 1} | mutation))
                with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                    verify(directory, 2, "sha", "combine", 8192, machine="global_clos", hidden=2816)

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
        self.assertEqual(set(inputs), {"pr_number", "ci_mode", "requested_by"})
        self.assertEqual(inputs["ci_mode"]["options"], ["default", "auto"])
        self.assertEqual(inputs["ci_mode"]["default"], "default")
        self.assertEqual(inputs["pr_number"]["required"], "true")
        self.assertEqual(
            workflow["concurrency"]["group"], "deepep-npu-pr-${{ inputs.pr_number }}-${{ inputs.ci_mode }}"
        )
        self.assertEqual(workflow["concurrency"]["cancel-in-progress"], "false")
        jobs = workflow["jobs"]
        a5 = jobs["a5"]
        self.assertEqual(a5["needs"], "prepare")
        self.assertNotIn("strategy", a5)
        self.assertEqual(jobs["prepare"]["steps"][1]["env"]["CI_MODE"], "${{ inputs.ci_mode }}")
        self.assertEqual(a5["permissions"], {"contents": "read"})
        default_labels = json.dumps([MESH_PCIE_RUNNER])
        auto_labels = json.dumps([*NPU_RUNNER_LABELS, "deepep-auto-ht"], separators=(",", ":"))
        self.assertEqual(
            a5["runs-on"],
            f"${{{{ fromJSON(inputs.ci_mode == 'auto' && '{auto_labels}' || '{default_labels}') }}}}",
        )
        self.assertEqual(a5["container"], f"${{{{ inputs.ci_mode != 'auto' && '{MESH_PCIE_IMAGE}' || '' }}}}")
        source, build, upload = a5["steps"]
        self.assertEqual(source["with"]["path"], "source")
        self.assertEqual(source["with"]["repository"], "${{ needs.prepare.outputs.head_repo }}")
        self.assertEqual(source["with"]["ref"], "${{ needs.prepare.outputs.head_sha }}")
        self.assertEqual(source["with"]["fetch-depth"], "0")
        self.assertEqual(build["shell"], "bash")
        self.assertEqual(build["env"]["CI_MODE"], "${{ inputs.ci_mode }}")
        self.assertIn('if [[ "$CI_MODE" == auto ]]', build["run"])
        self.assertIn('git -C source cat-file -e "$CI_BASE_SHA^{commit}"', build["run"])
        self.assertIn("exec bash source/ci/run_a5.sh", build["run"])
        self.assertIn("bash source/ci/run_a5_container.sh source", build["run"])
        attempt = "deepep-${{ github.run_id }}-${{ github.run_attempt }}"
        self.assertEqual(upload["if"], "always()")
        self.assertEqual(upload["env"]["REPORTS"], "${{ inputs.ci_mode == 'auto' && runner.temp || '.' }}/" + attempt)
        self.assertEqual(upload["with"]["name"], attempt + "-${{ inputs.ci_mode }}")
        self.assertEqual(upload["with"]["if-no-files-found"], "error")
        for path in (
            "result.json",
            "*.log",
            "package/validation.json",
            "package/*tests.xml",
            "package/dist/*",
            "default/**/*.json",
            "auto/**/*.json",
            "megamoe/**/*.json",
        ):
            self.assertIn("${{ env.REPORTS }}/" + path, upload["with"]["path"].splitlines())
        finalize = jobs["finalize"]
        self.assertEqual(finalize["needs"], ["prepare", "a5"])
        self.assertEqual(finalize["if"], "always() && needs.prepare.result == 'success'")
        self.assertEqual(finalize["runs-on"], "ubuntu-24.04")
        self.assertEqual(
            finalize["permissions"],
            {"actions": "read", "contents": "read", "pull-requests": "write", "statuses": "write"},
        )
        self.assertEqual(jobs["prepare"]["permissions"]["pull-requests"], "read")
        download, publish = finalize["steps"][1:]
        self.assertEqual(download["with"], {"name": upload["with"]["name"], "path": "reports"})
        self.assertEqual(download["id"], "reports")
        self.assertEqual(download["continue-on-error"], "true")
        self.assertEqual(publish["if"], "always()")
        self.assertEqual(publish["env"]["CI_MODE"], "${{ inputs.ci_mode }}")
        self.assertEqual(publish["env"]["CI_A5_RESULT"], "${{ needs.a5.result }}")
        self.assertEqual(publish["env"]["CI_DOWNLOAD_RESULT"], "${{ steps.reports.outcome }}")
        self.assertIn("require('./ci/github.cjs').finalize(", publish["with"]["script"])
        for job in jobs.values():
            for step in job["steps"]:
                if step.get("uses", "").startswith("actions/checkout"):
                    self.assertEqual(step["with"]["persist-credentials"], "false")
                    if step is not source:
                        self.assertEqual(step["with"]["ref"], "${{ github.workflow_sha }}")
        pending = read("npu-status.yml")
        contract = read("ci-contract.yml")
        self.assertEqual(
            set(contract["on"]["pull_request"]["types"]),
            {"opened", "synchronize", "reopened", "ready_for_review", "edited"},
        )
        self.assertEqual(pending["on"], {"workflow_run": {"workflows": [contract["name"]], "types": ["requested"]}})
        self.assertEqual(pending["permissions"], {"contents": "read", "pull-requests": "read", "statuses": "write"})
        job = pending["jobs"]["pending"]
        self.assertIn("github.event.workflow_run.event == 'pull_request'", job["if"])
        self.assertIn("github.event.workflow.path == '.github/workflows/ci-contract.yml'", job["if"])
        self.assertEqual([step["uses"] for step in job["steps"]], ["actions/checkout@v6", "actions/github-script@v8"])
        self.assertIn("require('./ci/github.cjs').markPending(", job["steps"][1]["with"]["script"])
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

    def test_dated_builds_use_the_channel_and_skip_the_first_tag(self):
        command = runner["package_command"]
        for env in ({}, {"CI_PR": "48", "DEEPEP_CI_NIGHTLY_BUILD": "20261224-1"}):
            args = command(ROOT, Path("dist"), env)
            self.assertNotIn("--wheel-date", args)
            self.assertNotIn("--wheel-channel", args)
            self.assertNotIn("--wheel-build-number", args)
        for build, tag in (("1", None), ("2", "1"), ("3", "2"), ("13", "12")):
            for channel in ("nightly", "release"):
                env = {"CI_PR": "", f"DEEPEP_CI_{channel.upper()}_BUILD": f"20261224-{build}"}
                kwargs = {} if channel == "nightly" else {"channel": channel}
                args = command(ROOT, Path("dist"), env, **kwargs)
                expected = ["--wheel-date", "20261224", "--wheel-channel", channel]
                if tag is not None:
                    expected += ["--wheel-build-number", tag]
                self.assertEqual(args[args.index("--wheel-date") :], expected)
        with self.assertRaises(KeyError):
            command(ROOT, Path("dist"), {"CI_PR": ""})
        with self.assertRaises(KeyError):
            command(ROOT, Path("dist"), {"CI_PR": "", "DEEPEP_CI_NIGHTLY_BUILD": "20261224-7"}, channel="release")

    def test_release_workflow_builds_only_the_resolved_branch_without_obs(self):
        workflow = ROOT / ".github/workflows/release-wheel.yml"
        text = workflow.read_text(encoding="utf-8")
        release = yaml.load(text, Loader=yaml.BaseLoader)
        self.assertEqual(set(release["on"]), {"workflow_dispatch"})
        inputs = release["on"]["workflow_dispatch"]["inputs"]
        self.assertEqual(set(inputs), {"branch"})
        self.assertEqual((inputs["branch"]["required"], inputs["branch"]["type"]), ("true", "string"))
        self.assertEqual(release["permissions"], {"contents": "read"})
        self.assertNotIn("secrets.", text)
        self.assertNotIn("DEEPEP_CI_NIGHTLY_BUILD", text)
        self.assertEqual(release["concurrency"]["group"], "deepep-release-wheel")
        self.assertEqual(release["concurrency"]["queue"], "max")
        trusted = "${{ github.workflow_sha }}"
        source = "${{ needs.prepare.outputs.source_sha }}"
        self.assertEqual(release["env"], {"CI_TRUSTED_SHA": trusted, "CI_PR": "", "CI_MODE": "default"})
        jobs = release["jobs"]
        self.assertEqual(set(jobs), {"prepare", "a5", "verify"})
        for job in jobs.values():
            for permission in job.get("permissions", {}).values():
                self.assertEqual(permission, "read")
            for step in job["steps"]:
                if step.get("uses", "").startswith("actions/checkout@"):
                    checkout = step["with"]
                    self.assertEqual(checkout["persist-credentials"], "false")
                    self.assertEqual(checkout["ref"], source if checkout.get("path") == "source" else trusted)
                self.assertNotIn("inputs.branch", str(step))
        prepare = jobs["prepare"]
        self.assertIn("default_branch", prepare["steps"][0]["if"])
        self.assertIn(".prepareRelease(", prepare["steps"][-1]["with"]["script"])
        self.assertEqual(prepare["outputs"]["source_sha"], "${{ steps.resolve.outputs.result }}")
        a5 = jobs["a5"]
        self.assertEqual(a5["needs"], "prepare")
        self.assertEqual(a5["runs-on"], MESH_PCIE_RUNNER)
        self.assertEqual(a5["container"], {"image": MESH_PCIE_IMAGE})
        trusted_ci, checkout, count, build, diagnostic, logs = a5["steps"]
        self.assertEqual(trusted_ci["with"]["path"], "trusted-ci")
        self.assertEqual(checkout["with"]["path"], "source")
        self.assertIn(".nextReleaseBuild(", count["with"]["script"])
        self.assertEqual(build["run"], "bash trusted-ci/ci/run_a5_container.sh")
        self.assertEqual(build["env"]["DEEPEP_CI_WHEEL_CHANNEL"], "release")
        self.assertEqual(build["env"]["DEEPEP_CI_RELEASE_BUILD"], "${{ steps.release.outputs.result }}")
        self.assertEqual(diagnostic["env"]["RELEASE_BUILD"], build["env"]["DEEPEP_CI_RELEASE_BUILD"])
        self.assertIn("-release-", logs["with"]["name"])
        verify = jobs["verify"]
        _, download, check, preview, archive = verify["steps"]
        for step in (check, build):
            self.assertEqual(step["env"]["CI_HEAD_SHA"], source)
            self.assertEqual(step["env"]["CI_BASE_SHA"], source)
        self.assertEqual(download["with"]["name"], logs["with"]["name"].replace("steps.diagnostic", "needs.a5"))
        self.assertIn(".finalizeRelease(", check["with"]["script"])
        self.assertEqual(preview["run"], "python3 -I ci/publish_wheel.py --preview-release reports/package")
        self.assertTrue(archive["uses"].startswith("actions/upload-artifact@"))
        self.assertEqual(archive["with"]["path"], "reports/package/dist/*.whl")
        self.assertNotIn("if", archive)

    def test_release_build_uses_trusted_packaging_and_selected_sources(self):
        source = Path("selected-branch")
        env = {"CI_PR": "", "DEEPEP_CI_RELEASE_BUILD": "20261224-2"}
        command = runner["package_command"]
        args = command(source, Path("dist"), env, channel="release")
        self.assertEqual(args[1], ROOT / "scripts/validate_package.py")
        self.assertEqual(args[args.index("--source") + 1], source)
        self.assertEqual(args[-2:], ["--wheel-build-number", "1"])
        for other in ({"CI_PR": "9"}, {"CI_PR": "", "DEEPEP_CI_NIGHTLY_BUILD": "20261224-1"}):
            args = command(source, Path("dist"), other)
            self.assertEqual(args[1], source / "scripts/validate_package.py")
            self.assertNotIn("--source", args)

    def test_daily_workflow_runs_default_suite_without_a_pod_runner(self):
        workflow = ROOT / ".github/workflows/Nightly-CI-v1.0.0_dev-pipeline_deepep.yml"
        daily = yaml.load(workflow.read_text(encoding="utf-8"), Loader=yaml.BaseLoader)
        self.assertEqual(daily["name"], "DeepEP Nightly CI")
        self.assertEqual(set(daily["on"]), {"workflow_dispatch"})
        self.assertEqual(
            daily["concurrency"], {"group": "deepep-daily-default", "queue": "max", "cancel-in-progress": "false"}
        )
        inputs = daily["on"]["workflow_dispatch"]["inputs"]
        self.assertEqual(set(inputs), {"daily_cann", "retry_run_id"})
        self.assertEqual(inputs["retry_run_id"]["type"], "string")
        self.assertEqual(inputs["daily_cann"]["type"], "boolean")
        self.assertEqual(inputs["daily_cann"]["default"], "false")
        self.assertIn("9.3.0", inputs["daily_cann"]["description"])
        for name in ("daily_cann", "retry_run_id"):
            self.assertRegex(inputs[name]["description"], r"[a-zA-Z].*[\u4e00-\u9fff]")
        self.assertEqual(daily["env"]["CI_MODE"], "default")
        self.assertEqual(daily["env"]["CI_PR"], "")
        self.assertEqual(daily["env"]["CI_HEAD_SHA"], "${{ github.sha }}")
        self.assertEqual(daily["env"]["CI_BASE_SHA"], daily["env"]["CI_HEAD_SHA"])
        self.assertEqual(daily["env"]["CI_TRUSTED_SHA"], "${{ github.workflow_sha }}")
        self.assertEqual(daily["permissions"], {"contents": "read"})
        jobs = daily["jobs"]
        self.assertNotIn("if", jobs["prepare"])
        self.assertIn("require('./ci/github.cjs').prepareDaily(", jobs["prepare"]["steps"][1]["with"]["script"])
        self.assertEqual(set(jobs), {"prepare", "a5", "summarize"})
        a5 = jobs["a5"]
        self.assertEqual(a5["needs"], "prepare")
        self.assertEqual(a5["if"], "${{ !inputs.retry_run_id }}")
        self.assertEqual(a5["runs-on"], MESH_PCIE_RUNNER)
        self.assertEqual(a5["container"], {"image": MESH_PCIE_IMAGE})
        self.assertEqual(a5["permissions"], {"contents": "read", "actions": "read"})
        trusted, source, nightly, build, diagnostic, upload = a5["steps"]
        self.assertEqual(trusted["with"]["path"], "trusted-ci")
        self.assertEqual(source["with"]["path"], "source")
        self.assertEqual(source["with"]["ref"], "${{ github.sha }}")
        self.assertNotIn("repository", source["with"])
        self.assertEqual(nightly["id"], "nightly")
        self.assertEqual(nightly["with"]["result-encoding"], "string")
        self.assertIn("require('./trusted-ci/ci/github.cjs').nextNightlyBuild(", nightly["with"]["script"])
        stamp = "${{ steps.nightly.outputs.result }}"
        self.assertEqual(diagnostic["id"], "diagnostic")
        self.assertEqual(diagnostic["if"], "always()")
        self.assertEqual(diagnostic["env"]["NIGHTLY_BUILD"], stamp)
        self.assertEqual(a5["outputs"]["build"], "${{ steps.diagnostic.outputs.build }}")
        self.assertEqual(build["env"]["DEEPEP_CI_NIGHTLY_BUILD"], stamp)
        self.assertEqual(build["run"], "bash trusted-ci/ci/run_a5_container.sh")
        self.assertEqual(build["env"]["DEEPEP_CI_DAILY_CANN"], "${{ inputs.daily_cann }}")
        report = "deepep-${{ github.run_id }}-${{ github.run_attempt }}-default-"
        self.assertEqual(upload["with"]["name"], report + a5["outputs"]["build"])
        self.assertEqual(upload["if"], "always()")
        self.assertIn("${{ env.REPORTS }}/*.log", upload["with"]["path"].splitlines())
        self.assertIn("/default/**/*.json", upload["with"]["path"])
        summary = jobs["summarize"]
        self.assertEqual(summary["permissions"], {"contents": "read", "actions": "read"})
        self.assertEqual(summary["needs"], ["prepare", "a5"])
        self.assertEqual(summary["if"], "always() && needs.prepare.result == 'success'")
        self.assertEqual(summary["runs-on"], "ubuntu-24.04")
        self.assertEqual(summary["timeout-minutes"], "15")
        retry, download, validate, archive, obs, publish = summary["steps"][1:]
        self.assertEqual(retry["if"], "inputs.retry_run_id")
        self.assertIn("nightlyRetry(", retry["with"]["script"])
        self.assertEqual(download["with"]["run-id"], "${{ steps.retry.outputs.run_id || github.run_id }}")
        self.assertIn("github.token", download["with"]["github-token"])
        self.assertIn("steps.retry.outputs.pattern", download["with"]["pattern"])
        self.assertIn("github.run_id, github.run_attempt, needs.a5.outputs.build", download["with"]["pattern"])
        self.assertEqual(download["with"]["path"], "reports")
        self.assertEqual(validate["env"]["CI_RETRY"], "${{ steps.retry.outputs.result }}")
        self.assertEqual(validate["env"]["CI_A5_RESULT"], "${{ needs.a5.result }}")
        self.assertEqual(validate["env"]["CI_DOWNLOAD_RESULT"], "${{ steps.reports.outcome }}")
        self.assertIn("require('./ci/github.cjs').finalizeDaily(", validate["with"]["script"])
        self.assertEqual(validate["id"], "validate")
        self.assertEqual(publish["env"]["CI_OBS_RUNNER"], "${{ steps.validate.outputs.runner_location }}")
        self.assertEqual(archive["uses"], "actions/upload-artifact@v6")
        self.assertEqual(archive["if"], a5["if"])
        self.assertEqual(archive["with"]["path"], "reports/package/dist/*.whl")
        self.assertEqual(archive["with"]["if-no-files-found"], "error")
        self.assertEqual(archive["with"]["name"], "ascend-deepep-wheel-${{ github.run_id }}-${{ github.run_attempt }}")
        self.assertEqual(obs["id"], "obs")
        self.assertEqual(
            obs["if"], "github.repository == 'Ascend/DeepEP' && (inputs.daily_cann || inputs.retry_run_id)"
        )
        self.assertEqual(publish["if"], "steps.obs.outputs.enabled == 'true'")
        self.assertEqual(obs["env"]["RETRY_RUN_ID"], "${{ inputs.retry_run_id }}")
        self.assertEqual(publish["run"], '"$RUNNER_TEMP/obs/bin/python" -I -u ci/publish_wheel.py')
        for flag, prefix in (("STAGING", "CI_ARTIFACTS_STAGING"), ("NIGHTLY", "CI_ARTIFACTS_PACKAGES")):
            for key in ("AK", "SK"):
                secret = f"secrets.{prefix}_{key}"
                self.assertEqual(obs["env"][f"{flag}_{key}"], "${{ " + secret + " != '' }}")
                self.assertEqual(publish["env"][f"{flag}_{key}"], "${{ " + secret + " }}")
        self.assertEqual(
            publish["env"]["STAGING_DEST"],
            "${{ vars.CI_ARTIFACTS_STAGING_DEST || "
            "'obs://ascend-ci-artifacts-staging/pypi/packages/ascend/repos/pypi/nightly/ascend-deepep/' }}",
        )
        self.assertEqual(
            publish["env"]["NIGHTLY_DEST"],
            "${{ vars.NIGHTLY_OBS_DEST || "
            "'obs://ascend-artifcat-packages/pypi/packages/ascend/repos/pypi/nightly/ascend-deepep/' }}",
        )
        self.assertNotIn("secrets.", str([jobs["prepare"], a5, summary["steps"][:-2]]))
        for job in jobs.values():
            for step in job["steps"]:
                if step.get("uses", "").startswith("actions/checkout"):
                    self.assertEqual(step["with"]["persist-credentials"], "false")
                    if step is not source:
                        self.assertEqual(step["with"]["ref"], "${{ github.workflow_sha }}")

    def test_nightly_counts_only_wheels_from_this_attempt(self):
        workflow = ROOT / ".github/workflows/Nightly-CI-v1.0.0_dev-pipeline_deepep.yml"
        steps = yaml.load(workflow.read_text(encoding="utf-8"), Loader=yaml.BaseLoader)["jobs"]["a5"]["steps"]
        script = next(step for step in steps if step.get("id") == "diagnostic")["run"]
        with tempfile.TemporaryDirectory() as location:
            output = Path(location) / "outputs"
            env = dict(os.environ, GITHUB_RUN_ID="42", GITHUB_RUN_ATTEMPT="2", NIGHTLY_BUILD="20280229-1")
            env["GITHUB_OUTPUT"] = str(output)
            for attempt, expected in (("1", "no-wheel"), ("2", "20280229-1")):
                directory = Path(location) / f"deepep-42-{attempt}/package/dist"
                directory.mkdir(parents=True)
                (directory / "test.whl").touch()
                output.write_text("")
                subprocess.run(["sh", "-ec", script], cwd=location, env=env, check=True)
                self.assertEqual(output.read_text().strip(), f"build={expected}")

    def test_nightly_obs_skips_only_when_all_four_secrets_are_absent(self):
        workflow = ROOT / ".github/workflows/Nightly-CI-v1.0.0_dev-pipeline_deepep.yml"
        steps = yaml.load(workflow.read_text(encoding="utf-8"), Loader=yaml.BaseLoader)["jobs"]["summarize"]["steps"]
        prepare = next(step for step in steps if step.get("id") == "obs")
        scenarios = [(flags, "1", "current", "") for flags in product(("false", "true"), repeat=4)]
        scenarios.extend((("true",) * 4, "2", sha, retry) for sha, retry in product(("current", "older"), ("", "42")))
        scenarios.extend([((flag,) * 4, "1", "current", "42") for flag in ("true", "false")])
        for flags, attempt, sha, retry in scenarios:
            with (
                self.subTest(flags=flags, attempt=attempt, sha=sha, retry=retry),
                tempfile.TemporaryDirectory() as location,
            ):
                output = Path(location) / "outputs"
                # Replace the remote branch lookup and SDK installation with local fixtures.
                script = 'python3() { mkdir -p "$3/bin"; ln -s /bin/true "$3/bin/python"; }\n'
                script += 'git() { printf "current\\trefs/heads/main\\n"; }\n'
                result = subprocess.run(
                    ["bash", "-e", "-c", script + prepare["run"]],
                    env=dict(
                        zip(("STAGING_AK", "STAGING_SK", "NIGHTLY_AK", "NIGHTLY_SK"), flags),
                        RETRY_RUN_ID=retry,
                        GITHUB_OUTPUT=str(output),
                        RUNNER_TEMP=location,
                        GITHUB_RUN_ATTEMPT=attempt,
                        GITHUB_SHA=sha,
                        GITHUB_REF="refs/heads/main",
                    ),
                    capture_output=True,
                    text=True,
                )
                ready = all(flag == "true" for flag in flags) and sha == "current"
                self.assertEqual(result.returncode == 0, len(set(flags)) == 1 and (not retry or ready), result.stderr)
                if retry and sha == "older":
                    self.assertIn("::error::", result.stderr)
                    self.assertIn("retry_run_id", result.stderr)
                self.assertEqual((Path(location) / "obs").exists(), ready)
                self.assertEqual(output.exists(), ready)
                if ready:
                    self.assertIn("enabled=true", output.read_text())


if __name__ == "__main__":
    unittest.main()
