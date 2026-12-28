# Copyright (c) 2026, Lu Lu
from contextlib import ExitStack, redirect_stderr
from http.client import IncompleteRead
import io
import os
from pathlib import Path
import runpy
import subprocess
import tempfile
import unittest
from unittest import mock
from urllib.error import ContentTooShortError, HTTPError, URLError

installer = runpy.run_path(str(Path(__file__).resolve().parents[1] / "install_daily_cann.py"))
daily_packages, install = installer["daily_packages"], installer["install"]
prefix = installer["PREFIX"]
toolkit = "Ascend-cann-toolkit_9.3.0_linux-x86_64.run"
ops = "Ascend-cann-950-ops_9.3.0_linux-x86_64.run"
etag = '"' + "a" * 32 + '-37"'


def listing(*names, truncated="false"):
    rows = "".join(f"<Contents><Key>{prefix}{name}</Key><ETag>{etag}</ETag><Size>4</Size></Contents>" for name in names)
    return io.BytesIO(
        f'<ListBucketResult xmlns="urn:obs"><IsTruncated>{truncated}</IsTruncated>{rows}</ListBucketResult>'.encode()
    )


def package_response(name, body=b"data", tag=etag):
    response = io.BytesIO(body)
    response.status, response.headers = 200, {"ETag": tag}
    response.geturl = lambda: installer["OBS"] + prefix + name
    return response


class DailyCannTests(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.root = Path(stack.enter_context(tempfile.TemporaryDirectory())) / "daily"
        self.urlopen = mock.Mock()
        self.log = self.root.parent / "ascend_install.log"
        stack.enter_context(mock.patch.dict(install.__globals__, urlopen=self.urlopen, _install_log=lambda: self.log))
        self.run_package = stack.enter_context(mock.patch("subprocess.run"))
        self.sleep = stack.enter_context(mock.patch("time.sleep"))
        stack.enter_context(mock.patch("platform.machine", return_value="x86_64"))
        stack.enter_context(mock.patch("os.geteuid", create=True, return_value=0))
        stack.enter_context(mock.patch.dict("os.environ", GITHUB_ACTIONS="true", GITHUB_EVENT_NAME="workflow_dispatch"))

    def test_downloads_and_installs_only_the_matching_pair_in_order(self):
        self.assertEqual(prefix, "version_combo_snapshot/9.3.0/latest/run/x86_64-linux/")

        def download(request, timeout):
            if isinstance(request, str):
                self.assertEqual(request, installer["OBS"] + "?prefix=" + prefix)
                return listing(ops, ops.replace("950", "910b"), toolkit.replace("x86_64", "aarch64"), toolkit)
            self.assertEqual(request.get_header("If-match"), etag)
            self.assertTrue(request.full_url.startswith(installer["OBS"] + prefix))
            return package_response(request.full_url.rsplit("/", 1)[-1])

        def run(args, cwd, check):
            self.assertTrue(check)
            self.assertEqual((Path(cwd) / args[1]).read_bytes(), b"data")

        self.urlopen.side_effect = download
        self.run_package.side_effect = run
        install(self.root)
        self.assertEqual(
            [call.args[0] for call in self.run_package.call_args_list],
            [["bash", f"./{name}", "--install", "--quiet", f"--install-path={self.root}"] for name in (toolkit, ops)],
        )

    def test_rejects_missing_mismatched_ambiguous_or_partial_listing(self):
        old = toolkit.replace("9.3.0", "9.2.0")
        for data in (
            listing(toolkit),
            listing(old, ops),
            listing(old, toolkit, ops),
            listing(toolkit, ops, truncated="true"),
        ):
            self.urlopen.return_value = data
            with self.assertRaises(ValueError):
                daily_packages()
        self.sleep.assert_not_called()

    def test_retries_listing_and_only_the_interrupted_package(self):
        self.urlopen.side_effect = [
            URLError(TimeoutError()),
            HTTPError("listing", 503, "Unavailable", {}, None),
            listing(toolkit, ops),
            package_response(toolkit),
            package_response(ops, b"bad"),
            ConnectionResetError(),
            package_response(ops),
        ]

        def check_file(args, cwd, check):
            self.assertEqual((Path(cwd) / args[1]).read_bytes(), b"data")

        self.run_package.side_effect = check_file
        install(self.root)
        self.assertEqual([call.args[0][1] for call in self.run_package.call_args_list], [f"./{toolkit}", f"./{ops}"])
        requests = [call.args[0] for call in self.urlopen.call_args_list[3:]]
        self.assertEqual([r.full_url.rsplit("/", 1)[-1] for r in requests], [toolkit, ops, ops, ops])
        self.assertTrue(all(r.get_header("If-match") == etag for r in requests))
        self.assertEqual(self.sleep.call_args_list, [mock.call(5), mock.call(10)] * 2)

    def test_stops_after_three_download_attempts(self):
        self.urlopen.side_effect = [
            listing(toolkit, ops),
            IncompleteRead(b"ab"),
            HTTPError("download", 429, "Too Many Requests", {}, None),
            package_response(toolkit, b"bad"),
        ]
        with self.assertRaises(ContentTooShortError):
            install(self.root)
        self.assertEqual(self.urlopen.call_count, 4)
        self.assertEqual(self.sleep.call_count, 2)
        self.run_package.assert_not_called()

    def test_installer_failure_does_not_retry_or_download_the_second_package(self):
        self.urlopen.side_effect = [listing(toolkit, ops), package_response(toolkit)]
        self.run_package.side_effect = TimeoutError()
        with self.assertRaises(TimeoutError):
            install(self.root)
        self.run_package.assert_called_once()
        self.sleep.assert_not_called()
        self.assertEqual(self.urlopen.call_count, 2)

    @unittest.skipUnless(os.name == "posix", "CANN requires POSIX directory permissions")
    def test_new_install_root_permissions_ignore_restrictive_umask(self):
        previous = os.umask(0o077)
        try:
            for uid, mode in ((0, 0o755), (1000, 0o750)):
                with self.subTest(uid=uid), mock.patch("os.geteuid", return_value=uid):
                    self.urlopen.side_effect = [listing(toolkit, ops), package_response(toolkit), package_response(ops)]
                    root = self.root.with_name(f"daily-{uid}")
                    install(root)
                    self.assertEqual(root.stat().st_mode & 0o777, mode)
        finally:
            os.umask(previous)

    def test_failed_install_includes_only_new_diagnostics_and_preserves_error(self):
        self.urlopen.side_effect = [listing(toolkit, ops), package_response(toolkit), package_response(ops)]
        self.log.write_text("[ERROR] previous installation\n")
        failure = subprocess.CalledProcessError(4, "install")

        def run(args, cwd, check):
            with self.log.open("a") as log:
                if args[1] == f"./{toolkit}":
                    log.write("[WARNING] earlier package\n")
                    return
                log.write("[INFO] unrelated\n[WARNING] parent permissions\n[ERROR] install failed\n")
            raise failure

        self.run_package.side_effect = run
        with redirect_stderr(io.StringIO()) as output, self.assertRaises(subprocess.CalledProcessError) as exc:
            install(self.root)
        self.assertIs(exc.exception, failure)
        self.assertEqual(output.getvalue(), "CANN: [WARNING] parent permissions\nCANN: [ERROR] install failed\n")
        self.sleep.assert_not_called()

    def test_missing_install_log_preserves_toolkit_failure(self):
        self.urlopen.side_effect = [listing(toolkit, ops), package_response(toolkit)]
        self.run_package.side_effect = subprocess.CalledProcessError(4, "install")
        with self.assertRaises(subprocess.CalledProcessError) as exc:
            install(self.root)
        self.assertEqual(exc.exception.returncode, 4)
        self.run_package.assert_called_once()
        self.assertEqual(self.urlopen.call_count, 2)

    def test_never_retries_changed_objects_invalid_responses_or_local_errors(self):
        for i, (response, error) in enumerate(
            (
                (HTTPError("download", 412, "Precondition Failed", {}, None), HTTPError),
                (HTTPError("download", 403, "Forbidden", {}, None), HTTPError),
                (package_response(toolkit, tag="changed"), RuntimeError),
                (package_response(toolkit, b"extra"), RuntimeError),
                (PermissionError(), PermissionError),
            )
        ):
            with self.subTest(i=i), self.assertRaises(error):
                self.urlopen.side_effect = [listing(toolkit, ops), response]
                install(self.root.with_name(f"invalid-{i}"))
        self.sleep.assert_not_called()
        self.run_package.assert_not_called()

    def test_guards_before_any_download(self):
        with mock.patch("platform.machine", return_value="aarch64"), self.assertRaises(RuntimeError):
            install(self.root)
        for event in ("pull_request", "schedule"):
            with mock.patch.dict("os.environ", GITHUB_EVENT_NAME=event), self.assertRaises(RuntimeError):
                install(self.root)
        with self.assertRaises(ValueError):
            install(Path("relative"))
        with self.assertRaises(FileExistsError):
            install(self.root.parent)
        self.urlopen.assert_not_called()
