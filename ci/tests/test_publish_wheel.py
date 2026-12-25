# Copyright (c) 2026, Lu Lu
import base64
import hashlib
import io
import json
from pathlib import Path
import runpy
import sys
import tempfile
import unittest
from unittest import mock

publisher = runpy.run_path(str(Path(__file__).resolve().parents[1] / "publish_wheel.py"))


class PublishWheelTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.wheel = self.root / "package/dist/ascend_deepep-0.1.0.dev20261224-cp312-cp312-linux_x86_64.whl"
        self.wheel.parent.mkdir(parents=True)
        self.set_wheel(b"validated wheel")
        self.wheel.with_suffix(".tar.gz").touch()

        self.sdk = mock.Mock()
        # Both buckets must work with write-only access.
        self.staging = mock.Mock(spec=["context", "putFile", "close"])
        self.client = mock.Mock(spec=["context", "putFile", "close"])
        self.sdk.ObsClient.side_effect = lambda **kw: self.staging if kw["access_key_id"] == "stage-ak" else self.client
        self.staging.putFile.return_value.status = 200
        self.client.putFile.return_value.status = 200
        self.env = {
            "STAGING_AK": "stage-ak",
            "STAGING_SK": "stage-sk",
            "STAGING_REGION": "cn-southwest-2",
            "STAGING_DEST": "obs://build-bucket/nightly/ascend-deepep/",
            "NIGHTLY_AK": "test-ak",
            "NIGHTLY_SK": "test-sk",
            "NIGHTLY_REGION": "cn-north-4",
            "NIGHTLY_DEST": "obs://test-bucket/nightly/ascend-deepep/",
        }

    def set_wheel(self, data, status="success"):
        self.wheel.write_bytes(data)
        report = {"status": status, "wheel_sha256": hashlib.sha256(data).hexdigest()}
        (self.root / "result.json").write_text(json.dumps(report))
        validation = {
            "build_info": {"source_version": self.wheel.name.split("-")[1]},
            "wheel_filename": self.wheel.name,
            "wheel_sha256": report["wheel_sha256"],
        }
        (self.root / "package/validation.json").write_text(json.dumps(validation))

    def publish(self):
        with (
            mock.patch.dict(sys.modules, obs=self.sdk, certifi=mock.Mock()),
            mock.patch.dict("os.environ", self.env),
        ):
            publisher["upload"](self.root)

    def test_puts_only_the_verified_wheel_and_checks_tls(self):
        self.publish()
        args = self.sdk.ObsClient.call_args.kwargs
        self.assertEqual(args["server"], "https://obs.cn-north-4.myhuaweicloud.com")
        self.assertTrue(args["ssl_verify"])
        digest = hashlib.md5(self.wheel.read_bytes(), usedforsecurity=False).digest()
        header = mock.call(md5=base64.b64encode(digest).decode("ascii"))
        self.assertEqual(self.sdk.PutObjectHeader.call_args_list, [header, header])
        for client, bucket in ((self.staging, "build-bucket"), (self.client, "test-bucket")):
            self.assertIs(client.context.check_hostname, True)
            client.putFile.assert_called_once_with(
                bucket,
                "nightly/ascend-deepep/" + self.wheel.name,
                str(self.wheel),
                headers=self.sdk.PutObjectHeader.return_value,
            )
            client.close.assert_called_once()

    def test_same_day_builds_keep_distinct_names_under_custom_prefixes(self):
        self.env["STAGING_DEST"] = "obs://build-bucket/ci/build/"
        self.env["NIGHTLY_DEST"] = "obs://test-bucket/ci/nightly/"
        names = [
            f"ascend_deepep-2.14.3.dev20280229{tag}-cp313-cp313-linux_aarch64.whl" for tag in ("", "-1", "-2", "-12")
        ]
        for name in names:
            self.wheel = self.wheel.rename(self.wheel.with_name(name))
            self.set_wheel(name.encode())
            self.publish()
        for client, prefix in ((self.staging, "ci/build/"), (self.client, "ci/nightly/")):
            keys = [call.args[1] for call in client.putFile.call_args_list]
            self.assertEqual(keys, [prefix + name for name in names])

    def preview_release(self):
        with (
            mock.patch.object(sys, "argv", ["publish_wheel.py", "--preview-release", str(self.root / "package")]),
            mock.patch.dict("os.environ", {}, clear=True),
            mock.patch.dict(sys.modules, obs=self.sdk),
            mock.patch("builtins.print") as output,
        ):
            publisher["main"]()
            return output

    def test_release_preview_uses_only_the_packages_bucket_without_uploading(self):
        prefix = "obs://ascend-artifcat-packages/pypi/packages/ascend/repos/pypi/ascend-deepep/"
        for tag in ("", "-1", "-2", "-12"):
            name = f"ascend_deepep-2.14.3.20280229{tag}-cp313-cp313-linux_aarch64.whl"
            self.wheel = self.wheel.rename(self.wheel.with_name(name))
            self.set_wheel(name.encode())
            (self.root / "result.json").unlink()
            self.preview_release().assert_called_once_with("Preview only: " + prefix + name)
        self.sdk.ObsClient.assert_not_called()

    def test_rejects_swapped_channels_and_renamed_nightly_wheels_before_upload(self):
        with self.assertRaisesRegex(ValueError, "channel"):
            self.preview_release()
        self.wheel = self.wheel.rename(self.wheel.with_name(self.wheel.name.replace(".dev", ".")))
        with self.assertRaisesRegex(ValueError, "validated build version"):
            self.preview_release()
        self.set_wheel(b"release")
        with self.assertRaisesRegex(ValueError, "channel"):
            self.publish()
        self.wheel.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "validated package"):
            self.preview_release()
        self.sdk.ObsClient.assert_not_called()

    def test_changing_only_the_build_tag_fails_before_preview_or_upload(self):
        for marker, operation in (("dev", self.publish), ("", self.preview_release)):
            first = f"ascend_deepep-2.3.4.{marker}20261224-1-cp312-cp312-linux_x86_64.whl"
            self.wheel = self.wheel.rename(self.wheel.with_name(first))
            self.set_wheel(b"same bytes")
            self.wheel = self.wheel.rename(self.wheel.with_name(first.replace("-1-", "-2-")))
            with self.assertRaisesRegex(ValueError, "validated filename"):
                operation()
        self.sdk.ObsClient.assert_not_called()

    def test_failed_release_replays_the_same_wheel_to_both_buckets(self):
        self.client.putFile.return_value.status = 503
        with self.assertRaisesRegex(RuntimeError, "HTTP 503"):
            self.publish()
        self.client.putFile.return_value.status = 200
        self.publish()
        for client in (self.staging, self.client):
            first, retry = client.putFile.call_args_list
            self.assertEqual(first, retry)
            self.assertEqual(retry.args[1], "nightly/ascend-deepep/" + self.wheel.name)

    def test_failed_staging_does_not_publish(self):
        self.staging.putFile.return_value.status = 503
        with self.assertRaisesRegex(RuntimeError, "HTTP 503"):
            self.publish()
        self.client.putFile.assert_not_called()

    def test_rejects_bad_configuration_before_connecting(self):
        for key, value in (
            ("STAGING_REGION", "other.example"),
            ("STAGING_DEST", "obs://build-bucket/latest/"),
            ("STAGING_DEST", "obs://ascend-artifcat-packages/pypi/packages/ascend/repos/pypi/ascend-deepep/"),
            ("NIGHTLY_DEST", "obs://ascend-artifcat-packages/pypi/packages/ascend/repos/pypi/ascend-deepep/subdir/"),
            ("NIGHTLY_DEST", "obs://test-bucket/nightly/ascend-deepep/latest/"),
            ("NIGHTLY_DEST", "https://other.example/"),
            ("NIGHTLY_DEST", "obs://bucket/../"),
            ("NIGHTLY_DEST", "obs://bucket/nightly"),
        ):
            with self.subTest(value=value), mock.patch.dict(self.env, {key: value}), self.assertRaises(ValueError):
                self.publish()
        self.sdk.ObsClient.assert_not_called()

    def test_sdk_retries_uploads_but_stops_at_the_first_redirect(self):
        self.client.putFile.return_value.status = 307
        with self.assertRaisesRegex(RuntimeError, "HTTP 307"):
            self.publish()
        options = self.sdk.ObsClient.call_args.kwargs
        self.assertEqual(options["max_retry_count"], 3)
        self.assertEqual(options["max_redirect_count"], 1)
        self.client.putFile.assert_called_once()
        self.client.close.assert_called_once()

    def test_rejects_invalid_nightly_wheel_names_before_connecting(self):
        for version in (
            "0.1.0.dev5-20261224",
            "0.1.0-1",
            "0.1.dev20261224-1",
            "0.1.0.dev2026122-1",
            "0.1.0.dev20260230-1",
            "0.1.0.dev20261224-",
            "0.1.0.dev20261224-0",
            "0.1.0.dev20261224-01",
            "0.1.0.dev20261224-1a",
        ):
            with self.subTest(version=version):
                name = self.wheel.name.replace("0.1.0.dev20261224", version)
                renamed = self.wheel.rename(self.wheel.with_name(name))
                with self.assertRaises(ValueError):
                    self.publish()
                renamed.rename(self.wheel)
        self.sdk.ObsClient.assert_not_called()

    def test_rejects_missing_extra_or_changed_wheels(self):
        other = self.wheel.with_name("other.whl")
        other.touch()
        with self.assertRaises(ValueError):
            self.publish()
        other.unlink()
        self.wheel.write_bytes(b"changed")
        with self.assertRaises(ValueError):
            self.publish()
        self.wheel.unlink()
        with self.assertRaises(ValueError):
            self.publish()
        self.sdk.ObsClient.assert_not_called()

    def test_rejects_unsuccessful_report_even_if_checksum_matches(self):
        self.set_wheel(b"failed wheel", status="failure")
        with self.assertRaises(ValueError):
            self.publish()
        self.sdk.ObsClient.assert_not_called()

    def test_upload_failures_are_not_treated_as_missing_credentials(self):
        self.client.putFile.return_value.status = 403
        with self.assertRaisesRegex(RuntimeError, "HTTP 403"):
            self.publish()
        self.client.close.assert_called_once()
        self.client.putFile.side_effect = TimeoutError()
        with (
            mock.patch("faulthandler.dump_traceback_later"),
            mock.patch("faulthandler.cancel_dump_traceback_later") as cancel,
            self.assertRaises(TimeoutError),
        ):
            self.publish()
        self.assertEqual(cancel.call_count, 2)

    def test_uploads_both_buckets_when_stderr_has_no_file_descriptor(self):
        with (
            mock.patch.object(sys, "stderr", io.StringIO()),
            mock.patch("faulthandler.cancel_dump_traceback_later") as cancel,
        ):
            self.publish()
        self.staging.putFile.assert_called_once()
        self.client.putFile.assert_called_once()
        cancel.assert_not_called()

    def test_unavailable_traceback_does_not_hide_upload_failure(self):
        self.staging.putFile.side_effect = TimeoutError("staging timed out")
        with mock.patch.object(sys, "stderr", io.StringIO()), self.assertRaisesRegex(TimeoutError, "staging timed out"):
            self.publish()
        self.client.putFile.assert_not_called()

    def test_slow_upload_diagnostics_identify_each_bucket_without_logging_credentials(self):
        self.env["CI_OBS_RUNNER"] = "AWS/us-west-2"
        with mock.patch("faulthandler.dump_traceback_later") as trace, mock.patch("builtins.print") as output:
            self.publish()
        self.assertEqual(trace.call_args_list, [mock.call(60), mock.call(60)])
        lines = [call.args[0] for call in output.call_args_list]
        self.assertIn("SHA256=", lines[0])
        self.assertEqual(lines[1], "OBS runner=AWS/us-west-2 staging_region=cn-southwest-2 nightly_region=cn-north-4")
        for start, bucket in ((2, "build-bucket"), (4, "test-bucket")):
            self.assertIn(f"Uploading obs://{bucket}/", lines[start])
            self.assertIn("15 bytes", lines[start])
            self.assertIn(f"Uploaded obs://{bucket}/", lines[start + 1])
        for key in ("STAGING_AK", "STAGING_SK", "NIGHTLY_AK", "NIGHTLY_SK"):
            self.assertNotIn(self.env[key], "\n".join(lines))


if __name__ == "__main__":
    unittest.main()
