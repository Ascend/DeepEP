# Copyright (c) 2026, Lu Lu
import base64
import hashlib
import json
from pathlib import Path
import runpy
import sys
import tempfile
import unittest
from unittest import mock

upload = runpy.run_path(str(Path(__file__).resolve().parents[1] / "publish_wheel.py"))["upload"]


class PublishWheelTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.wheel = self.root / "package/dist/ascend_deepep-0.1.0.dev5-cp312-cp312-linux_x86_64.whl"
        self.wheel.parent.mkdir(parents=True)
        self.wheel.write_bytes(b"validated wheel")
        self.wheel.with_suffix(".tar.gz").touch()
        report = {"status": "success", "wheel_sha256": hashlib.sha256(self.wheel.read_bytes()).hexdigest()}
        (self.root / "result.json").write_text(json.dumps(report))
        self.sdk = mock.Mock()
        self.client = self.sdk.ObsClient.return_value
        self.client.putFile.return_value.status = 200
        self.env = {
            "OBS_AK": "test-ak",
            "OBS_SK": "test-sk",
            "OBS_REGION": "cn-north-4",
            "OBS_DEST": "obs://test-bucket/ci/deepep/latest/",
        }

    def publish(self):
        with mock.patch.dict(sys.modules, obs=self.sdk, certifi=mock.Mock()), mock.patch.dict("os.environ", self.env):
            upload(self.root)

    def test_puts_only_the_verified_wheel_and_checks_tls(self):
        self.publish()
        args = self.sdk.ObsClient.call_args.kwargs
        self.assertEqual(args["server"], "https://obs.cn-north-4.myhuaweicloud.com")
        self.assertTrue(args["ssl_verify"])
        self.assertTrue(self.client.context.check_hostname)
        digest = hashlib.md5(self.wheel.read_bytes(), usedforsecurity=False).digest()
        self.sdk.PutObjectHeader.assert_called_once_with(md5=base64.b64encode(digest).decode("ascii"))
        self.client.putFile.assert_called_once_with(
            "test-bucket",
            "ci/deepep/latest/" + self.wheel.name,
            str(self.wheel),
            headers=self.sdk.PutObjectHeader.return_value,
        )
        self.client.close.assert_called_once()

    def test_rejects_bad_configuration_before_connecting(self):
        for key, value in (
            ("OBS_REGION", "other.example"),
            ("OBS_DEST", "https://other.example/"),
            ("OBS_DEST", "obs://bucket/../"),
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

    def test_upload_failures_are_not_treated_as_missing_credentials(self):
        self.client.putFile.return_value.status = 403
        with self.assertRaisesRegex(RuntimeError, "HTTP 403"):
            self.publish()
        self.client.close.assert_called_once()
        self.client.putFile.side_effect = TimeoutError()
        with self.assertRaises(TimeoutError):
            self.publish()


if __name__ == "__main__":
    unittest.main()
