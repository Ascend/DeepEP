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
        self.wheel = self.root / "package/dist/ascend_deepep-0.1.0.dev5-20261222-cp312-cp312-linux_x86_64.whl"
        self.wheel.parent.mkdir(parents=True)
        self.set_wheel(b"validated wheel")
        self.wheel.with_suffix(".tar.gz").touch()
        self.latest = "ci/deepep/latest/" + self.wheel.name
        self.dated = "ci/deepep/20261222/" + self.wheel.name
        self.objects = {}
        self.fail_key = None
        self.sdk = mock.Mock()
        self.staging = mock.Mock()
        self.client = mock.Mock()
        self.sdk.ObsClient.side_effect = lambda **kw: self.staging if kw["access_key_id"] == "stage-ak" else self.client
        self.staging.putFile.return_value.status = 200
        self.client.putFile.side_effect = self.put
        self.client.deleteObject.side_effect = self.delete
        self.client.deleteObject.return_value.status = 204
        self.client.listObjects.side_effect = self.list_objects
        self.env = {
            "STAGING_AK": "stage-ak",
            "STAGING_SK": "stage-sk",
            "STAGING_REGION": "cn-southwest-2",
            "STAGING_DEST": "obs://build-bucket/ci/build/",
            "NIGHTLY_AK": "test-ak",
            "NIGHTLY_SK": "test-sk",
            "NIGHTLY_REGION": "cn-north-4",
            "NIGHTLY_DEST": "obs://test-bucket/ci/deepep/latest/",
        }

    def set_wheel(self, data):
        self.wheel.write_bytes(data)
        report = {"status": "success", "wheel_sha256": hashlib.sha256(data).hexdigest()}
        (self.root / "result.json").write_text(json.dumps(report))

    def list_objects(self, bucket, prefix):
        items = [
            mock.Mock(key=key, etag='"' + hashlib.md5(data, usedforsecurity=False).hexdigest() + '"')
            for key, data in self.objects.items()
            if key.startswith(prefix)
        ]
        return mock.Mock(status=200, body=mock.Mock(is_truncated=False, contents=items))

    def put(self, bucket, key, path, headers):
        if key == self.fail_key:
            return mock.Mock(status=503)
        self.objects[key] = Path(path).read_bytes()
        return mock.Mock(status=200)

    def delete(self, bucket, key):
        response = self.client.deleteObject.return_value
        if response.status == 204:
            self.objects.pop(key, None)
        return response

    def publish(self):
        with (
            mock.patch.dict(sys.modules, obs=self.sdk, certifi=mock.Mock()),
            mock.patch.dict("os.environ", self.env),
        ):
            upload(self.root)

    def test_puts_only_the_verified_wheel_and_checks_tls(self):
        self.publish()
        args = self.sdk.ObsClient.call_args.kwargs
        self.assertEqual(args["server"], "https://obs.cn-north-4.myhuaweicloud.com")
        self.assertTrue(args["ssl_verify"])
        self.assertTrue(self.client.context.check_hostname)
        digest = hashlib.md5(self.wheel.read_bytes(), usedforsecurity=False).digest()
        self.staging.putFile.assert_called_once()
        self.client.deleteObject.assert_not_called()
        self.sdk.PutObjectHeader.assert_called_with(md5=base64.b64encode(digest).decode("ascii"))
        self.assertEqual(self.client.putFile.call_count, 2)
        self.client.putFile.assert_called_with(
            "test-bucket",
            "ci/deepep/latest/" + self.wheel.name,
            str(self.wheel),
            headers=self.sdk.PutObjectHeader.return_value,
        )
        self.client.close.assert_called_once()

    def test_new_build_date_keeps_previous_archive_and_replaces_latest(self):
        self.publish()
        self.assertEqual(self.objects, {self.dated: b"validated wheel", self.latest: b"validated wheel"})
        self.wheel = self.wheel.rename(self.wheel.with_name(self.wheel.name.replace("20261222", "20261223")))
        self.set_wheel(b"next wheel")
        self.publish()
        self.client.deleteObject.assert_called_once_with("test-bucket", self.latest)
        self.assertEqual(self.staging.putFile.call_args.args[1], "ci/build/" + self.wheel.name)
        self.assertEqual(
            self.objects,
            {
                self.dated: b"validated wheel",
                "ci/deepep/20261223/" + self.wheel.name: b"next wheel",
                "ci/deepep/latest/" + self.wheel.name: b"next wheel",
            },
        )

    def test_older_wheel_can_fill_missing_archive_without_replacing_latest(self):
        newer = self.latest.replace("20261222", "20261223")
        self.objects[newer] = b"newer"
        self.publish()
        self.staging.putFile.assert_called_once()
        self.client.putFile.assert_called_once()
        self.assertEqual(self.client.putFile.call_args.args[1], self.dated)
        self.client.deleteObject.assert_not_called()
        self.assertEqual(self.objects, {newer: b"newer", self.dated: b"validated wheel"})

    def test_replaying_leftover_latest_after_failed_cleanup_preserves_newer_wheel(self):
        self.publish()
        newer = self.latest.replace("20261222", "20261223")
        self.objects[newer] = b"newer"
        self.client.putFile.reset_mock()
        self.publish()
        self.client.putFile.assert_not_called()
        self.client.deleteObject.assert_not_called()
        self.assertEqual(self.objects[newer], b"newer")

        self.wheel = self.wheel.rename(self.wheel.with_name(Path(newer).name))
        self.set_wheel(b"newer")
        self.publish()
        self.client.deleteObject.assert_called_once_with("test-bucket", self.latest)
        self.assertEqual(self.objects[newer], b"newer")

    def test_unrelated_or_invalid_dates_do_not_block_latest(self):
        future = self.latest.replace("20261222", "20270101")
        nested = future.replace("/latest/", "/latest/other/")
        other = future.replace("ascend_deepep-", "other-")
        self.objects[nested] = self.objects[other] = b"unrelated"
        self.objects[self.latest.replace("20261222", "20261301")] = b"invalid date"
        self.publish()
        self.assertEqual(self.objects[self.latest], b"validated wheel")
        self.assertEqual(self.objects[nested], b"unrelated")
        self.assertEqual(self.objects[other], b"unrelated")

    def test_same_day_replacement_updates_only_today_and_latest(self):
        yesterday = self.dated.replace("20261222", "20261221")
        self.objects[yesterday] = b"older"
        self.publish()
        self.set_wheel(b"replacement")
        self.publish()
        self.assertEqual(self.objects[self.latest], b"replacement")
        self.assertEqual(self.objects[self.dated], b"replacement")
        self.assertEqual(self.objects[yesterday], b"older")

    def test_replaying_identical_wheel_refreshes_only_staging(self):
        self.publish()
        self.staging.putFile.reset_mock()
        self.client.putFile.reset_mock()
        self.publish()
        self.staging.putFile.assert_called_once()
        self.client.putFile.assert_not_called()
        self.client.deleteObject.assert_not_called()

    def test_empty_etag_reuploads_only_the_affected_release_copy(self):
        self.publish()

        def list_with_empty_etag(bucket, prefix):
            response = self.list_objects(bucket, prefix)
            for item in response.body.contents:
                if item.key == key:
                    item.etag = etag
            return response

        self.client.listObjects.side_effect = list_with_empty_etag
        for key in (self.dated, self.latest):
            for etag in (None, ""):
                with self.subTest(key=key, etag=etag):
                    self.client.putFile.reset_mock()
                    self.publish()
                    self.client.putFile.assert_called_once()
                    self.assertEqual(self.client.putFile.call_args.args[1], key)
                    self.client.deleteObject.assert_not_called()

    def test_replaying_previous_wheel_repairs_staging_after_failed_replacement(self):
        staged = {}

        def stage(bucket, key, path, headers):
            staged[key] = Path(path).read_bytes()
            return mock.Mock(status=200)

        self.staging.putFile.side_effect = stage
        self.publish()
        self.set_wheel(b"replacement")
        self.fail_key = self.dated
        with self.assertRaisesRegex(RuntimeError, "HTTP 503"):
            self.publish()
        self.assertEqual(staged, {"ci/build/" + self.wheel.name: b"replacement"})
        self.fail_key = None
        self.set_wheel(b"validated wheel")
        self.client.putFile.reset_mock()
        self.publish()
        self.assertEqual(staged, {"ci/build/" + self.wheel.name: b"validated wheel"})
        self.assertEqual(self.objects, {self.dated: b"validated wheel", self.latest: b"validated wheel"})
        self.client.putFile.assert_not_called()

    def test_staging_failure_on_replay_stops_before_cleanup(self):
        self.publish()
        old = self.latest.replace("20261222", "20261221")
        self.objects[old] = b"older"
        self.staging.putFile.return_value.status = 503
        self.client.putFile.reset_mock()
        with self.assertRaisesRegex(RuntimeError, "HTTP 503"):
            self.publish()
        self.client.putFile.assert_not_called()
        self.client.deleteObject.assert_not_called()
        self.assertIn(old, self.objects)

    def test_matching_latest_only_adds_missing_date_to_release(self):
        self.publish()
        del self.objects[self.dated]
        self.staging.putFile.reset_mock()
        self.client.putFile.reset_mock()
        self.publish()
        self.staging.putFile.assert_called_once()
        self.client.putFile.assert_called_once()
        self.assertEqual(self.client.putFile.call_args.args[1], self.dated)

    def test_failed_same_day_staging_keeps_both_copies(self):
        self.publish()
        self.set_wheel(b"second")
        self.publish()
        self.set_wheel(b"third")
        self.staging.putFile.return_value.status = 503
        self.client.putFile.reset_mock()
        with self.assertRaisesRegex(RuntimeError, "HTTP 503"):
            self.publish()
        self.client.putFile.assert_not_called()
        self.assertEqual(self.objects, {self.dated: b"second", self.latest: b"second"})

    def test_failed_dated_upload_preserves_latest(self):
        self.publish()
        self.set_wheel(b"replacement")
        self.fail_key = self.dated
        with self.assertRaisesRegex(RuntimeError, "HTTP 503"):
            self.publish()
        self.assertEqual(self.objects, {self.dated: b"validated wheel", self.latest: b"validated wheel"})
        self.client.deleteObject.assert_not_called()

    def test_failed_latest_retries_staging_and_latest_before_cleaning_up_old_name(self):
        old = "ci/deepep/latest/ascend_deepep-old.whl"
        self.objects[old] = b"validated wheel"
        self.fail_key = self.latest
        with self.assertRaisesRegex(RuntimeError, "HTTP 503"):
            self.publish()
        self.client.deleteObject.assert_not_called()
        self.assertEqual(self.objects, {old: b"validated wheel", self.dated: b"validated wheel"})
        self.fail_key = None
        self.staging.putFile.reset_mock()
        self.client.putFile.reset_mock()
        self.publish()
        self.staging.putFile.assert_called_once()
        self.client.putFile.assert_called_once()
        self.assertEqual(self.client.putFile.call_args.args[1], self.latest)
        self.client.deleteObject.assert_called_once_with("test-bucket", old)

    def test_retry_after_cleanup_failure_skips_release_uploads(self):
        old = "ci/deepep/latest/ascend_deepep-old.whl"
        self.objects[old] = b"old"
        self.objects["ci/deepep/latest/README"] = b"unrelated"
        self.objects["ci/deepep/latest/subdir/" + self.wheel.name] = b"other"
        self.client.deleteObject.return_value.status = 403
        with self.assertRaisesRegex(RuntimeError, "HTTP 403"):
            self.publish()
        self.client.deleteObject.assert_called_once_with("test-bucket", old)
        self.client.deleteObject.return_value.status = 204
        self.staging.putFile.reset_mock()
        self.client.putFile.reset_mock()
        self.client.deleteObject.reset_mock()
        self.publish()
        self.staging.putFile.assert_called_once()
        self.client.putFile.assert_not_called()
        self.client.deleteObject.assert_called_once_with("test-bucket", old)
        self.assertNotIn(old, self.objects)

    def test_failed_staging_does_not_publish(self):
        self.staging.putFile.return_value.status = 503
        with self.assertRaisesRegex(RuntimeError, "HTTP 503"):
            self.publish()
        self.client.putFile.assert_not_called()

    def test_incomplete_listing_blocks_publication(self):
        self.client.listObjects.side_effect = None
        self.client.listObjects.return_value = mock.Mock(status=200, body=mock.Mock(is_truncated=True))
        with self.assertRaisesRegex(RuntimeError, "Incomplete"):
            self.publish()
        self.staging.putFile.assert_not_called()
        self.client.putFile.assert_not_called()

    def test_rejects_bad_configuration_before_connecting(self):
        for key, value in (
            ("STAGING_REGION", "other.example"),
            ("NIGHTLY_DEST", "https://other.example/"),
            ("NIGHTLY_DEST", "obs://test-bucket/other/"),
            ("NIGHTLY_DEST", "obs://bucket/../"),
        ):
            with self.subTest(value=value), mock.patch.dict(self.env, {key: value}), self.assertRaises(ValueError):
                self.publish()
        self.sdk.ObsClient.assert_not_called()

    def test_sdk_retries_uploads_but_stops_at_the_first_redirect(self):
        self.client.putFile.side_effect = None
        self.client.putFile.return_value.status = 307
        with self.assertRaisesRegex(RuntimeError, "HTTP 307"):
            self.publish()
        options = self.sdk.ObsClient.call_args.kwargs
        self.assertEqual(options["max_retry_count"], 3)
        self.assertEqual(options["max_redirect_count"], 1)
        self.client.putFile.assert_called_once()
        self.client.close.assert_called_once()

    def test_rejects_missing_or_invalid_build_date_before_connecting(self):
        original = self.wheel
        for name in (
            original.name.replace("-20261222", ""),
            original.name.replace("20261222", "20260230"),
            original.name.replace("-20261222", "").replace(".whl", "-20261222.whl"),
        ):
            with self.subTest(name=name):
                renamed = original.rename(original.with_name(name))
                with self.assertRaises(ValueError):
                    self.publish()
                renamed.rename(original)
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

    def test_upload_failures_are_not_treated_as_missing_credentials(self):
        self.client.putFile.side_effect = None
        self.client.putFile.return_value.status = 403
        with self.assertRaisesRegex(RuntimeError, "HTTP 403"):
            self.publish()
        self.client.close.assert_called_once()
        self.client.putFile.side_effect = TimeoutError()
        with self.assertRaises(TimeoutError):
            self.publish()


if __name__ == "__main__":
    unittest.main()
