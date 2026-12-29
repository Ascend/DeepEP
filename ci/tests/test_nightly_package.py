# Copyright (c) 2026, Lu Lu
import json
from pathlib import Path
import runpy
import tarfile
import tempfile
import unittest
from unittest import mock
import zipfile

validator = runpy.run_path(str(Path(__file__).resolve().parents[2] / "scripts/validate_package.py"))


class DatedPackageTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.source = self.root / "source"
        self.source.mkdir()
        self.version = self.source / "VERSION"
        self.version.write_text("0.1.0.dev5\n")

    def test_date_replaces_existing_dev_number_or_follows_release(self):
        version = validator["dated_version"]
        self.assertIsNone(version(self.source, None, None))
        self.assertIsNone(version(self.source, None, "3"))
        self.assertEqual(version(self.source, "20261224", None), "0.1.0.dev20261224")
        self.assertEqual(version(self.source, "20261224", "12"), "0.1.0.dev20261224")
        self.assertEqual(version(self.source, "20261224", None, "release"), "0.1.0.20261224")
        self.version.write_text("2.14.3.dev101\n")
        self.assertEqual(version(self.source, "20280229", None), "2.14.3.dev20280229")
        self.assertEqual(version(self.source, "20280229", "12", "release"), "2.14.3.20280229")
        self.version.write_text("10.20.30\n")
        self.assertEqual(version(self.source, "20280229", "1"), "10.20.30.dev20280229")
        self.assertEqual(version(self.source, "20280229", None, "release"), "10.20.30.20280229")
        self.version.write_text("0.1.0rc1")
        with self.assertRaisesRegex(ValueError, "VERSION"):
            version(self.source, "20261224", "1")

    def test_rejects_invalid_dated_build_arguments(self):
        version = validator["dated_version"]
        with self.assertRaisesRegex(ValueError, "wheel-date"):
            version(self.source, None, None, "release")
        with self.assertRaisesRegex(ValueError, "channel"):
            version(self.source, "20261224", None, "typo")
        for day in ("", "20260229", "2026121", "2026-12-24", "02061224", "２０２６１２２４"):
            with self.subTest(day=day), self.assertRaises(ValueError):
                version(self.source, day, "1")
        for number in ("", "0", "01", "-1", "+1", "1.0", "1a", "１２"):
            with self.subTest(number=number), self.assertRaises(ValueError):
                version(self.source, "20261224", number)

    def test_both_wheels_use_the_selected_channel_and_build_tag(self):
        main = validator["main"]
        for relative in ("build/stale", "ascend_deepep/jit/stale", "third-party/deep_jit/include/header.hpp"):
            path = self.source / relative
            path.parent.mkdir(parents=True)
            path.touch()
        for channel, tag in (
            ("nightly", None),
            ("nightly", "1"),
            ("nightly", "12"),
            ("release", None),
            ("release", "1"),
            ("release", "2"),
            (None, None),
        ):
            output = self.root / f"{channel}-{tag}"
            argv = ["validate_package.py", "--output", str(output)]
            if channel:
                argv += ["--wheel-date", "20261224", "--wheel-channel", channel]
            if channel == "release":
                argv += ["--source", str(self.source)]
            if tag:
                argv += ["--wheel-build-number", tag]
            options = [f"-C--build-option=--build-number={tag}"] if tag else []

            def run(command, cwd, env):
                if command[1:3] == ["-m", "build"]:
                    build_source = command[-1]
                    self.assertEqual(build_source != self.source, channel is not None)
                    self.assertEqual((build_source / "build/stale").exists(), channel is None)
                    self.assertEqual((build_source / "ascend_deepep/jit/stale").exists(), channel is None)
                    self.assertTrue((build_source / "third-party/deep_jit/include/header.hpp").is_file())
                    (output / "dist").mkdir()
                    (output / "dist/test.whl").touch()
                    with tarfile.open(output / "dist/test.tar.gz", "w:gz") as archive:
                        archive.add(build_source / "VERSION", arcname="test/VERSION")
                elif command[1:4] == ["-m", "pip", "wheel"]:
                    raise StopIteration
                else:
                    return
                self.assertEqual([arg for arg in command if "--build-number" in str(arg)], options)

            runner = mock.Mock(side_effect=run)
            inspect = mock.Mock(return_value={"dispatch_jit_enabled": False})
            with (
                self.subTest(channel=channel, tag=tag),
                mock.patch("sys.argv", argv),
                mock.patch("sys.platform", "linux"),
                mock.patch.dict("os.environ", DEEPEP_DISPATCH_JIT="OFF", DEEPEP_BUILD_MEGAMOE="OFF"),
                mock.patch.dict(
                    main.__globals__,
                    __file__=validator["__file__"]
                    if channel == "release"
                    else str(self.source / "scripts/validate_package.py"),
                    run=runner,
                    inspect_wheel=inspect,
                    venv=mock.Mock(),
                ),
                self.assertRaises(StopIteration),
            ):
                main()
            rebuild = runner.call_args.args[0]
            self.assertEqual(inspect.call_args.kwargs["source"], self.source)
            self.assertEqual([arg for arg in rebuild if "--build-number" in str(arg)], options)
            expected = {"nightly": "0.1.0.dev20261224", "release": "0.1.0.20261224", None: "0.1.0.dev5"}[channel]
            self.assertEqual((rebuild[-1] / "VERSION").read_text().strip(), expected)
            self.assertEqual(self.version.read_text(), "0.1.0.dev5\n")

    def test_renaming_a_wheel_does_not_change_its_version_or_build(self):
        version = "0.1.0.dev20261224"
        stem = f"ascend_deepep-{version}"
        for native, metadata, tag, build, expected in (
            ("0.1.0.dev5", version, "-12", "12", "12"),
            (version, "0.1.0.dev5", "-12", "12", "12"),
            (version, version, "-12", "1", "12"),
            (version, version, "", "1", None),
            (version, version, "-1", None, None),
            (version, version, "", None, "1"),
        ):
            path = self.root / f"{stem}{tag}-cp312-cp312-linux_x86_64.whl"
            with zipfile.ZipFile(path, "w") as archive:
                archive.writestr("ascend_deepep/_C.fake.so", b"")
                archive.writestr("licenses/deepseek-deepep.LICENSE", b"")
                archive.writestr("ascend_deepep/_build_info.json", json.dumps({"source_version": native}))
                archive.writestr(f"{stem}.dist-info/METADATA", f"Version: {metadata}\n")
                archive.writestr(f"{stem}.dist-info/WHEEL", f"Build: {build}\n" if build else "")
            with (
                self.subTest(native=native, metadata=metadata, tag=tag, build=build, expected=expected),
                self.assertRaisesRegex(RuntimeError, "Wheel filename"),
            ):
                validator["inspect_wheel"](path, version, expected)
