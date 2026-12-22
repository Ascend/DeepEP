# Copyright (c) 2026, Lu Lu
from importlib import resources
import json
from pathlib import Path
import runpy
import tempfile
import unittest
from unittest import mock

RUNNER = Path(__file__).resolve().parents[1] / "run_direct.py"


class DirectTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.output = Path(tmp.name)
        (self.output / "_build_info.json").write_text('{"source_sha256": "test-build"}')
        self.report = self.output / "rank-1.json"

    def run_case(self, machine, check, actual_machine, transport):
        torch = mock.MagicMock()
        torch.testing.assert_close = mock.Mock()
        torch.tensor.return_value.item.return_value = 10  # HCCL sum of 1..4
        self.dist = torch.distributed
        self.dist.get_rank.return_value = 1
        self.dist.get_world_size.return_value = 4
        package = mock.Mock()
        self.create = package.ElasticBuffer
        self.buffer = self.create.return_value
        self.buffer.machine_type, self.buffer.transport = actual_machine, transport
        self.buffer.dispatch.side_effect = lambda x, **kw: (x, mock.Mock(), kw["topk_weights"], None, mock.Mock())
        self.buffer.combine.side_effect = lambda x, handle, **kw: (x, kw["topk_weights"], mock.Mock())
        modules = {"torch": torch, "torch.distributed": self.dist, "torch_npu": mock.Mock(), "deep_ep": package}
        argv = [str(RUNNER), "--machine-type", machine, "--check", check, "--tokens=32", "--output", str(self.output)]
        with (
            mock.patch.dict("sys.modules", modules),
            mock.patch.dict("os.environ", RANK="1", LOCAL_RANK="1", WORLD_SIZE="4", LOCAL_WORLD_SIZE="4"),
            mock.patch("sys.argv", argv),
            mock.patch.object(resources, "files", return_value=self.output),
        ):
            runpy.run_path(str(RUNNER), run_name="__main__")

    def test_direct_reports(self):
        for machine, transport, sms in (("mesh_pcie", "mte", 8), ("global_clos", "udma", 32)):
            for check in ("dispatch", "combine"):
                with self.subTest(machine=machine, check=check):
                    self.run_case(machine, check, machine, transport)
                    self.dist.init_process_group.assert_called_once_with("hccl", timeout=mock.ANY)
                    self.dist.all_reduce.assert_called_once()
                    self.dist.destroy_process_group.assert_called_once()
                    calls = [c.kwargs for c in self.create.call_args_list]
                    self.assertEqual([c["machine_type"] for c in calls], [machine] * 2)
                    self.assertEqual([c["use_fp8_dispatch"] for c in calls], [False, True])
                    self.assertEqual(self.buffer.destroy.call_count, 2)
                    combine_cases = 4 if check == "combine" else 0
                    for op, count in ((self.buffer.dispatch, 4), (self.buffer.combine, combine_cases)):
                        args = [c.kwargs for c in op.call_args_list]
                        self.assertEqual([c["num_sms"] for c in args], [sms] * count)
                        self.assertEqual([c["topk_weights"] is not None for c in args], [False, True] * (count // 2))
                    report = json.loads(self.report.read_text())
                    self.assertEqual(report["rank"], 1)
                    self.assertEqual(report["world_size"], 4)
                    self.assertEqual(report["tokens"], 32)
                    self.assertEqual(report["machine_type"], machine)
                    self.assertEqual(report["transport"], transport)
                    self.assertEqual(report["check"], check)
                    self.assertEqual(report["source_sha256"], "test-build")
                    self.assertEqual(report["checks"], 4)
                    self.assertIs(report["passed"], True)
                    self.report.unlink()

    def test_mismatched_backend_releases_buffer_without_publishing(self):
        for machine, transport in (("mesh_pcie", "udma"), ("global_clos", "mte")):
            with self.subTest(machine=machine, transport=transport):
                with self.assertRaisesRegex(RuntimeError, "Expected global_clos/udma"):
                    self.run_case("global_clos", "dispatch", machine, transport)
                self.buffer.dispatch.assert_not_called()
                self.buffer.destroy.assert_called_once()
                self.dist.destroy_process_group.assert_called_once()
                self.assertFalse(self.report.exists())
