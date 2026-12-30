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

    def run_case(self, machine, check, actual_machine, transport, source, *, fp8_source=None, tokens=32, hidden=7168):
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

        def create_buffer(*, use_fp8_dispatch, **kwargs):
            selected = fp8_source if use_fp8_dispatch and fp8_source is not None else source
            self.buffer.machine_selection = {"source": selected}
            return self.buffer

        self.create.side_effect = create_buffer
        self.buffer.dispatch.side_effect = lambda x, **kw: (x, mock.Mock(), kw["topk_weights"], None, mock.Mock())
        self.buffer.combine.side_effect = lambda x, handle, **kw: (x, kw["topk_weights"], mock.Mock())
        modules = {"torch": torch, "torch.distributed": self.dist, "torch_npu": mock.Mock(), "ascend_deepep": package}
        argv = [
            str(RUNNER),
            "--machine-type",
            machine,
            "--check",
            check,
            f"--tokens={tokens}",
            f"--hidden={hidden}",
            "--output",
            str(self.output),
        ]
        with (
            mock.patch.dict("sys.modules", modules),
            mock.patch.dict("os.environ", RANK="1", LOCAL_RANK="1", WORLD_SIZE="4", LOCAL_WORLD_SIZE="4"),
            mock.patch("sys.argv", argv),
            mock.patch.object(resources, "files", return_value=self.output),
        ):
            runpy.run_path(str(RUNNER), run_name="__main__")

    def test_direct_reports(self):
        for machine, requested, source, transport, sms in (
            ("mesh_pcie", "auto", "rootinfo", "mte", 8),
            ("mesh_pcie", "auto", "dcmi_board_rule", "mte", 8),
            ("global_clos", "global_clos", "explicit", "udma", 32),
        ):
            for check in ("dispatch", "combine"):
                with self.subTest(machine=machine, check=check, source=source):
                    self.run_case(machine, check, machine, transport, source)
                    self.dist.init_process_group.assert_called_once_with("hccl", timeout=mock.ANY)
                    self.dist.all_reduce.assert_called_once()
                    self.dist.destroy_process_group.assert_called_once()
                    calls = [c.kwargs for c in self.create.call_args_list]
                    self.assertEqual([c["machine_type"] for c in calls], [requested] * 2)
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
                    self.assertEqual(report["hidden"], 7168)
                    self.assertEqual(report["machine_type"], machine)
                    self.assertEqual(report["transport"], transport)
                    self.assertEqual(report["selection_source"], source)
                    self.assertEqual(report["check"], check)
                    self.assertEqual(report["source_sha256"], "test-build")
                    self.assertEqual(report["checks"], 4)
                    self.assertIs(report["passed"], True)
                    self.report.unlink()

    def test_global_clos_shapes_reach_both_buffers_and_reports(self):
        for tokens in (8192, 16384):
            for hidden in (2816, 6144, 7168):
                with self.subTest(tokens=tokens, hidden=hidden):
                    self.run_case(
                        "global_clos", "combine", "global_clos", "udma", "explicit", tokens=tokens, hidden=hidden
                    )
                    report = json.loads(self.report.read_text())
                    self.assertEqual((report["tokens"], report["hidden"]), (tokens, hidden))
                    self.assertEqual(self.create.call_count, 2)
                    for call in self.create.call_args_list:
                        self.assertEqual(call.kwargs["num_max_tokens_per_rank"], tokens)
                        self.assertEqual(call.kwargs["hidden"], hidden)
                        self.assertEqual(call.kwargs["num_topk"], 6)
                    for call in self.buffer.dispatch.call_args_list:
                        self.assertEqual(call.kwargs["num_experts"], 256)
                    self.report.unlink()

    def test_mismatched_backend_releases_buffer_without_publishing(self):
        for expected, machine, transport, source in (
            ("mesh_pcie", "global_clos", "mte", "rootinfo"),
            ("mesh_pcie", "mesh_pcie", "udma", "rootinfo"),
            ("global_clos", "mesh_pcie", "udma", "explicit"),
            ("global_clos", "global_clos", "mte", "explicit"),
        ):
            with self.subTest(expected=expected, machine=machine, transport=transport):
                with self.assertRaisesRegex(RuntimeError, f"Expected {expected}/"):
                    self.run_case(expected, "dispatch", machine, transport, source)
                self.buffer.dispatch.assert_not_called()
                self.buffer.destroy.assert_called_once()
                self.dist.destroy_process_group.assert_called_once()
                self.assertFalse(self.report.exists())

    def test_invalid_selection_source_rejected_for_each_dtype(self):
        for machine, transport, valid, invalid in (
            ("mesh_pcie", "mte", "rootinfo", "explicit"),
            ("global_clos", "udma", "explicit", "rootinfo"),
        ):
            for fp8 in (False, True):
                with self.subTest(machine=machine, fp8=fp8):
                    bf16_source, fp8_source = (valid, invalid) if fp8 else (invalid, valid)
                    with self.assertRaisesRegex(RuntimeError, "selection source"):
                        self.run_case(machine, "dispatch", machine, transport, bf16_source, fp8_source=fp8_source)
                    self.assertEqual(self.buffer.dispatch.call_count, 2 if fp8 else 0)
                    self.assertEqual(self.buffer.destroy.call_count, 2 if fp8 else 1)
                    self.dist.destroy_process_group.assert_called_once()
                    self.assertFalse(self.report.exists())
