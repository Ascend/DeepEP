# Copyright (c) 2026, Lu Lu

"""Check the unified W8A8 pybind protocol without importing CANN."""

from pathlib import Path
import re
import shutil
import subprocess

import pytest


CSRC = Path(__file__).resolve().parents[2] / "csrc"


def _arguments(code, method):
    block = code.split(f'.def("{method}",', 1)[1].split(".def", 1)[0].split(";", 1)[0]
    return re.findall(r'py::arg\("(\w+)"\)', block)


@pytest.mark.parametrize("inference", [False, True])
def test_extension_protocol(inference):
    compiler = shutil.which("g++") or shutil.which("clang++")
    if not compiler:
        pytest.skip("A C++ preprocessor is required to check the selected pybind API")
    flags = [
        f"-DDEEPEP_MEGAMOE_BUILD_INFERENCE={int(inference)}",
        "-DDEEPEP_MEGAMOE_BUILD_W8A8_TRAIN=1",
        "-DDEEPEP_MEGAMOE_BUILD_BF16=0",
    ]
    source = (CSRC / "bindings.cpp").read_text(encoding="utf-8")
    body = re.sub(r"^#(?:pragma once|include .*?)$", "", source, flags=re.MULTILINE)
    code = subprocess.run(
        [compiler, "-E", "-P", "-x", "c++", *flags, "-"],
        input=body,
        text=True,
        stdout=subprocess.PIPE,
        check=True,
        timeout=30,
    ).stdout
    assert 'module.attr("api_protocol") = 18' in code
    assert ('.def("forward",' in code) == inference
    if inference:
        assert _arguments(code, "forward")[-5:] == [
            "soft_clamp",
            "shared_mx",
            "udma_stages",
            "shared_x",
            "shared_out",
        ]
    forward = (
        "x ids p w1 w2 s1 s2 out limit save_gate_up save_dispatched_x capture_timer fp32_topk "
        "inputs shared dispatch_bf16 udma_stages replica home planner planner_inputs proportional"
    )
    backward = (
        "dy packed_p dispatch scales maps offsets compressed weight_pairs limit capture_timer inputs "
        "shared recompute_shared source_replay token_pair dispatch_bf16 udma_stages "
        "transpose_weight_grad fp32_weight_grad weight_grad_out "
        "balance_map balance_offset balance_epoch replica home_weights flexbal_fast_path "
        "route_weights_from_maps token_pitch_rows"
    )
    assert _arguments(code, "training_forward") == forward.split()
    assert _arguments(code, "backward") == backward.split()
    assert 'py::arg("fp32_weight_grad") = true' in code
    assert 'py::arg("token_pitch_rows") = 0' in code
