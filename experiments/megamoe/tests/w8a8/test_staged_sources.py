"""Guard the production W8A8 include trees and ABI-specific header selection."""

from pathlib import Path
import re


from experiments.megamoe.tests.w8a8._sources import read_source


CSRC = Path(__file__).resolve().parents[2] / "csrc"


def test_w8a8_include_trees(w8a8_includes):
    roots = w8a8_includes["flexbal"]
    assert not (CSRC / "w8a8").exists()
    for header in (
        "context_upload.hpp",
        "kernels/mega_moe/mega_moe_wave_a8w8.hpp",
        "kernels/mega_moe/stage/mega_moe_w8a8_schedule_backward.hpp",
        "kernels/mega_moe/stage/mega_moe_token_dispatch.hpp",
        "kernels/mega_moe/stage/mega_moe_w8a8_dispatch_backward.hpp",
        "kernels/mega_moe/common/mega_moe_balance_layout.hpp",
        "kernels/mega_moe/common/mega_moe_workspace.hpp",
        "kernels/mega_moe/common/mega_moe_shared_bf16_args.hpp",
        "kernels/mega_moe/common/mega_moe_peer_rows.hpp",
    ):
        assert next(d / header for d in roots if (d / header).is_file()) == CSRC / header


def test_single_source_planner():
    for name in (
        "balance.cpp",
        "balance.hpp",
        "kernels/mega_moe/mega_moe_balance.cpp",
        "kernels/mega_moe/moonep_rank.cpp",
        "kernels/mega_moe/common/mega_moe_balance_layout.hpp",
        "kernels/mega_moe/common/moonep_placement_v4.hpp",
        "kernels/mega_moe/common/moonep_rank_layout.hpp",
    ):
        assert (CSRC / name).is_file()
        assert not (CSRC / "w8a8").exists()


def test_no_cross_abi_shadowing(w8a8_includes):
    roots = w8a8_includes["flexbal"]
    pending = [
        CSRC / path
        for path in (
            "forward_w8a8.cpp",
            "backward_w8a8.cpp",
            "plan_w8a8.cpp",
            "balance.cpp",
            "kernels/mega_moe/mega_moe_w8a8_forward.cpp",
            "kernels/mega_moe/mega_moe_w8a8_backward.cpp",
            "kernels/mega_moe/mega_moe_balance.cpp",
            "kernels/mega_moe/moonep_rank.cpp",
        )
    ]
    visited = set()
    while pending:
        source = pending.pop()
        if source in visited:
            continue
        visited.add(source)
        text = read_source(source)
        for delimiter, name in re.findall(r'^\s*#\s*include\s*(["<])([^">]+)', text, re.M):
            paths = [source.parent, *roots] if delimiter == '"' else roots
            match = next(((d / name).resolve() for d in paths if (d / name).is_file()), None)
            if match is None or CSRC not in match.parents:
                continue
            pending.append(match)
    assert CSRC / "kernels/mega_moe/mega_moe_wave_a8w8.hpp" in visited
    assert CSRC / "kernels/mega_moe/common/mega_moe_workspace.hpp" in visited
