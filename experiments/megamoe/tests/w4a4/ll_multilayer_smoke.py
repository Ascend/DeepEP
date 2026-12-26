"""A5 multi-layer LL test. Run with torchrun --standalone --nproc-per-node=2."""

import os

import torch
import torch_npu  # noqa: F401

from npu_cascade import build_batches, forward, load_config, prepare_weights, raw_weights, standalone
from deep_ep_experimental.megamoe import StoreGroup, fp4_fp4_mega_moe, fp8_fp4_mega_moe


def check(group, mode):
    config = load_config("deepseek_v4_1", "32")
    config["model"].update(num_experts=16, hidden=1024, intermediate_hidden=256, num_topk=6, num_shared_experts=1)
    config["route_weight_before_quant"] = True
    batch = build_batches(group, config, "balanced")[32]
    layers = [
        prepare_weights(raw_weights(dict(config, seed=seed), group.rank(), mode, group.size()), mode)
        for seed in (131, 177)
    ]
    fn = fp8_fp4_mega_moe if mode == "a8w4" else fp4_fp4_mega_moe
    view = standalone(group, config, mode)
    graphs = []
    try:
        expected = []
        for layer in layers:
            y, report = forward(view, mode, batch, layer, 10.0)
            assert report["passed"] and report["last_launched_ll"], report
            expected.append(y)
        del layer
        assert not torch.equal(*expected)
        outputs = [torch.empty_like(y, device="npu") for y in expected]
        stream = torch.npu.Stream()
        for i, (routed, shared) in enumerate(layers):
            graph = torch.npu.NPUGraph()
            with torch.npu.graph(graph, stream=stream):
                fn(outputs[i], *routed, view, activation_clamp=10.0, **shared)
            graphs.append(graph)
        torch.npu.synchronize()
        del graph, routed, shared, layers
        # Even if eager panels are dropped, existing graphs still own their
        # original addresses. No changes to inputs or weights are requested.
        view.invalidate_ll_weights()
        assert len(view._ll_graph_panels) == 2
        for i in (0, 1, 0, 1):
            outputs[i].fill_(float("nan"))
            graphs[i].replay()
            torch.npu.synchronize()
            torch.testing.assert_close(outputs[i].cpu(), expected[i], rtol=0, atol=0)
        print(f"rank={group.rank()} {mode} two LL graphs passed", flush=True)
    finally:
        graphs.clear()
        view.destroy()
    assert not view._ll_graph_panels


if __name__ == "__main__":
    torch.npu.set_device(int(os.environ["LOCAL_RANK"]))
    group = StoreGroup.from_env()
    try:
        for mode in ("a8w4", "a4w4"):
            check(group, mode)
    finally:
        group.close()
