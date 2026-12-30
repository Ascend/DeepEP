"""Run with torchrun --standalone --nproc-per-node=8 ll_warmup_smoke.py on one host."""

import argparse
import os
import socket

import torch
import torch.distributed as dist
import torch_npu  # noqa: F401

from deep_ep_experimental.megamoe import StoreGroup, fp4_fp4_mega_moe, fp8_fp4_mega_moe, transform_weights_for_mega_moe
from npu_cascade import build_batches, forward, load_config, raw_weights, standalone


def panels(config, mode, group):
    def pair(projection):
        weight, scale = projection
        return torch.from_numpy(weight).npu(), torch.from_numpy(scale).npu().view(torch.float8_e8m0fnu)

    routed, _ = raw_weights(config, group.rank(), mode, group.size())
    return transform_weights_for_mega_moe(*map(pair, routed), layout=mode + "_ll")


def check(group, mode):
    config = load_config("deepseek_v4_1", "32")
    config["model"].update(num_experts=16, hidden=1024, intermediate_hidden=512, num_topk=2, num_shared_experts=0)
    config["route_weight_before_quant"] = True
    batch = build_batches(group, config, "balanced")[32]
    good = panels(config, mode, group)
    # 384 and 512 have the same padded GMM1 height but different original dimensions.
    other = dict(config, model=dict(config["model"], intermediate_hidden=384))
    weights = panels(other, mode, group) if group.rank() == 1 else good
    fn = fp4_fp4_mega_moe if mode == "a4w4" else fp8_fp4_mega_moe
    view = standalone(dist.group.WORLD if dist.is_initialized() else group, config, mode)
    out = torch.empty((32, 1024), device="npu", dtype=torch.bfloat16)
    try:
        assert view.uses_ll
        view.prepare(32)
        bad_rank = group.rank() == 1
        for y, pair, limit, reason in (
            (out, weights, 10.0, "different hidden"),
            (out, good, 0.0 if bad_rank else 10.0, "activation_clamp"),
            (out.float() if bad_rank else out, good, 10.0, "y must be BF16"),
        ):
            try:
                fn(y, *pair, view, activation_clamp=limit)
            except ValueError as exc:
                assert "rank=1" in str(exc) and reason in str(exc), exc
            else:
                raise AssertionError(f"all ranks must reject invalid {reason}")
            assert view._agreed_ll is None
        stream = torch.npu.Stream()
        cold = torch.npu.NPUGraph()
        with torch.npu.graph(cold, stream=stream):
            out.zero_()
            try:
                fn(out, *good, view)
            except RuntimeError as exc:
                assert "before graph capture" in str(exc), exc
            else:
                raise AssertionError("capture must not initiate LL negotiation")
        del cold
        expected, result = forward(view, mode, batch, (good, {}), 10.0, preflight=False)
        assert result["passed"] and result["last_launched_ll"], result
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph, stream=stream):
            fn(out, *good, view, activation_clamp=10.0)
        for _ in range(3):
            out.fill_(float("nan"))
            graph.replay()
            torch.npu.synchronize()
            torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)
        del graph
        print(f"rank={group.rank()} {mode} LL rejection, retry, capture and replay passed", flush=True)
    finally:
        view.destroy()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hccl", action="store_true", help="Use a device process group for LL negotiation")
    args = parser.parse_args()
    torch.npu.set_device(int(os.environ["LOCAL_RANK"]))
    group = StoreGroup.from_env(timeout=90)
    try:
        if args.hccl:
            dist.init_process_group("hccl")
        if "DEEPEP_SHMEM_ENDPOINT" not in os.environ:
            with socket.socket() as sock:
                sock.bind(("127.0.0.1", 0))
                port = sock.getsockname()[1]
            port = group.all_gather(port, "port")[0]
            os.environ["DEEPEP_SHMEM_ENDPOINT"] = f"tcp://127.0.0.1:{port}"
        for mode in ("a8w4", "a4w4"):
            check(group, mode)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()
        group.close()
