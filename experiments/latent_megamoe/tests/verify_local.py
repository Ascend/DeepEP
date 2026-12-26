"""Verify local stages on one NPU without SHMEM. This does not check EP transfers."""

import os

import torch
import torch_npu  # noqa: F401
import torch.nn.functional as F

from deep_ep_experimental.latent_megamoe import api
from latent_golden import make_case, mx, project
from projection_utils import projection_pair


def compare(name, actual, expected, tolerance):
    metrics = mx.error_metrics(actual.cpu().float().numpy(), expected.cpu().float().numpy())
    print(name, metrics, flush=True)
    assert metrics["finite"] and metrics["relative_rmse"] <= tolerance


def main():
    torch.npu.set_device(int(os.environ.get("LOCAL_RANK", "0")))
    torch.manual_seed(218)
    h, d, bs = 7168, 3584, 5
    raw = make_case(0, bs, h, d)
    case = {k: torch.from_numpy(t).bfloat16() for k, t in raw.items() if t is not None and not isinstance(t, tuple)}
    x = case["x"]
    down = raw["routed_expert_down_proj"]
    expected = torch.from_numpy(project(x.float().numpy(), down))
    z = api._mx_linear(x.npu(), projection_pair(down))
    compare("down", z, expected, 0.008)
    shared = torch.randn_like(x)
    w, norm = raw["routed_expert_up_proj"], case["routed_expert_norm"]
    # Synthetic post-combine input isolates the norm, up projection and shared add.
    combined = torch.randn(bs, d).bfloat16()
    normalized = F.rms_norm(combined.float(), (d,), norm.float(), 1e-5).bfloat16()
    target = torch.from_numpy(project(normalized.float().numpy(), w)).bfloat16() + shared
    y = torch.empty_like(x.npu())
    api._project(y, combined.npu(), norm.npu(), 1e-5, projection_pair(w), shared.npu())
    compare("norm_up_add", y, target, 0.012)
    print("PASS local stages", flush=True)


if __name__ == "__main__":
    main()
