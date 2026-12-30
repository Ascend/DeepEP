import hashlib
import pickle
import time
from contextlib import ExitStack, contextmanager
from unittest.mock import patch

import torch
import torch.distributed as dist
import torch.distributed.distributed_c10d as c10d


def typed_rows(group, x):
    shards = [torch.empty_like(x) for _ in range(group.size())]
    dist.all_gather(shards, x, group=group)
    return shards


def typed_agreement(group, stage, error, signature=None):
    # Diagnostic for successful fixed-shape inputs. Exchange real agreement data every call.
    digest = hashlib.sha256(pickle.dumps((stage, signature), protocol=4)).digest()
    a = torch.tensor([int(error is not None), *digest], dtype=torch.uint8)
    results = typed_rows(group, a)
    if any(v[0].item() or not torch.equal(v, a) for v in results):
        raise ValueError((stage, error))


def typed_counts(group, counts, _stage):
    return torch.stack(typed_rows(group, torch.tensor(counts, dtype=torch.int32))).numpy()


@contextmanager
def control_protocol(mode):
    import deep_ep_experimental.megamoe.balancing as bal
    import deep_ep_experimental.megamoe._balanced_autograd as ag

    with ExitStack() as st:
        if mode in ("typed_plan", "typed_all"):
            check = bal.collective_check

            def choose(group, stage, *a, **kw):
                fn = typed_agreement if mode == "typed_all" or stage in ("balanced routes", "balanced plan") else check
                return fn(group, stage, *a, **kw)

            st.enter_context(patch.object(bal, "collective_check", choose))
            st.enter_context(patch.object(bal, "_gather", typed_counts))
            if mode == "typed_all":
                st.enter_context(patch.object(ag, "collective_check", typed_agreement))
        yield


def controls(buf, step, leaves, report):
    names = ["live", "typed_plan", "typed_all"]

    def call(mode):
        with control_protocol(mode):
            return step(wall=True)

    reference = None
    for mode in names:
        y, _ = call(mode)
        vals = [t.detach().cpu() for t in (y, *(v.grad for v in leaves))]
        if reference is None:
            reference = vals
        assert all(torch.equal(a, b) for a, b in zip(vals, reference)), mode
    for i in range(12):
        order = names[i % 3 :] + names[: i % 3]
        if i % 6 >= 3:
            order = order[::-1]
        for mode in order:
            _, wall = call(mode)
            report.setdefault("samples", []).append(dict(block=i, mode=mode, wall=wall))
    # Inspect actual length and payload collective, CPU packing and unpacking.
    stages = ["call", "routes", "counts", "digest", "preparation", "execution buffers", "backward"]
    original_obj = dist.all_gather_object
    ag_tensor = c10d.all_gather
    pack = c10d._object_to_tensor
    unpack = c10d._tensor_to_object
    for sample in range(8):
        objects = []

        def obj(*args, **kw):
            row = {"rounds": [], "pack": 0.0, "unpack": 0.0}
            objects.append(row)
            start = time.perf_counter_ns()
            result = original_obj(*args, **kw)
            row["total"] = (time.perf_counter_ns() - start) / 1e6
            return result

        def collective(shards, x, *args, **kw):
            start = time.perf_counter_ns()
            ret = ag_tensor(shards, x, *args, **kw)
            objects[-1]["rounds"].append([x.numel() * x.element_size(), (time.perf_counter_ns() - start) / 1e6])
            return ret

        def measured(fn, k):
            def call(*args, **kw):
                start = time.perf_counter_ns()
                result = fn(*args, **kw)
                objects[-1][k] += (time.perf_counter_ns() - start) / 1e6
                return result

            return call

        with (
            patch.object(dist, "all_gather_object", obj),
            patch.object(c10d, "all_gather", collective),
            patch.object(c10d, "_object_to_tensor", measured(pack, "pack")),
            patch.object(c10d, "_tensor_to_object", measured(unpack, "unpack")),
        ):
            step(wall=True)
        assert len(objects) == len(stages) and all(len(x["rounds"]) == 2 for x in objects)
        report.setdefault("object_collectives", []).append(dict(zip(stages, objects)))
