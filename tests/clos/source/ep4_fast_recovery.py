"""EP4 Global Clos recovery. See RECOVERY.md for the test build.

Use --smoke for a normal wheel. Full injection never terminates a device kernel.
"""

import argparse
from datetime import timedelta
import json
import os
from types import SimpleNamespace

import torch
import torch.distributed as dist
import torch_npu  # noqa: F401

from deep_ep import Buffer, ElasticBuffer
from deep_ep.errors import NotifyWaitAborted
import test_multi_buffer as checks


def ep4_case(api, ep, rank):
    cfg = SimpleNamespace(
        api=api,
        ep_size=4,
        hidden=2816,
        num_tokens=256,
        num_topk=8,
        experts_per_rank=32,
        num_aiv=8,
        num_channels=32 if api == "v2" else 8,
        dtype="bf16",
        seed=20261218,
        expert_alignment=1,
        expand=False,
        inject_error=False,
        allocate_on_comm_stream=False,
    )
    size = ElasticBuffer.get_buffer_size_hint(ep, cfg.num_tokens, cfg.hidden, cfg.num_topk, machine_type="global_clos")

    def create(**options):
        common = dict(machine_type="global_clos", explicitly_destroy=True, num_max_tokens_per_rank=cfg.num_tokens)
        if api == "v1":
            return Buffer(ep, num_nvl_bytes=size, **common, **options)
        return ElasticBuffer(ep, size, hidden=cfg.hidden, num_topk=cfg.num_topk, **common, **options)

    def check_pair(owner, delta):
        out = checks.dispatch(owner, cfg, rank, delta)
        checks.check_dispatch(out, cfg, rank, delta)
        checks.combine(owner, out, cfg, rank, delta)
        cached = checks.dispatch(owner, cfg, rank, delta, handle=out[3])
        checks.check_dispatch(cached, cfg, rank, delta, cached=True)
        return out

    return cfg, create, check_pair


def check_old_handle(buf, cfg, rank, handle):
    try:
        checks.dispatch(buf, cfg, rank, handle=handle)
    except ValueError as exc:
        expected = "current V1 handle" if cfg.api == "v1" else "different ElasticBuffer"
        if expected not in str(exc):
            raise
    else:
        raise AssertionError("pre-recovery handle was accepted")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="use completed boundaries and one missing stop callback")
    parser.add_argument("--api", choices=("v1", "v2"), default="v2")
    args = parser.parse_args()
    if int(os.environ["WORLD_SIZE"]) != 4 or int(os.environ["LOCAL_WORLD_SIZE"]) != 4:
        parser.error("use torchrun --standalone --nproc-per-node=4")
    os.environ["DEEPEP_CLOS_NOTIFY_HOST_POLL"] = "1"
    os.environ.pop("DEEPEP_TEST_CANCEL_NOTIFY", None)
    os.environ.pop("DEEPEP_TEST_DROP_DISPATCH_ACK", None)
    os.environ.pop("DEEPEP_TEST_FAIL_REBUILD_STREAM", None)
    rank = int(os.environ["RANK"])
    torch.npu.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("hccl")
    ep = dist.group.WORLD
    control = dist.new_group(list(range(4)), backend="gloo", timeout=timedelta(seconds=90))
    cfg, create, check_pair = ep4_case(args.api, ep, rank)

    def stop_and_inspect(owner, round_id, *, skip_stop=False):
        if not skip_stop:
            owner.abort_host_wait()
            if rank == 0:
                owner.abort_host_wait()  # A repeated stop on one rank must not advance the round.
        # The test never kills the device. In a real incident the framework
        # must separately prove quiescence, including remote accesses.
        torch.npu.synchronize()
        dist.barrier(group=control)
        if skip_stop:
            return None
        state = owner._get_recovery_state()
        assert state["recovery_id"] == round_id
        print(json.dumps(state, sort_keys=True), flush=True)
        return state

    def assert_closed(owner):
        if args.api == "v1":
            assert not owner.is_available()
        try:
            owner.barrier()
        except NotifyWaitAborted:
            return
        raise AssertionError("frozen Buffer admitted a barrier")

    buf = create(enable_fast_recovery=True, combine_notify=True)
    other = create()
    assert not other.enable_fast_recovery
    alias = buf
    native = buf._native
    address = native.get_workspace_ptr()
    previous = check_pair(buf, 0.0)[3]
    # V2 initialization includes its own barrier. Fresh, separate notify +
    # combine, and cached each account for two phases.
    expected = int(args.api == "v2") + 6
    generation = None
    for round_id in (1, 2):
        if not args.smoke:
            # Cancel on the first mapped count observation, before dispatch.
            # No payload launch may follow the exception.
            os.environ["DEEPEP_TEST_CANCEL_NOTIFY"] = "1"
            try:
                checks.dispatch(buf, cfg, rank, -2.0)
            except NotifyWaitAborted:
                expected += 1
            else:
                raise AssertionError("no mapped wait injection; check the test build and host polling")
            finally:
                os.environ.pop("DEEPEP_TEST_CANCEL_NOTIFY")
        state = stop_and_inspect(buf, round_id)
        assert state["submitted_seq"] == state["completed_seq"] == expected
        assert state["notify_host_pending"] == (not args.smoke)
        assert generation is None or state["generation"] == generation
        generation = state["generation"]
        assert_closed(buf)
        check_pair(other, 16.0)
        # HCCL EP groups require an explicit CPU group for recovery.
        if buf.resume(control_group=control) is not True:
            raise AssertionError("resume did not complete")
        # Test harness only. Wait for all workers to finish their local commit
        # before exercising communication on the recovered Buffer.
        dist.barrier(group=control)
        assert buf._native is native and native.get_workspace_ptr() == address
        if args.api == "v1":
            assert buf.is_available()
        check_old_handle(buf, cfg, rank, previous)
        previous = check_pair(buf, 2.0 * round_id)[3]
        expected += 6

    # The injection build suppresses rank 0's acknowledgement. A later
    # barrier must not fill the gap. In smoke mode rank 0 skips the stop
    # callback while all ranks have matching completed sequences.
    if not args.smoke and rank == 0:
        os.environ["DEEPEP_TEST_DROP_DISPATCH_ACK"] = "1"
    try:
        checks.dispatch(buf, cfg, rank, 8.0)
    finally:
        os.environ.pop("DEEPEP_TEST_DROP_DISPATCH_ACK", None)
    buf.barrier()
    state = stop_and_inspect(buf, 3, skip_stop=args.smoke and rank == 0)
    if args.smoke:
        try:
            buf.resume(control)
        except RuntimeError as exc:
            if "unsafe recovery vote" not in str(exc):
                raise
        else:
            raise AssertionError("missing stop was accepted")
        assert_closed(buf)
        frozen = buf._get_recovery_state()
        assert state is None or frozen == state
        assert frozen["submitted_seq"] == frozen["completed_seq"] == expected + 3
        assert frozen["generation"] == generation
        dist.barrier(group=control)
        buf.abort_local()
    else:
        assert state["submitted_seq"] == expected + 3 and state["generation"] == generation
        assert state["completed_seq"] == expected + (1 if rank == 0 else 3)
        if buf.resume(control) is not True:
            raise AssertionError("rebuild did not complete")
        dist.barrier(group=control)
        assert alias is buf and alias._native is not native
        if args.api == "v1":
            assert alias.is_available()
        assert alias._recovery.generation != generation and alias._native.get_workspace_ptr()
        try:
            alias._native._rebuild_step("commit")
        except RuntimeError as exc:
            if "no SHMEM rebuild in progress" not in str(exc):
                raise
        else:
            raise AssertionError("a second rebuild commit was accepted")
        check_old_handle(alias, cfg, rank, previous)
        check_pair(alias, 10.0)
        rebuilt = alias._native
        fresh_state = stop_and_inspect(alias, 1)
        assert fresh_state["submitted_seq"] == fresh_state["completed_seq"] == int(args.api == "v2") + 6
        if alias.resume(control) is not True or buf._native is not rebuilt:
            raise AssertionError("new runtime could not be reused")
        dist.barrier(group=control)
        check_pair(buf, 12.0)
        # A failure after SDK initialization must be reported by all peers
        # before any of them launches the new instance's device barrier.
        if rank == 0:
            os.environ["DEEPEP_TEST_DROP_DISPATCH_ACK"] = "1"
            os.environ["DEEPEP_TEST_FAIL_REBUILD_STREAM"] = "1"
        try:
            checks.dispatch(buf, cfg, rank, 14.0)
            state = stop_and_inspect(buf, 2)
            assert state["submitted_seq"] - state["completed_seq"] == int(rank == 0)
            try:
                buf.resume(control)
            except RuntimeError as exc:
                if "SHMEM initialization on EP ranks [0]" not in str(exc):
                    raise
            else:
                raise AssertionError("new instance admitted after rank 0 stream failure")
            assert buf._destroyed and buf._native is None
            if args.api == "v1":
                assert not buf.is_available()
        finally:
            os.environ.pop("DEEPEP_TEST_DROP_DISPATCH_ACK", None)
            os.environ.pop("DEEPEP_TEST_FAIL_REBUILD_STREAM", None)
    dist.barrier(group=control)
    check_pair(other, 32.0)
    other.destroy()
    dist.destroy_process_group(control)
    dist.destroy_process_group()
    print(f"PASS EP4 rank={rank} api={args.api} injected={not args.smoke}", flush=True)


if __name__ == "__main__":
    main()
