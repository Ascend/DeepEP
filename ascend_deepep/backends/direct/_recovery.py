"""Recovery of frozen Global Clos buffers without a collective on the old SHMEM instance."""

from contextlib import contextmanager
import logging
import os
import secrets

# A fixed-size CPU vote avoids the extra size exchange in all_gather_object.
# An all-negative vote cannot match a valid EP rank and group size.
_VOTE_FIELDS = (
    "rank",
    "size",
    "generation",
    "recovery_id",
    "submitted_seq",
    "completed_seq",
    "order_digest",
    "capacity",
)


def _resolve_control_group(buffer, control_group):
    """Select a CPU vote group without probing it with an extra collective."""
    import torch.distributed as dist

    group = buffer.group if control_group is None else control_group
    backend = dist.get_backend(group)
    if backend not in ("gloo", "cpu:gloo"):
        if control_group is None:
            raise ValueError(f"resume() requires an explicit CPU control_group for a {backend} EP group")
        # An explicit group can route CPU tensors independently of its device backend.
        device_only = ("hccl", "nccl", "xccl")
        config = "" if backend in device_only else dist.get_backend_config(group)
        cpu_backend = next((item.removeprefix("cpu:") for item in config.split(",") if item.startswith("cpu:")), None)
        if not cpu_backend or cpu_backend in device_only:
            raise ValueError("control_group must support CPU int64 all_gather")
    if dist.get_world_size(group) != buffer.num_ranks:
        raise ValueError("recovery group size must match EP size")
    return group


def _recovery_decision(states, size):
    """Distinguish interrupted communication from an unsafe or unrelated vote."""
    if len(states) != size or not size:
        raise RuntimeError("incomplete recovery vote")
    identities = set()
    boundaries = set()
    capacity = 0
    incomplete = False
    for rank, state in enumerate(states):
        if not state or state["rank"] != rank or state["size"] != size:
            raise RuntimeError(f"unsafe recovery vote or invalid EP order at rank {rank}")
        generation, round_id = state["generation"], state["recovery_id"]
        submitted, completed, digest = state["submitted_seq"], state["completed_seq"], state["order_digest"]
        if generation <= 0 or round_id <= 0 or digest < 0 or not 0 <= completed <= submitted:
            raise RuntimeError(f"invalid recovery vote at rank {rank}")
        # A stop can split V2 ranks between first-dispatch consensus and caching.
        value = state["capacity"]
        if value < 0 or (capacity and value and value != capacity):
            raise RuntimeError(f"inconsistent capacity in recovery vote at rank {rank}")
        capacity = value or capacity
        identities.add((generation, round_id))
        boundaries.add((submitted, digest))
        incomplete |= submitted != completed
    # Never release anything until every vote identifies the same frozen Buffer.
    if len(identities) != 1:
        raise RuntimeError("recovery votes disagree on Buffer generation or recovery round")
    return incomplete or len(boundaries) != 1, capacity


def _gather(group, size, vote):
    import torch
    import torch.distributed as dist

    votes = torch.empty((size, vote.numel()), dtype=torch.int64, device="cpu")
    dist.all_gather(list(votes.unbind()), vote, group=group)
    return votes.tolist()


class _StageRejected(RuntimeError):
    """All ranks reported a result. A failed control collective gives no such assurance."""


@contextmanager
def _rebuild_stage(group, size, name):
    """Do not enter the next collective when another rank failed locally."""
    import torch

    error = None
    try:
        yield
    except Exception as exc:
        error = exc
    status = torch.tensor([int(error is None)], dtype=torch.int64, device="cpu")
    failed = [rank for rank, (ok,) in enumerate(_gather(group, size, status)) if ok != 1]
    if failed:
        raise _StageRejected(f"Buffer rebuild failed during {name} on EP ranks {failed}") from error


def _rebuild(buffer, group):
    from ascend_deepep._backend_lock import LOCK
    from .buffer import _share_shmem_uid, _use_comm_stream

    size = buffer.num_ranks
    with LOCK:
        # abort_local is reentrant under both lifecycle and bootstrap locks.
        # It leaves public operations closed until the final readiness vote.
        with _rebuild_stage(group, size, "local release"):
            buffer.abort_local()

        tracked = barrier_pending = False
        try:
            with _rebuild_stage(group, size, "local preparation"):
                recovery = Recovery(buffer)
                # Keep the runtime reachable if both huge-page allocation and rollback fail.
                native = buffer._native = buffer._runtime_factory(rebuild=True)
                rebuild_step = native._rebuild_step
                rebuild_step("prepare")

            # Creating a UID binds a socket on rank 0. Only reserve it after
            # every rank can enter SHMEM initialization.
            with _rebuild_stage(group, size, "SHMEM initialization"):
                if buffer._rebuild_with_uid:
                    rebuild_step("connect", _share_shmem_uid(buffer.group, None, buffer.rank, size))
                else:
                    rebuild_step("connect")

            for stage, name in (
                ("instance_submit", "instance barrier submission"),
                ("instance_wait", "instance barrier completion"),
                ("metadata", "metadata allocation"),
                ("control", "output control allocation"),
            ):
                # Even a failed submission may leave device work in flight.
                if stage == "instance_submit":
                    barrier_pending = True
                with _rebuild_stage(group, size, name):
                    rebuild_step(stage)
                if stage == "instance_wait":
                    barrier_pending = False

            with _rebuild_stage(group, size, "runtime setup"):
                rebuild_step("workspace")
                native._enable_fast_recovery(recovery.generation)
                tracked = True
                buffer._bind_runtime()
                token = object()
                prepare_barrier = buffer._prepare_rebuild_barrier
                if prepare_barrier is not None:
                    prepare_barrier()
            if prepare_barrier is not None:
                # Keep stream selection inside each vote. No rank may wait on
                # the new device barrier if a peer failed to submit it.
                with _rebuild_stage(group, size, "barrier submission"), _use_comm_stream(buffer._communication_stream):
                    rebuild_step("stream_submit")
                with _rebuild_stage(group, size, "barrier completion"), _use_comm_stream(buffer._communication_stream):
                    rebuild_step("stream_wait")
            if buffer._trace_enabled:
                with _rebuild_stage(group, size, "trace attachment"):
                    buffer._attach_runtime_trace()
        except Exception as error:
            # A missing vote can leave peers beyond the last known stage.
            # Keep uncommitted native resources for explicit, fenced abort.
            if tracked:
                buffer._native._freeze()
                buffer._release_local_references()
            elif buffer._native is not None and not barrier_pending and isinstance(error, _StageRejected):
                buffer.abort_local()
            raise

        # All readiness votes have succeeded. Publish locally without another vote.
        rebuild_step("commit")
        buffer._handle_token = token
        buffer._recovery = recovery
        buffer._locally_aborted = buffer._host_wait_aborted = False
        buffer._destroyed = False


class Recovery:
    def __init__(self, buffer):
        from .buffer import _bootstrap_all_gather

        self.pid = os.getpid()
        self.round = 0
        self.frozen = False
        self.refused = False
        self.wait_failed = False
        # Shared random incarnation, including for explicit bootstrap endpoints.
        nonce = secrets.randbits(62) + 1 if buffer.rank == 0 else None
        self.generation = _bootstrap_all_gather(buffer.group, None, buffer.num_ranks, nonce)[0]

    @classmethod
    def enable_at_construction(cls, buffer):
        from .buffer import _ORPHANED_NATIVE_RESOURCES, _bootstrap_all_gather

        native = buffer._native
        ready_vote_pending = False
        try:
            recovery = cls(buffer)
            error = None
            try:
                native._enable_fast_recovery(recovery.generation)
            except Exception as exc:
                error = str(exc) or type(exc).__name__
            ready_vote_pending = error is None
            failures = _bootstrap_all_gather(buffer.group, None, buffer.num_ranks, error)
            if not any(failures):
                return recovery
            ready_vote_pending = False
            raise RuntimeError(f"fast recovery initialization failed: {failures}")
        except BaseException as failure:
            buffer._destroyed = True
            if ready_vote_pending:
                # Peers may have received our success and entered the device barrier.
                # Keep their target alive and prevent collective teardown from GC.
                _ORPHANED_NATIVE_RESOURCES.append((native,))
                try:
                    native._freeze()
                except Exception:
                    logging.getLogger(__name__).exception("Failed to freeze retained Buffer during initialization")
                raise

            # No rank can pass the readiness check. Retry local rollback once.
            for attempt in range(2):
                try:
                    native.abort_local()
                    break
                except Exception as exc:
                    if attempt == 1:
                        _ORPHANED_NATIVE_RESOURCES.append((native,))
                        raise RuntimeError(f"{failure}. Local rollback failed: {exc}") from exc
            buffer._native = None
            raise

    def stop(self, buffer):
        # Called under the lifecycle lock, never the dispatch or bootstrap lock.
        if self.frozen:
            return
        buffer._host_wait_aborted = True
        self.frozen = True
        try:
            # Closes native ticket issuance and cancels mapped notify polling.
            buffer._native._freeze()
        except Exception:
            # Still interrupt the waiter, but never reuse an unconfirmed freeze.
            self.refused = True
            buffer._native.abort_host_wait()
            raise
        self.round += 1

    def _prepare_vote(self, buffer):
        from .buffer import _is_capturing

        if not self.frozen or self.pid != os.getpid() or _is_capturing():
            raise RuntimeError("read a frozen Buffer in the original process outside graph capture")
        generation, submitted, completed, digest = buffer._native._prepare_resume(self.generation)
        if generation != self.generation:
            raise RuntimeError("stale Buffer generation")
        capacity = buffer.num_max_tokens_per_rank or 0
        return (buffer.rank, buffer.num_ranks, generation, self.round, submitted, completed, digest, capacity)

    def resume(self, buffer, control_group=None):
        import torch

        if not self.frozen:
            # A missing stop callback vetoes reuse even if stopping now succeeds.
            self.refused = True
            try:
                self.stop(buffer)
            except Exception:
                logging.getLogger(__name__).exception("Failed to stop EP rank %s", buffer.rank)

        # Argument errors happen before any record read or vote. Once preparation
        # starts, only a successful commit can reopen the Buffer.
        group = _resolve_control_group(buffer, control_group)
        eligible = self.frozen and not self.refused
        self.refused = True
        size = buffer.num_ranks

        # Read and recheck the frozen record before voting. Even a failed
        # participant must join the same collective with a negative vote.
        vote = torch.full((len(_VOTE_FIELDS),), -1, dtype=torch.int64, device="cpu")
        slot = getattr(buffer, "_slot", None)
        idle = slot is None or slot.state.value == "free"
        if eligible and idle and (buffer._failed_event_tensors is None or self.wait_failed):
            try:
                vote = torch.tensor(self._prepare_vote(buffer), dtype=torch.int64, device="cpu")
            except Exception:
                logging.getLogger(__name__).exception("Failed to prepare recovery on EP rank %s", buffer.rank)

        votes = _gather(group, size, vote)
        rebuild, capacity = _recovery_decision([dict(zip(_VOTE_FIELDS, row)) for row in votes], size)
        if rebuild:
            _rebuild(buffer, group)
        else:
            buffer._native._commit_resume()
            buffer._handle_token = object()
            buffer._failed_event_tensors = None
            self.wait_failed = False
            buffer._host_wait_aborted = False
            self.frozen = self.refused = False
        # Only V2 uses zero for an unresolved capacity. V1's property is read-only.
        if capacity and buffer.num_max_tokens_per_rank == 0:
            buffer.num_max_tokens_per_rank = capacity
        logging.getLogger(__name__).info(
            "EP rank %s resumed with %s SHMEM instance", buffer.rank, "rebuilt" if rebuild else "existing"
        )
        return True
