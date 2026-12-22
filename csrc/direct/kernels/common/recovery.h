#pragma once

#include "kernel_operator.h"
#include "common/recovery.h"
#ifdef DEEPEP_TEST_STOP_DEVICE
#include "common/types.h"
#include "kernels/common/kernel_trace.h"
#endif

namespace ascend_deepep {

#ifdef DEEPEP_TEST_STOP_DEVICE
// Only AIV 0, with 32 bytes of retired UB. Two independent, fully drained
// mapped Host writes distinguish an interrupted window from a late stop.
// No control-plane handshake on the device and no changes to the real ACK.
__aicore__ inline void TestStopWindow(const RecoveryTicket& ticket, StopPoint point,
                                      AscendC::LocalTensor<uint64_t> scratch)
{
    if (!ticket.probe_address || ticket.stop_point != static_cast<uint64_t>(point)) return;
    const uint64_t seq = ticket.sequence;
    const uint64_t tag = ticket.stop_point;
    // Drain the last local WQE/marker copy before the scalar scratch write.
    // This does not poll a CQ or wait for remote traffic.
    AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
    trace::PublishTraceTick(ticket.probe_address, scratch, tag, seq, ~tag, ~seq);
    const uint64_t start = AscendC::GetSystemCycle();
    while (static_cast<uint64_t>(AscendC::GetSystemCycle()) - start < 2 * kNpuSystemCyclesPerSecond) {
        // Bounded even if the controller dies or misses this window.
    }
    trace::PublishTraceTick(ticket.probe_address + 32, scratch, tag, seq, ~tag, ~seq);
}

// Rank 0 delays entry. The other ranks bracket the actual SHMEM sync.
// Reuse the barrier's existing 32-byte launch budget, just like trace::Begin.
__aicore__ inline void TestBarrierWindow(const RecoveryTicket& ticket, bool entering)
{
    using namespace AscendC;
    if (!ticket.probe_address || get_block_idx() != 0 || get_subblockid() != 0) return;
    const auto tag = ticket.stop_point;
    if (tag != static_cast<uint64_t>(StopPoint::BarrierPeer) &&
        (!entering || tag != static_cast<uint64_t>(StopPoint::BarrierHold))) return;
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> buffer;
    pipe.InitBuffer(buffer, 32);
    if (tag == static_cast<uint64_t>(StopPoint::BarrierHold)) {
        TestStopWindow(ticket, StopPoint::BarrierHold, buffer.Get<uint64_t>());
    } else {
        trace::PublishTraceTick(ticket.probe_address + (entering ? 0 : 32), buffer.Get<uint64_t>(),
                                tag, ticket.sequence, ~tag, ~ticket.sequence);
    }
    pipe.Destroy();
}
#endif

// Only AIV 0 writes. Call AFTER the existing all-AIV rendezvous that
// drains protocol updates, before reusing its now-idle UB scratch.
// Never fill a missing completion with a later phase's sequence number.
__aicore__ inline void PublishRecovery(RecoveryTicket ticket, AscendC::LocalTensor<uint64_t> scratch)
{
    using namespace AscendC;
    GlobalTensor<uint64_t> record;
    record.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(ticket.address), 4);
    record.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    SetFlag<HardEvent::S_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::S_MTE2>(EVENT_ID0);
    DataCopy(scratch, record, 4);
    SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
    const RecoveryRecord previous{scratch.GetValue(0), scratch.GetValue(1), scratch.GetValue(2), scratch.GetValue(3)};
    if (!CanPublishRecovery(ticket, previous)) return;
    scratch.SetValue(2, ticket.sequence);
    scratch.SetValue(3, ~ticket.sequence);
    SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
    DataCopy(record, scratch, 4);
    SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
}

// Barrier-only kernels have no workspace. The optional trace uses the
// same 32 bytes before and after this fully drained transfer.
__aicore__ inline void PublishBarrierRecovery(RecoveryTicket ticket)
{
    using namespace AscendC;
    if (!ticket.address || get_block_idx() != 0 || get_subblockid() != 0) return;
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> buffer;
    pipe.InitBuffer(buffer, 32);
    PublishRecovery(ticket, buffer.Get<uint64_t>());
    pipe.Destroy();
}

}  // namespace ascend_deepep
