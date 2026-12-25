#pragma once

#include "kernel_operator.h"
#include "common/recovery.h"

namespace ascend_deepep {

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
