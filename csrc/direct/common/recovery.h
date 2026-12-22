#pragma once

#include <cstdint>

namespace ascend_deepep {

// Issued by the host before a protocol phase. Zero address disables tracking.
struct RecoveryTicket {
    uint64_t address = 0;
    uint64_t sequence = 0;
    uint64_t generation = 0;
#ifdef DEEPEP_TEST_STOP_DEVICE
    uint64_t probe_address = 0;
    uint64_t stop_point = 0;
#endif
};

#ifdef DEEPEP_TEST_STOP_DEVICE
enum class StopPoint : uint64_t {
    NotifySync = 1, NotifyTail, DispatchQuiet, DispatchBeforeAck, DispatchTail, CombineQuiet, CombineTail,
    BarrierHold, BarrierPeer
};
#endif

// One aligned DMA transfer. A cleared or partially updated record is not proof
// of completion. The record lives outside the reusable symmetric workspace.
struct RecoveryRecord {
    uint64_t generation;
    uint64_t generation_check;
    uint64_t completed;
    uint64_t completed_check;
};
static_assert(sizeof(RecoveryRecord) == 32);

#if defined(__CCE_AICORE__) || defined(__CCE_KT_TEST__)
__aicore__
#endif
inline bool CanPublishRecovery(const RecoveryTicket& ticket, const RecoveryRecord& record)
{
    return ticket.generation == record.generation && record.generation_check == ~record.generation &&
           ticket.sequence == record.completed + 1 && record.completed_check == ~record.completed;
}

}  // namespace ascend_deepep
