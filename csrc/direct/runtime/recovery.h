#pragma once

#include <atomic>
#include <cstdint>
#include <mutex>
#include <stdexcept>
#include <vector>

#include "common/recovery.h"

namespace ascend_deepep::runtime {

enum class RecoveryPhase : uint64_t { Notify = 1, CachedNotify, Dispatch, CombineNotify, Combine, Barrier };

// Same one-ordered-submitter contract as the symmetric workspace. Freeze
// competes only with ticket issuance, never waits on an ACL call or a poll.
// PrepareResume and Open require that the owner has joined all submitters.
class RecoveryProgress {
public:
    RecoveryProgress(int64_t generation, void* address) : generation_(generation), address_(address)
    {
        if (generation <= 0 || !address) throw std::invalid_argument("invalid recovery record");
    }

    RecoveryRecord Initial() const
    {
        return {generation_, ~generation_, 0, ~uint64_t{0}};
    }
    void* Address() const
    {
        return address_;
    }
    bool Frozen() const
    {
        return (state_.load(std::memory_order_acquire) & kClosed) != 0;
    }

    RecoveryTicket Issue(RecoveryPhase phase, uint64_t mode, uintptr_t stream)
    {
        // Only protect Host metadata. Never hold this lock across a launch,
        // a device wait or freeze. Calls still require one ordered submitter.
        std::lock_guard<std::mutex> guard(issue_mutex_);
        auto previous = state_.load(std::memory_order_acquire);
        if (previous == kClosed - 1) {
            throw std::runtime_error("DeepEP recovery sequence exhausted");
        }
        // The issue mutex excludes other submitters. Only Freeze can close
        // admission between the load and the increment.
        if ((previous & kClosed) || !state_.compare_exchange_strong(previous, previous + 1)) {
            throw std::runtime_error("[DEEPEP_NOTIFY_WAIT_ABORTED] communication frozen");
        }
        if (previous == 0) stream_ = stream;
        // An unsupported second stream leaves an unfillable gap.
        if (stream_ != stream) throw std::runtime_error("fast recovery requires one ordered communication stream");
        // Rank-invariant protocol history, including explicit barriers.
        digest_ = (digest_ ^ static_cast<uint64_t>(phase)) * kPrime;
        digest_ = (digest_ ^ mode) * kPrime;
        RecoveryTicket ticket{reinterpret_cast<uint64_t>(address_), previous + 1, generation_};
        return ticket;
    }

    void Freeze()
    {
        state_.fetch_or(kClosed, std::memory_order_acq_rel);
    }

    // Return gaps unchanged for the group vote. Only a complete record needs
    // a second device read, and both snapshots must describe the same boundary.
    template <typename ReadRecord>
    std::vector<int64_t> PrepareResume(int64_t generation, ReadRecord read_record) const
    {
        auto state = Snapshot(read_record());
        if (state[0] != generation) throw std::runtime_error("stale Buffer generation");
        const auto submitted = state[1];
        if (submitted != state[2]) return state;
        const auto check = Snapshot(read_record());
        if (check[0] != generation || check[1] != submitted || check[2] != submitted) {
            throw std::runtime_error("incomplete or stale DeepEP communication");
        }
        return state;
    }

    void Open()
    {
        state_.fetch_and(~kClosed, std::memory_order_release);
    }

private:
    std::vector<int64_t> Snapshot(const RecoveryRecord& record) const
    {
        const auto state = state_.load(std::memory_order_acquire);
        if (!(state & kClosed)) throw std::runtime_error("freeze the Buffer before reading recovery state");
        if (record.generation != generation_ || record.generation_check != ~generation_ ||
            record.completed_check != ~record.completed || record.completed >= kClosed) {
            throw std::runtime_error("invalid or stale DeepEP recovery record");
        }
        return {int64_t(generation_), int64_t(state & ~kClosed), int64_t(record.completed),
                int64_t(digest_ & ~kClosed)};
    }

    static constexpr uint64_t kClosed = uint64_t{1} << 63;
    static constexpr uint64_t kPrime = 1099511628211ULL;
    const uint64_t generation_;
    void* const address_;
    std::atomic<uint64_t> state_{0};
    std::mutex issue_mutex_;
    uintptr_t stream_ = 0;
    uint64_t digest_ = 14695981039346656037ULL;
};

}  // namespace ascend_deepep::runtime
