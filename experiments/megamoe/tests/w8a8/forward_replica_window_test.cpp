// Copyright (c) 2026, Lu Lu

#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>

#include "w8a8/flexbal/kernels/mega_moe/common/mega_moe_w8a8_replica_window.hpp"

using namespace MegaMoeBalance;

static void CheckWindow(uint32_t hidden, uint32_t ffn, uint32_t expert, ForwardReplicaLocal owners)
{
    ForwardReplicaWindow window{0};
    const bool local = expert - owners.first < owners.count;
    std::array<uint32_t, 2> issued{}, retired{};
    auto lookup = [=](uint32_t) { return static_cast<int32_t>(expert); };
    auto submit = [&](uint32_t slot, int32_t id, uint32_t matrix, uint32_t start, uint32_t end) {
        const uint32_t rows = matrix ? hidden : ffn;
        assert(slot == 0 && static_cast<uint32_t>(id) == expert);
        assert(issued[matrix] == start && start < end && end <= rows);
        assert(start % kForwardReplicaStripe == 0 && end % kForwardReplicaStripe == 0);
        if (!matrix && !start)
            assert(end == std::min(rows, (local ? 1U : 2U) * kForwardReplicaStripe));
        issued[matrix] = end;
    };
    auto retire = [&](uint32_t, int32_t, uint32_t matrix, uint32_t start, uint32_t end) {
        assert(retired[matrix] == start && start < end && end == issued[matrix]);
        retired[matrix] = end;
    };
    for (uint32_t wave = 0; wave < 3; ++wave) {
        for (bool before : {true, false})
            window.Advance(before, 0, 0, 1, ffn, hidden, lookup, submit, retire, owners);
    }
    for (bool before : {true, false})
        window.Advance(before, 1, 0, 1, ffn, hidden, lookup, submit, retire, owners);
    assert(window.slot == 1 && retired[0] == ffn && retired[1] == hidden);
}

int main()
{
    for (uint32_t world : {16U, 32U, 64U, 128U}) {
        for (uint32_t home : {1U, 4U, 6U, 8U, 12U, 32U}) {
            for (uint32_t rank = 0; rank < world; ++rank) {
                auto owners = ForwardReplicaOwners(true, world, rank, 8, home, 2 * home);
                assert(owners.first == rank / 8 * 8 * home && owners.count == 8 * home);
                for (uint32_t h : {3U, 8U, 20U, 27U})
                    for (uint32_t f : {1U, 6U, 9U, 17U})
                        for (uint32_t id : {owners.first, owners.first + owners.count - 1,
                                            (owners.first + owners.count) % (world * home)})
                            CheckWindow(h * kForwardReplicaStripe, f * kForwardReplicaStripe, id, owners);
            }
        }
    }
    assert(ForwardReplicaOwners(true, 8, 0, 8, 1, 2).count == 0);
    assert(ForwardReplicaOwners(false, 16, 0, 8, 2, 4).count == 0);
    assert(ForwardReplicaOwners(true, 16, 0, 8, 2, 2).count == 0);
}
