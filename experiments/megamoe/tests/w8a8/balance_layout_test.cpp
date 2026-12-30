// Copyright (c) 2026, FlexBal contributors
#include <cassert>
#include <cstdint>
#include <initializer_list>
#include "kernels/mega_moe/common/mega_moe_balance_layout.hpp"

using namespace MegaMoeBalance;

static_assert(sizeof(WindowLayout) == 15 * sizeof(uint64_t));
static_assert(sizeof(KernelConfig) == 32);
static_assert(kReplicaDescriptorWords == 16 && sizeof(ReplicaDescriptor) == 16 * sizeof(int64_t));
static_assert(kForwardDescriptorWords == 10 && kReady == 4 && kStagedUdmaPull == 10 &&
              kSymW1 == 11 && kSymS2 == 14 && kForwardWeightSlotBase == 15);

int main()
{
    // W8A8 registers the weights separately. Its window contains no home
    // mirrors and must accommodate FP32 gradient output.
    for (uint32_t world : {2, 8, 16, 64, 128}) {
        for (uint32_t home : {1, 5, 32}) {
            for (uint32_t replicas : {0U, 1U, home}) {
                constexpr uint64_t h = 8192, f = 4096;
                const WindowLayout layout = WindowLayout::W8A8(world, h, f, home, replicas);
                const auto epoch = Align(uint64_t(world) * 64) + 256 * 64;
                const auto active = epoch + (replicas ? 64 : 0);
                const auto tile = active + (replicas ? Align((home + replicas) * 4, 64) : 0);
                constexpr auto tiles = 2 * f / 128 * (h / 256) + h / 128 * (f / 256);
                const auto inbox = replicas ? Align(tile + (home + replicas) * 64 * tiles) : epoch;
                const auto lists = inbox + Align(uint64_t(2) * replicas * 256 * 64);
                const auto stride = world > 8 ? Align(world * replicas * 4, 64) : 0;
                const auto control = lists + Align(256 * stride);
                assert(layout.epochOffset == epoch && layout.activeOffset == active && layout.tileReadyOffset == tile);
                assert(layout.inboxReadyOffset == inbox && layout.workerListsOffset == lists && layout.listStride == stride);
                assert(layout.controlBytes == control && layout.grad1Offset == control);
                assert(layout.grad2Offset == control + replicas * 2 * h * f * sizeof(float));
                assert(layout.totalBytes == control + replicas * 3 * h * f * sizeof(float));
            }
        }
    }
}
