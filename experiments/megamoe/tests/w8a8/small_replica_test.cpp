// Copyright (c) 2026, FlexBal contributors
#include "../../csrc/kernels/mega_moe/common/moonep_small_replicas.hpp"
using namespace MegaMoeBalance;

static_assert(HomeRowBudget(32, 8, 3584, 1792, 4096, 8, 78080, true, false) == kHomeRows);
static_assert(HomeRowBudget(32, 8, 3584, 1792, 4096, 8, 32777, true, false) == (kHomeRows < 9 ? kHomeRows : 9));
static_assert(HomeRowBudget(32, 8, 3584, 1792, 4096, 8, 32768, true, false) == 0);
static_assert(HomeRowBudget(32, 8, 3584, 1792, 4096, 8, 78080, true, true) == 0);
static_assert(HomeRowBudget(32, 8, 3584, 1792, 4096, 8, 78080, false, false) == 0);
static_assert(HomeRowBudget(32, 8, 3584, 1536, 4096, 8, 78080, true, false) == 0);
static_assert(HomeRowBudget(8, 8, 3584, 1792, 4096, 8, 78080, true, false) == 0);
static_assert(!KeepAtHome(7, 0, 8, 256) && !KeepAtHome(2, 9, 0, 256));
static_assert(KeepAtHome(7, 8, 256, 256) && !KeepAtHome(7, 8, 257, 256));
static_assert(KeepAtHome(24, 15, 3, 3) && !KeepAtHome(24, 15, 3, 2));
int main() { return 0; }
