"""Check all EP32 device search starts against an independent NumPy implementation."""

from pathlib import Path
import subprocess

import numpy as np

from experiments.megamoe.tests.w8a8 import owner_cost_reference as oc
from experiments.megamoe.tests.w8a8._compile import compile_harness

# Build the actual device algorithm as ordinary C++17, substituting only UB reads.
HARNESS = r"""
#include "moonep_owner_cost.hpp"
#include <cstdio>
struct Matrix {
    int a[8192];
    int GetValue(int i) {return a[i];}
};
int main() {
    using namespace MegaMoeBalance::OwnerCost;
    Matrix a;
    while (std::scanf("%d", &a.a[0]) == 1) {
        for(int i=1;i<8192;i++) if (std::scanf("%d", &a.a[i])!=1) return 2;
        for (int seed=0;seed<32;seed++) {
            Candidate c;
            auto key=Trial(a,seed,78080,c);
            std::printf("%lld",static_cast<long long>(key));
            if (key!=INT64_MAX)
                for(int i=0;i<c.count;i++) std::printf(" %d %d %d",c.expert[i],c.receiver[i],c.rows[i]);
            std::printf("\n");
        }
    }
}
"""


def test_owner_cost(tmp_path):
    tests = list(oc.cases())
    include = Path(__file__).resolve().parents[2] / "csrc/kernels/mega_moe/common"
    exe = compile_harness(tmp_path, "owner", HARNESS, include)
    payload = "\n".join(" ".join(map(str, a.T.ravel())) for _, a in tests)
    lines = iter(subprocess.check_output([str(exe)], input=payload, text=True, timeout=30).splitlines())
    for name, a in tests:
        counts = a.sum(1)
        base = oc.score(a)
        best = a
        best_score = base
        lo, hi = (int(np.min(a.sum(0))) - 32768, int(np.max(a.sum(0))) - 32768)
        for i in range(32):
            key, *flat = map(int, next(lines).split())
            ref = oc._trial(counts.tolist(), lo, hi, base[2], i)
            if ref is None or oc.score(ref) >= base:
                assert key == 2**63 - 1, (name, i, key)
                continue
            b = np.zeros_like(a)
            b[np.arange(256), np.arange(256) // 8] = counts
            for e, d, n in np.array(flat).reshape(-1, 3):
                b[e, d] += n
                b[e, e // 8] -= n
            np.testing.assert_array_equal(b, ref)
            assert np.all(b >= 0) and np.array_equal(counts, b.sum(1))
            assert np.max(b.sum(0)) <= hi + 32768 and np.min(b.sum(0)) >= lo + 32768
            assert ((b > 0) & (np.arange(256)[:, None] // 8 != np.arange(32))).sum(0).max() <= 8
            peak, cross, copies, waste = obj = oc.score(b)
            assert key == (((peak * 8193 + cross) * 8193 + copies) << 22) + waste
            if obj < best_score:
                best, best_score = b, obj
        np.testing.assert_array_equal(best, oc.owner_cost(a))
    assert next(lines, None) is None
