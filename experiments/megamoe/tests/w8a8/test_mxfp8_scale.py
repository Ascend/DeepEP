# Copyright (c) 2026, Lu Lu

import numpy as np

from deep_ep_experimental.megamoe.reference import dequantize_input, quantize_input


def test_quant_block_scale_ceil_448_and_bf16_bit_equivalence():
    # Boundary checks: 448 = 1.75 * 2^8; values above 1.75 * 2^k advance scale by 1 exponent.
    for value, expected_e8m0 in ((224.0, 126), (225.0, 127), (448.0, 127), (480.0, 128), (0.0, 0)):
        codes, scale = quantize_input(np.full((1, 32), value, dtype=np.float32), scale_alg=1)
        assert int(scale[0, 0]) == expected_e8m0
        if value == 480.0:
            # With ceil scale = 2.0 (E8M0=128), 480/2 = 240 is exact in E4M3FN instead of saturating to 448.
            np.testing.assert_array_equal(dequantize_input(codes, scale), 480.0)

    # Exhaustively verify the device BF16 bit-level formula against ceil(log2(amax / 448))
    # across all 32,768 non-negative BF16 encodings (0x0000..0x7fff).
    bits = np.arange(0x8000, dtype=np.uint16)
    finite = bits < 0x7F80
    nonzero = bits != 0

    # Simulate the exact device uint16 instruction sequence.
    ceiled = ((bits.astype(np.uint32) + 0x001F) & 0x7F80).astype(np.uint16)
    clamped = np.where(ceiled <= 0x0400, np.uint16(0x0400), ceiled)
    shared_exp = (clamped - np.uint16(0x0400)).astype(np.uint16)
    device_e8m0 = np.where(finite, shared_exp >> 7, np.uint16(0x00FF))
    device_e8m0 = np.where(nonzero, device_e8m0, np.uint16(0)).astype(np.uint8)

    # Reference values using exact float64 decode of BF16 bit pattern.
    fp32_bits = (bits.astype(np.uint32) << 16).view(np.float32)
    finite_idx = np.nonzero(finite & nonzero)[0]
    vals = fp32_bits[finite_idx].astype(np.float64)
    expected_exp = np.maximum(np.ceil(np.log2(vals / 448.0)), -127.0).astype(np.int32) + 127
    np.testing.assert_array_equal(device_e8m0[finite_idx], expected_exp.astype(np.uint8))
    assert device_e8m0[0] == 0
    assert np.all(device_e8m0[~finite] == 0xFF)

    # Also verify reciprocal BF16 scale guarantees scaled |x| <= 448.0 (never overflows FP8 E4M3).
    recip_bf16 = np.where(shared_exp == 0x7F00, np.uint16(0x0040), (np.uint16(0x7F00) - shared_exp))
    recip_fp32 = (recip_bf16[finite_idx].astype(np.uint32) << 16).view(np.float32)
    assert np.all(fp32_bits[finite_idx] * recip_fp32 <= 448.0)
