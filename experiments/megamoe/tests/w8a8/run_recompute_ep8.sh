#!/usr/bin/env bash
# Opt-in precision checks on one host with eight NPUs and the matching W8A8 wheel.
# Usage: bash experiments/megamoe/tests/w8a8/run_recompute_ep8.sh RESULTS_DIR [short|reverse|both]
# run_training.py checks all eight outputs per rank, including all four raw FP32 dW tensors.
set -euo pipefail

if (( $# < 1 || $# > 2 )) || [[ -z ${1:-} || ! ${2:-both} =~ ^(short|reverse|both)$ ]]; then
    echo "Usage: bash $0 RESULTS_DIR [short|reverse|both]" >&2
    exit 2
fi

out=$1
case_name=${2:-both}
runner="$(dirname "${BASH_SOURCE[0]}")/run_training.py"
common=(
    --seed 20260825 --routing-mode random --hidden 3584 --topk 8 --expert-per-rank 8
    --shared-expert fused --shared-backward fused --shared-precision mxfp8
    --save-gmm1-output none --shared-gmm1-save-type none --no-save-dispatched-x
    --swiglu-limit 0.0625 --weight-quant 2d --weight-grad-dtype fp32 --skip performance
)

if [[ $case_name != reverse ]]; then
    # Few dHp tiles leave most AIV0 lanes free to start X requantization.
    # They must wait for the X replay producers even when they have no dHp tile.
    torchrun --standalone --nproc-per-node=8 "$runner" "${common[@]}" \
        --seq 256 --ffn 256 --topk-weight-dtype bf16 --output "$out/short"
fi

if [[ $case_name != short ]]; then
    # Backward runs in order 2, 1, 0. Batch 2 scales X by 32, producing sparse
    # dUp groups at the E8M0 scale floor. Compare dW1 without a BF16 round trip.
    torchrun --standalone --nproc-per-node=8 "$runner" "${common[@]}" \
        --seq 512 --ffn 1792 --topk-weight-dtype fp32 --topk-weight-values full \
        --reverse-check --output "$out/reverse"
fi
