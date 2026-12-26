#!/usr/bin/env bash
# Full per-rank CPU Golden and fused vs. composed parity on one Ascend 950 node.
set -euo pipefail
tests=$(cd "$(dirname "$0")" && pwd)
out=${1:-benchmark-runs/latent/kimi-ep8-$(date +%Y%m%d-%H%M%S)}
mkdir -p "$out"
export DEEPEP_MEGAMOE_BACKEND=mte
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-8} OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-2}
export OMP_WAIT_POLICY=${OMP_WAIT_POLICY:-PASSIVE}
if [[ -z ${LATENT_GOLDEN_MX_DOT:-} ]]; then
    scratch=$(mktemp -d)
    trap 'rm -f "$scratch/mx_dot.so"; rmdir "$scratch"' EXIT
    "${CXX:-g++}" -std=c++17 -O3 -ffp-contract=off -fopenmp -shared -fPIC \
        "$tests/mx_dot.cpp" -o "$scratch/mx_dot.so"
    export LATENT_GOLDEN_MX_DOT="$scratch/mx_dot.so"
fi
common=(--kimi-widths --local-experts 72 --topk 16 --shared-experts 2
        --shared-intermediate 2048 --shared-weight-bits 8 --check-shared-fusion --diagnose)
failed=0
for mode in w4a4 w4a8; do
    for batch in 700 8192; do
        run="$out/${mode}_${batch}"
        mkdir "$run"
        if ! python -m torch.distributed.run --standalone --local-addr=127.0.0.1 --nproc-per-node=8 --max-restarts=0 \
            "$tests/verify_ep.py" "${common[@]}" --mode "$mode" --batch "$batch" \
            --output-dir "$run" 2>&1 | tee "$run/run.log"; then
            failed=1
        fi
    done
done
python "$tests/summarize_ep8.py" "$out" || failed=1
exit "$failed"
