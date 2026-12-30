#!/usr/bin/env bash
# Run on every allocated node with the same wheel, checkout, fixture and output directory.
set -euo pipefail
: "${NNODES:?set 4 for EP32 or 8 for EP64}" "${NODE_RANK:?set the node index}"
: "${MASTER_ADDR:?set the routable master address}" "${MASTER_PORT:?set a torchrun port}"
: "${SHMEM_PORT:?set the SHMEM port}" "${ROUTES:?set the EP-specific routes.npz path}"
: "${OUT:?set a fresh shared output directory}"
world=$((8 * NNODES))
if [[ $world != 32 && $world != 64 ]]; then echo "Expected 4 or 8 nodes" >&2; exit 2; fi
if (( NODE_RANK < 0 || NODE_RANK >= NNODES || MASTER_PORT == SHMEM_PORT || MASTER_PORT == SHMEM_PORT + 2 )); then
    echo "Invalid node index or overlapping rendezvous ports" >&2; exit 2
fi
tests=$(cd "$(dirname "$0")/../tests/bf16" && pwd)
export DEEPEP_SHMEM_ENDPOINT="tcp://${MASTER_ADDR}:${SHMEM_PORT}"
mkdir -p "$OUT/logs"
launch() {
    local label=$1
    shift
    torchrun --nnodes="$NNODES" --nproc-per-node=8 --node-rank="$NODE_RANK" \
        --master-addr="$MASTER_ADDR" --master-port="$MASTER_PORT" "$@" \
        2>&1 | tee "$OUT/logs/$label-node$NODE_RANK.log"
}

home=$((64 / world))
common=(--ranks-per-node 8 --expect-schedule 1 --save bf16 --probability-dtype bf16
        --seq 320 --topk 2 --home "$home" --replica-slots "$home" --gradient-return tile
        --fuse-shared-and-redispatch --clamp 10 --timeout 300)
launch smoke-tile "$tests/test_balanced_mega_moe.py" "${common[@]}"
launch smoke-proportional "$tests/test_balanced_mega_moe.py" "${common[@]}" --proportional

arms=(fixed-fused tile-fused C-fused)
launch gate "$tests/p1_ep8.py" --routes "$ROUTES" --out "$OUT/gate" --phase gate --arms B "${arms[@]}"
launch first "$tests/p1_ep8.py" --routes "$ROUTES" --out "$OUT/first" --phase performance --arms "${arms[@]}"
launch reverse "$tests/p1_ep8.py" --routes "$ROUTES" --out "$OUT/reverse" --phase performance \
    --arms C-fused tile-fused fixed-fused
if [[ $NODE_RANK == 0 ]]; then
    python3 "$tests/summarize_p1_large_ep.py" --ep "$world" --out "$OUT"
fi
