#!/usr/bin/env bash
set -euo pipefail
tests=$(cd "$(dirname "$0")" && pwd)
ep=${EP:-8}
case "$ep" in
    8) launcher=(--standalone --local-addr=127.0.0.1 --nnodes=1) ;;
    32)
        : "${NODE_RANK:?Set NODE_RANK to 0..3}" "${MASTER_ADDR:?Set the IP of node 0}"
        [[ $NODE_RANK =~ ^[0-3]$ ]] || exit 2
        launcher=(--nnodes=4 --node-rank="$NODE_RANK" --master-addr="$MASTER_ADDR" --master-port="${MASTER_PORT:-29500}")
        export DEEPEP_SHMEM_ENDPOINT="tcp://$MASTER_ADDR:${SHMEM_PORT:-29510}"
        ;;
    *) echo "EP must be 8 or 32" >&2; exit 2 ;;
esac
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-2}
command=(torchrun "${launcher[@]}" --nproc-per-node=8 "$tests/verify_prefill.py" --output-dir "${OUTPUT_DIR:-prefill_ep$ep}" "$@")
if [[ ${DRY_RUN:-0} == 1 ]]; then
    echo "SHMEM endpoint ${DEEPEP_SHMEM_ENDPOINT:-auto}"
    printf '%q ' "${command[@]}"
    echo
    exit 0
fi
exec "${command[@]}"
