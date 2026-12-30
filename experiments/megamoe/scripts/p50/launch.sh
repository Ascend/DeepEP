#!/usr/bin/env bash
set -eo pipefail
umask 0002
source /usr/local/Ascend/ascend-toolkit/set_env.sh
kind=$1
action=$2
export PYTHONPATH="/job/installed/$kind:${PYTHONPATH:-}"
export LD_LIBRARY_PATH="/job/installed/$kind/ascend_deepep/.libs:/usr/local/Ascend/driver/lib64:/usr/local/Ascend/driver/lib64/driver:${LD_LIBRARY_PATH:-}"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export XDG_CACHE_HOME=/tmp/runtime-cache PYTHONWARNINGS=ignore::SyntaxWarning
export SHMEM_LOG_LEVEL=ERROR SHMEM_LOG_TO_STDOUT=1 HCCL_CONNECT_TIMEOUT=300 SHMEM_UDMA_CONNECT_TIMEOUT_MS=300000
export TORCH_GLOO_LAZY_INIT=1
unset HCCL_SOCKET_IFNAME DEEPEP_MEGAMOE_LAUNCH_BARRIER
unset DEEPEP_MEGAMOE_FLEXBAL_DISABLE

cd /runbench
# A/B checks must exercise the wheel defaults, even when a legacy launcher
# exports a complete set of per-stage switches.
if grep -Eq '"train_policy":|"automatic_transport":[[:space:]]*true' source_lock.json; then
    for key in ${!DEEPEP_MEGAMOE_FLEXBAL_BWD_@} ${!DEEPEP_MEGAMOE_FLEXBAL_FWD_@}; do
        unset "$key"
    done
    export DEEPEP_MEGAMOE_LAUNCH_BARRIER=0
    export DEEPEP_MEGAMOE_W8A8_UDMA_SCHEDULE=1 DEEPEP_MEGAMOE_W8A8_UDMA_TUNING=1
fi
if [[ $action == probe ]]; then
    test ! -e /dev/davinci_manager
    test -w /out
    cd /job && sha256sum -c --quiet "wheels/$kind/SHA256SUMS"
    cd /runbench
    exec python -B worker.py "$kind" probe
fi
if [[ $action == verify ]]; then
    test ! -e /dev/davinci_manager
    exec python -B verify.py "$kind"
fi
if [[ $action == render ]]; then
    test ! -e /dev/davinci_manager
    export PYTHONPATH="$PYTHONPATH:/job/source-$kind"
    exec python -B render.py /results/timer/raw /results/timer
fi

test "$action" = run
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export ASCEND_PROCESS_LOG_PATH="/out/ascend_node_$NODE_RANK"
work="/out/work_node_$NODE_RANK"
mkdir -p "$ASCEND_PROCESS_LOG_PATH" "$work"
cd "$work"
test -w . && test -w /out
export TORCH_DEVICE_BACKEND_AUTOLOAD=0
export DEEPEP_SHMEM_ENDPOINT="tcp://$MASTER_ADDR:$((MASTER_PORT+1))"
exec python -B -m torch.distributed.run --nnodes=4 --nproc-per-node=8 --node-rank="$NODE_RANK" \
    --master-addr="$MASTER_ADDR" --master-port="$MASTER_PORT" --rdzv-conf timeout=300 --max-restarts=0 \
    /runbench/worker.py "$kind" run
