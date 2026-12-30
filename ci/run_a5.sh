#!/usr/bin/env bash
# Copyright (c) 2026, Lu Lu
set -euo pipefail

# Host configuration in the runner account's home directory.
config="${HOME:?Runner HOME is not set}/deepep-ci/runner.env"
if [[ ! -f "$config" ]]; then
    echo "Missing $config; follow docs/ci.md" >&2
    exit 1
fi
source "$config"
pr_shmem_root="${DEEPEP_CI_PR_SHMEM_ROOT:-}"
SHMEM_ROOT="${pr_shmem_root:-${SHMEM_ROOT:-}}"
# A custom runner.env can load the image SDK. Select the daily build last.
if [[ "${DEEPEP_CI_DAILY_CANN:-false}" == true ]]; then
    daily_root=$(realpath -e -- "${DEEPEP_CI_DAILY_ROOT:?Daily CANN requires the job container}")
    daily_env="$daily_root/cann/set_env.sh"
    if [[ ! -f "$daily_env" ]]; then
        daily_env="$daily_root/ascend-toolkit/set_env.sh"
    fi
    set +u
    source "$daily_env"
    set -u
    for path in "${ASCEND_HOME_PATH:?}" "${ASCEND_OPP_PATH:?}" "$ASCEND_HOME_PATH/tools/bisheng_compiler/bin/bisheng"; do
        if [[ "$(realpath -e "$path")" != "$daily_root/"* ]]; then
            echo "Daily CANN path missing or outside $daily_root: $path" >&2
            exit 1
        fi
    done
    echo "Daily CANN: $ASCEND_HOME_PATH"
fi
: "${DEEPEP_CI_DEVICES:?Set the reserved device IDs in runner.env}"
: "${DEEPEP_CI_MASTER_PORT:?Set a reserved master port in runner.env}"
: "${DEEPEP_CI_SHMEM_PORT:?Set a reserved SHMEM port in runner.env}"
: "${SHMEM_ROOT:?Set the destination for the CI-built SHMEM SDK}"
: "${ASCEND_HOME_PATH:?Source the CANN set_env.sh in runner.env}"
: "${DEEPEP_CI_LOCK:?Set one shared absolute machine lock path}"
export DEEPEP_CI_DEVICES DEEPEP_CI_MASTER_PORT DEEPEP_CI_SHMEM_PORT SHMEM_ROOT ASCEND_HOME_PATH
export DEEPEP_NPU_ARCH=Ascend950
export DEEPEP_MEGAMOE_TIMER=OFF DEEPEP_BUILD_EP_GMM_FUSED=OFF
unset PYTHONPATH PYTHONOPTIMIZE
command -v flock >/dev/null
command -v g++ >/dev/null

# All DeepEP runners on this host must use the same lock. The administrator
# reserves the corresponding devices and ports from non-CI workloads too.
exec 9>"$DEEPEP_CI_LOCK"
flock --exclusive --timeout 600 9
runner_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ci_python="${DEEPEP_CI_PYTHON:-python3}"

publish_shmem_sdk() (
    local_stage=$(mktemp -d -- "$(dirname -- "$SHMEM_ROOT")/.shmem-sdk.XXXXXXXX")
    trap '
        if [[ -e "$local_stage/previous" || -L "$local_stage/previous" ]] &&
           [[ ! -e "$SHMEM_ROOT" && ! -L "$SHMEM_ROOT" ]]; then
            mv -T -- "$local_stage/previous" "$SHMEM_ROOT" || exit 1
        fi
        rm -rf -- "$local_stage"
    ' EXIT
    cp -a -- "$runner_root/third-party/shmem/install/shmem/." "$local_stage/sdk"
    "$ci_python" "$runner_root/scripts/record_shmem_sdk.py" --sdk "$local_stage/sdk" --check

    if [[ -f "$SHMEM_ROOT/deepep-sdk.json" ]]; then
        mv -T -- "$SHMEM_ROOT" "$local_stage/previous"
    elif [[ -e "$SHMEM_ROOT" || -L "$SHMEM_ROOT" ]]; then
        if ! rmdir -- "$SHMEM_ROOT"; then
            printf 'SHMEM_ROOT contains an unrecognized installation: %s\n' "$SHMEM_ROOT" >&2
            exit 1
        fi
    fi
    mv -T -- "$local_stage/sdk" "$SHMEM_ROOT"
)

source_pin=$(env -u LD_LIBRARY_PATH -u LD_PRELOAD git -C "$1" rev-parse --verify HEAD:third-party/shmem)
reference_pin=
if [[ -z "$pr_shmem_root" ]]; then
    reference_ref=HEAD
    if [[ -n "${CI_PR:-}" && "$runner_root" -ef "$1" ]]; then
        reference_ref="${CI_BASE_SHA:?Missing PR base revision}"
    fi
    reference_pin=$(env -u LD_LIBRARY_PATH -u LD_PRELOAD git -C "$runner_root" rev-parse --verify "$reference_ref:third-party/shmem")
fi
if [[ -n "$pr_shmem_root" || "$source_pin" == "$reference_pin" ]]; then
    printf 'Building SHMEM SDK for %s at %s\n' "$source_pin" "$SHMEM_ROOT"
    env -u LD_LIBRARY_PATH -u LD_PRELOAD git -C "$runner_root" submodule update --init --recursive -- third-party/shmem
    "$ci_python" "$runner_root/scripts/build_shmem.py" --rebuild
    mkdir -p -- "$(dirname -- "$SHMEM_ROOT")"
    publish_shmem_sdk
else
    # Dependency updates may only use an SDK staged by the runner maintainer.
    # Never build a PR-supplied submodule or overwrite the default SDK here.
    [[ "$source_pin" =~ ^[0-9a-f]{40}$ ]] || exit 1
    export SHMEM_ROOT="$HOME/deepep-ci/shmem-sdks/$source_pin"
    printf 'Checking preinstalled SHMEM SDK for %s\n' "$source_pin"
fi
if [[ "${CI_MODE:-}" == auto ]]; then
    export DEEPEP_BUILD_MEGAMOE=OFF
else
    export DEEPEP_BUILD_MEGAMOE=ON
    printf '%s\n' 'Checking out the pinned CATLASS headers'
    env -u LD_LIBRARY_PATH -u LD_PRELOAD git -C "$runner_root" submodule update --init -- third-party/catlass
    export CATLASS_ROOT="$runner_root/third-party/catlass"
fi
unset PYTHONPATH PYTHONOPTIMIZE
"$ci_python" "$runner_root/ci/run_a5.py" --source "$1" --output "$2"
