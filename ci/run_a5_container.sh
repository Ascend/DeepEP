#!/usr/bin/env bash
# Copyright (c) 2026, Lu Lu
set -euo pipefail

# Keep the platform allocation separate from the cards selected in runner.env.
export DEEPEP_CI_ASSIGNED_DEVICES="${ASCEND_VISIBLE_DEVICES:?Missing container NPU allocation}"
config="$HOME/deepep-ci/runner.env"
if [[ ! -f "$config" ]]; then
    mkdir -p "$HOME/deepep-ci"
    cat > "$config" <<'EOF'
set +u
if [[ "${DEEPEP_CI_DAILY_CANN:-false}" != true ]]; then
    source /usr/local/Ascend/ascend-toolkit/set_env.sh
fi
set -u
export PIP_INDEX_URL=https://pypi.org/simple
if ! command -v ninja >/dev/null; then
    # Ninja lists device library byproducts in the generated CMake build graph.
    python3 -m pip install --disable-pip-version-check --only-binary=:all: --no-deps \
        --target "$DEEPEP_CI_WORK/tools" ninja==1.13.0
    export PATH="$DEEPEP_CI_WORK/tools/bin:$PATH"
    ninja --version
fi
DEEPEP_CI_DEVICES="$DEEPEP_CI_ASSIGNED_DEVICES"
DEEPEP_CI_MASTER_PORT=19090
DEEPEP_CI_SHMEM_PORT=19091
SHMEM_ROOT="$DEEPEP_CI_WORK/shmem-sdk"
DEEPEP_CI_LOCK="$DEEPEP_CI_WORK/deepep.lock"
EOF
fi

reports="$GITHUB_WORKSPACE/deepep-$GITHUB_RUN_ID-$GITHUB_RUN_ATTEMPT"
runner_checkout="${1:-trusted-ci}"
# The runner rejects external symlinks when syncing files from the job pod.
# Keep checkouts, SDK and venv in the container and return only regular report files.
DEEPEP_CI_WORK="$(mktemp -d /tmp/deepep.XXXXXXXX)"
export DEEPEP_CI_WORK
cp -a source "$DEEPEP_CI_WORK/"
if [[ "$runner_checkout" == source ]]; then
    export DEEPEP_CI_PR_SHMEM_ROOT="$DEEPEP_CI_WORK/shmem-sdk"
else
    cp -a "$runner_checkout" "$DEEPEP_CI_WORK/"
fi
cd "$DEEPEP_CI_WORK"
if [[ "${DEEPEP_CI_DAILY_CANN:-false}" == true ]]; then
    # The installer can fail before run_a5.sh creates the results directory.
    mkdir -p "$reports"
    # CANN checks parent permissions. Keep the private mktemp workspace at 0700.
    daily_parent="$HOME"
    if (( EUID == 0 )); then
        daily_parent=/opt
    fi
    export DEEPEP_CI_DAILY_ROOT="$daily_parent/${DEEPEP_CI_WORK##*/}"
    python3 "$runner_checkout/ci/install_daily_cann.py" "$DEEPEP_CI_DAILY_ROOT" 2>&1 | tee "$reports/daily-cann.log"
fi
status=0
bash "$runner_checkout/ci/run_a5.sh" "$PWD/source" "$PWD/results" || status=$?
if [[ -d results ]]; then
    mkdir -p "$reports"
    cd results
    find . -type f \( -path './result.json' -o -name '*.log' -o -path './package/validation.json' \
        -o -path './package/*tests.xml' -o -path './package/dist/*' -o -path './default/*.json' \
        -o -path './megamoe/*.json' \) -exec cp --parents -t "$reports" -- {} +
fi
exit "$status"
