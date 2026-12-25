#!/usr/bin/env bash
# Reproduce or verify the agy-fleet paper simulation, evaluation, and figures.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

PYTHON="$(command -v python3 || true)"
if [ -z "$PYTHON" ]; then
    echo "Error: python3 not found on PATH." >&2
    exit 1
fi

usage() {
    cat <<'EOF'
Usage: ./reproduce.sh [--full | --verify-only]

Modes:
  --full         (default) Run all self-tests, regenerate data/sim_results.json,
                 regenerate figures/tables (if matplotlib is installed), and
                 re-run CodeRouterBench evaluation if local CSVs are present.
  --verify-only  Fast mode: run self-tests (export_traces, fleet_sim,
                 eval_coderouterbench, sandbox_eval) and verify that committed
                 result artifacts exist and are non-empty.
  -h, --help     Show this help message and exit.
EOF
}

MODE="full"
while [ "$#" -gt 0 ]; do
    case "$1" in
        --verify-only)
            MODE="verify-only"
            ;;
        --full)
            MODE="full"
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "Error: unknown flag: $1" >&2
            usage >&2
            exit 2
            ;;
    esac
    shift
done

SCRATCH_DIR="$(mktemp -d "${TMPDIR:-/tmp}/agy-fleet-reproduce.XXXXXX")"
cleanup() {
    rm -rf "$SCRATCH_DIR"
}
trap cleanup EXIT
export AGY_SCRATCH="$SCRATCH_DIR"

run_self_tests() {
    echo "== Running self-test suites =="
    "$PYTHON" scripts/export_traces.py --self-test
    "$PYTHON" scripts/fleet_sim.py --self-test
    "$PYTHON" scripts/eval_coderouterbench.py --self-test
    "$PYTHON" scripts/sandbox_eval.py --self-test
}

check_artifacts() {
    echo "== Checking committed artifacts =="
    local files=(
        data/sim_results.json
        data/coderouterbench_results.json
        paper/tables.md
        paper/tables_external.md
        figures/fig4_fleetsim_ablations.png
        figures/fig5_coderouterbench.png
    )
    local f
    for f in "${files[@]}"; do
        if [ ! -s "$f" ]; then
            echo "Error: missing or empty artifact: $f" >&2
            exit 1
        fi
        echo "  [OK] $f"
    done
}

run_self_tests

if [ "$MODE" = "verify-only" ]; then
    check_artifacts
    echo "Verify-only mode completed successfully."
    exit 0
fi

echo "== Running fleet simulator =="
"$PYTHON" scripts/fleet_sim.py \
    --traces data/anonymized_runs.jsonl \
    --out data/sim_results.json \
    --seeds 20 --tasks 500

if "$PYTHON" -c "import matplotlib" >/dev/null 2>&1; then
    echo "== Generating figures and tables =="
    "$PYTHON" scripts/generate_figures.py
else
    echo "Note: matplotlib is not available in $PYTHON; skipping figure/table regeneration."
fi

CRB_DIR="data/external/coderouterbench"
if [ -f "$CRB_DIR/ood176_results_long.csv" ] && [ -f "$CRB_DIR/id_test_results_long.csv" ]; then
    echo "== Running CodeRouterBench evaluation =="
    "$PYTHON" scripts/eval_coderouterbench.py
else
    echo "Note: local CodeRouterBench CSVs not found in $CRB_DIR; skipping evaluation."
    echo "Download the public Hugging Face dataset 'Lance1573/CodeRouterBench' with:"
    echo "  $PYTHON scripts/eval_coderouterbench.py --download"
    echo "or fetch ood176_results_long.csv and id_test_results_long.csv from:"
    echo "  https://huggingface.co/datasets/Lance1573/CodeRouterBench"
    echo "into $CRB_DIR/ and re-run this script."
fi

check_artifacts
echo "Full reproduction completed successfully."
