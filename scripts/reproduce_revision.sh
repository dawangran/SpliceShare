#!/usr/bin/env bash
set -euo pipefail

if [[ $# -gt 1 ]]; then
    echo 'Usage: bash scripts/reproduce_revision.sh [BENCHMARK_RESULTS]' >&2
    exit 2
fi
repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
output=${1:-"$repo/results"}
output=$(cd "$output" && pwd)
if [[ ! -f "$output/external_gtex_v9/manifest.json" ]]; then
    echo 'First complete the original ENCODE and GTEx benchmark with scripts/reproduce.sh.' >&2
    exit 1
fi
cd "$repo"
study_python=${PYTHON:-python}
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
"$study_python" -m isoform_study.revision_diagnostics --results "$output" --output "$output/diagnostics"
for map in map01 map02 map03; do
    "$study_python" -m isoform_study.permutation_sensitivity --map "$map" --results "$output" --output "$output/revision_maps"
done
"$study_python" -m isoform_study.permutation_summary --results "$output" --output "$output/revision_maps"
"$study_python" -m isoform_study.permutation_summary --export-orders --results "$output" --output "$output/revision_maps"
