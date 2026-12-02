#!/usr/bin/env bash
set -euo pipefail

usage() {
    printf '%s\n' 'Usage: bash scripts/reproduce.sh [OUTPUT_DIR | --check]' \
        'Default: write results/ in the checkout. --check verifies bundled inputs only.'
}

if [[ $# -gt 1 ]]; then usage >&2; exit 2; fi
case "${1:-}" in
    -h|--help) usage; exit 0 ;;
    --check|'') output=results ;;
    -*) usage >&2; exit 2 ;;
    /*) output=$1 ;;
    *) output="$PWD/$1" ;;
esac
study_python=${PYTHON:-python}
repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$repo"

"$study_python" - <<'PY'
import hashlib
from pathlib import Path

root = Path("benchmark")
lines = (root / "SHA256SUMS").read_text().splitlines()
for line in lines:
    expected, name = line.split(maxsplit=1)
    with (root / name).open("rb") as handle:
        actual = hashlib.file_digest(handle, "sha256").hexdigest()
    if actual != expected:
        raise SystemExit(f"Checksum mismatch for {name}")
print(f"Verified {len(lines)} benchmark files.")
PY
if [[ ${1:-} == --check ]]; then exit 0; fi

experiment="$output/experiment"
control="$output/order_control"
external="$output/external_gtex_v9"
if [[ -e "$external" ]]; then
    printf 'GTEx output already exists at %s. Use a fresh output directory for another run.\n' "$external" >&2
    exit 1
fi

export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export MPLCONFIGDIR="${MPLCONFIGDIR:-${TMPDIR:-/tmp}/spliceshare-mpl}"
"$study_python" -m isoform_study.train \
    --prepared benchmark/encode --output "$experiment" --seeds 17 29 43 \
    --train-genes 0 --validation-genes 0 --test-genes 0 \
    --max-candidates 32 --max-events 64 --min-depth 20 \
    --epochs 8 --groups-per-epoch 4096 --learning-rate 0.002 \
    --batch-size 24 --token-budget 8192 --threads 2 --evaluate-test
"$study_python" -m isoform_study.report --input "$experiment" --split both --bootstrap 2000 --seed 20261201
"$study_python" -m isoform_study.figure --report "$experiment/report" --split test
"$study_python" -m isoform_study.order_control \
    --prepared benchmark/encode --original "$experiment" --output "$control"
"$study_python" -m isoform_study.report \
    --input "$experiment" --order-control "$control" --split both --bootstrap 2000 --seed 20261201
"$study_python" -m isoform_study.external \
    --counts benchmark/gtex/counts.tsv.gz --samples benchmark/gtex/samples.tsv \
    --prepared benchmark/encode --experiment "$experiment" --order-control "$control" --output "$external"
printf 'Completed. ENCODE and GTEx tables are under %s.\n' "$output"
