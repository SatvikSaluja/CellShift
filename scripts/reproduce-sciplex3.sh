#!/usr/bin/env bash
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root"
mkdir -p data
revision=7ab32efe87b96222954bc63d4ea4f3cdbb95f5ca
release="https://huggingface.co/datasets/Angione-Lab/scFATE-datasets"
file="data/sciplex3-scfate.h5ad"
checksum=3d28f89add1e0a0feb8f50fcb8516fd374b08680ab265721289f0feb32431ef3

if [[ ! -f "$file" ]]; then
    curl --fail --location --retry 2 "$release/resolve/$revision/sciplex3/sciplex3.h5ad?download=true" --output "$file.part"
    printf '%s  %s\n' "$checksum" "$file.part" | sha256sum --check
    mv "$file.part" "$file"
fi
printf '%s  %s\n' "$checksum" "$file" | sha256sum --check

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
python -m cellshift.run --input "$file" --dataset-name 'sci-Plex3' \
    --source-url "$release/tree/$revision/sciplex3" \
    --context cell_type --treatment condition --control control --scale processed \
    --dose-column dose_character --dose 10000 --batch-column batch \
    --feature-note 'The source release supplies 2,000 preselected highly variable genes. Its upstream feature selection may include held-out observations. Results are conditional on the published feature panel.' \
    --out runs/sciplex3 "$@"
