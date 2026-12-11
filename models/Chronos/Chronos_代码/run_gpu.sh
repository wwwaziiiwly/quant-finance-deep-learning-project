#!/usr/bin/env bash
set -euo pipefail

if (( $# != 3 )); then
  printf 'Usage: %s DATA_DIRECTORY BASE_WEIGHTS OUTPUT_DIRECTORY\n' "$0" >&2
  exit 2
fi

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
data_dir="$1"
weights_dir="$2"
output_dir="$3"
mkdir -p -- "$output_dir"
python -u "$script_dir/run.py" --data "$data_dir" --weights "$weights_dir" \
  --output "$output_dir" --device cuda 2>&1 | tee -a "$output_dir/chronos-gpu.log"
python -u "$script_dir/report.py" --results "$output_dir" 2>&1 | tee -a "$output_dir/chronos-gpu.log"
printf 'Finished six datasets. Results: %s\n' "$output_dir" | tee -a "$output_dir/chronos-gpu.log"
