#!/usr/bin/env bash
set -euo pipefail

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo_dir=$(cd -- "$script_dir/../.." && pwd)
dataset_parent="$repo_dir/tests/dgytestsshuju"
dataset_name="soarm_pick_place_$(date +%Y%m%d_%H%M%S)"
mkdir -p -- "$dataset_parent"

exec lerobot-record \
    --config_path="$script_dir/chapter12_manual.yaml" \
    --dataset.repo_id="dgy/$dataset_name" \
    --dataset.root="$dataset_parent/$dataset_name" \
    --dataset.no_stamp=true \
    "$@"
