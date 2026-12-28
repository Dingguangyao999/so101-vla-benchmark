#!/usr/bin/env bash
set -euo pipefail

script_dir=$(CDPATH= cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo_dir=$(CDPATH= cd -- "$script_dir/.." && pwd)
if [[ "$script_dir" == */examples/soarm ]]; then
    repo_dir=$(CDPATH= cd -- "$script_dir/../.." && pwd)
fi

config_path="${CONFIG_PATH:-$script_dir/chapter12_manual.yaml}"
if [[ -z "${CONFIG_PATH:-}" && ! -f "$config_path" ]]; then
    config_path="$repo_dir/configs/soarm/chapter12_manual.yaml"
fi

dataset_parent="${DATASET_PARENT:-$repo_dir/datasets}"
dataset_owner="${DATASET_OWNER:-local}"
dataset_name="soarm_pick_place_$(date +%Y%m%d_%H%M%S)"
mkdir -p -- "$dataset_parent"

exec lerobot-record \
    --config_path="$config_path" \
    --dataset.repo_id="$dataset_owner/$dataset_name" \
    --dataset.root="$dataset_parent/$dataset_name" \
    --dataset.no_stamp=true \
    "$@"
