#!/usr/bin/env bash
# Short launcher for the fixed data/vla_kl single-GPU LoRA recipe.

set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
recipe_dir="$(cd -- "${script_dir}/.." && pwd)"
cd "${recipe_dir}"

python_bin="${VLA_KL_PYTHON:-${recipe_dir}/a1_5_sft/bin/python}"
nproc="${NPROC_PER_NODE:-1}"
overrides=()
dry_run=0

while [[ "$#" -gt 0 ]]; do
  case "$1" in
    --max-steps)
      [[ "$#" -ge 2 ]] || { echo "--max-steps requires a value" >&2; exit 2; }
      overrides+=("+trainer.max_steps=$2")
      shift 2
      ;;
    --epochs)
      [[ "$#" -ge 2 ]] || { echo "--epochs requires a value" >&2; exit 2; }
      overrides+=("trainer.num_train_epochs=$2")
      shift 2
      ;;
    --output-dir)
      [[ "$#" -ge 2 ]] || { echo "--output-dir requires a value" >&2; exit 2; }
      overrides+=("paths.output_dir=$2")
      shift 2
      ;;
    --workers)
      [[ "$#" -ge 2 ]] || { echo "--workers requires a value" >&2; exit 2; }
      overrides+=("trainer.dataloader_num_workers=$2")
      if [[ "$2" == "0" ]]; then
        overrides+=("trainer.dataloader_persistent_workers=false" "trainer.dataloader_prefetch_factor=null")
      fi
      shift 2
      ;;
    --dry-run)
      dry_run=1
      shift
      ;;
    *)
      echo "Unknown option: $1" >&2
      echo "Usage: $0 [--max-steps N] [--epochs N] [--output-dir DIR] [--workers N] [--dry-run]" >&2
      exit 2
      ;;
  esac
done

command=(
  "${python_bin}" -m torch.distributed.run --standalone --nproc_per_node="${nproc}"
  -m alpamayo1_5_sft.train_hf
  --config-path pkg://alpamayo1_5_sft/configs
  --config-name sft_stage1_vla_kl_lora
  "${overrides[@]}"
)

if [[ "${dry_run}" == "1" ]]; then
  printf 'DRY RUN:'
  printf ' %q' "${command[@]}"
  printf '\n'
  exit 0
fi

exec "${command[@]}"
