#!/usr/bin/env bash
# Launch Alpamayo-1.5 LoRA SFT on an indexed CoC/trajectory export.
#
# The source index and tensors are read in place. Camera paths are resolved by
# the dataset adapter's explicit workstation aliases or by its Python API.

set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
recipe_dir="$(cd -- "${script_dir}/.." && pwd)"
cd "${recipe_dir}"

checkpoint="${ALPAMAYO_A1_CHECKPOINT:-${recipe_dir}/../../data/vla_kl/checkpoint_official}"
train_index="${INDEXED_COC_TRAIN_INDEX:-/cloud/cloud-ssd0/workspace/vla_sft/sft_data_v2/index_train.jsonl}"
val_index="${INDEXED_COC_VAL_INDEX:-/cloud/cloud-ssd0/workspace/vla_sft/sft_data_v2/index_val.jsonl}"
tensor_root="${INDEXED_COC_TENSOR_ROOT:-/cloud/cloud-ssd0/workspace/vla_sft/sft_data_v2}"
output_dir="${INDEXED_COC_OUTPUT_DIR:-${recipe_dir}/output_stage1_indexed_coc}"
python_bin="${INDEXED_COC_PYTHON:-${recipe_dir}/a1_5_sft/bin/python}"
nproc="${NPROC_PER_NODE:-1}"

for path in "${checkpoint}" "${train_index}" "${val_index}" "${tensor_root}"; do
  if [[ ! -e "${path}" ]]; then
    echo "Path does not exist: ${path}" >&2
    exit 2
  fi
done
if [[ ! -f "${checkpoint}/config.json" ]]; then
  echo "Checkpoint is missing config.json: ${checkpoint}" >&2
  exit 2
fi

overrides=(
  "model.checkpoint_path=${checkpoint}"
  "data.train_dataset.index_path=${train_index}"
  "data.train_dataset.tensor_root=${tensor_root}"
  "data.val_dataset.index_path=${val_index}"
  "data.val_dataset.tensor_root=${tensor_root}"
  "paths.output_dir=${output_dir}"
  "model.lora.enabled=true"
)
if [[ -n "${INDEXED_COC_MAX_TRAIN_SAMPLES:-}" ]]; then
  overrides+=("data.train_dataset.max_samples=${INDEXED_COC_MAX_TRAIN_SAMPLES}")
fi
if [[ -n "${INDEXED_COC_MAX_VAL_SAMPLES:-}" ]]; then
  overrides+=("data.val_dataset.max_samples=${INDEXED_COC_MAX_VAL_SAMPLES}")
fi
if [[ -n "${INDEXED_COC_MAX_STEPS:-}" ]]; then
  overrides+=("+trainer.max_steps=${INDEXED_COC_MAX_STEPS}")
fi
if [[ -n "${INDEXED_COC_NUM_EPOCHS:-}" ]]; then
  overrides+=("trainer.num_train_epochs=${INDEXED_COC_NUM_EPOCHS}")
fi
if [[ -n "${INDEXED_COC_DATALOADER_WORKERS:-}" ]]; then
  overrides+=("trainer.dataloader_num_workers=${INDEXED_COC_DATALOADER_WORKERS}")
  if [[ "${INDEXED_COC_DATALOADER_WORKERS}" == "0" ]]; then
    overrides+=("trainer.dataloader_persistent_workers=false" "trainer.dataloader_prefetch_factor=null")
  fi
fi
if [[ "${nproc}" == "1" ]]; then
  overrides+=("trainer.deepspeed=null" "trainer.dataloader_prefetch_factor=null")
else
  overrides+=("trainer.deepspeed=${recipe_dir}/configs/deepspeed/zero2.json")
fi

echo "Launching indexed CoC LoRA SFT"
echo "  train:  ${train_index}"
echo "  val:    ${val_index}"
echo "  output: ${output_dir}"
echo "  GPUs:   ${nproc}"

command=(
  "${python_bin}" -m torch.distributed.run --standalone --nproc_per_node="${nproc}"
  -m alpamayo1_5_sft.train_hf \
  --config-path pkg://alpamayo1_5_sft/configs \
  --config-name sft_stage1_indexed_coc \
  "${overrides[@]}"
)
if [[ "${INDEXED_COC_DRY_RUN:-0}" == "1" ]]; then
  printf 'DRY RUN:'
  printf ' %q' "${command[@]}"
  printf '\n'
  exit 0
fi

exec "${command[@]}"
