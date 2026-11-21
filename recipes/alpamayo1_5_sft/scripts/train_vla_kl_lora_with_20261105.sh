#!/usr/bin/env bash
# LoRA SFT using the existing approved train labels plus 20261105_008_out.

set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
recipe_dir="$(cd -- "${script_dir}/.." && pwd)"
cd "${recipe_dir}"

python_bin="${VLA_KL_PYTHON:-${recipe_dir}/a1_5_sft/bin/python}"
nproc="${NPROC_PER_NODE:-1}"

exec "${python_bin}" -m torch.distributed.run --standalone --nproc_per_node="${nproc}" \
  -m alpamayo1_5_sft.train_hf \
  --config-path pkg://alpamayo1_5_sft/configs \
  --config-name sft_stage1_vla_kl_lora_with_20261105 "$@"
