# 本地 CoC 数据的 Alpamayo-1.5 训练

本文说明如何在训练服务器上启动 `LocalRecordDataset` 的 Stage 1 SFT。模型会同时学习 CoC 文本和未来轨迹 token；这不是 CoC-only 训练，也不是 Stage 2 的连续轨迹 diffusion expert 训练。

## 训练前需要准备

训练服务器需要有：

1. `alpamayo-recipes` 仓库中本地 CoC 适配代码（包含 `recipes/alpamayo1_5_sft/datasets/` 和 `configs/sft_stage1_local_coc.yaml`）。
2. Alpamayo-1.5 转换后的 A1-format checkpoint。
3. 原始样本目录，结构为 `<sample_root>/<group_id>/<record_id>/`，其中有 `camera/front_image`、`camera/rear_image` 和 `localization/`。
4. 从 CoC 标注仓库复制过来的正式标签版本目录。每个版本至少要保留 `manifest.json` 和 `annotations.jsonl`；建议完整复制整个 `versions/vNNN/` 目录。
5. 与依赖匹配的 GPU 环境。官方 recipe 使用 `uv`，要求 Python 3.12；请按本目录 README 建立 `a1_5_sft` 环境并执行 `uv sync --active`。

建议把本机数据、正式标签版本和 checkpoint 通过软连接统一挂到仓库根目录的 `data/vla_kl/`。目录结构和 A800 上的重建方法见 [`data/vla_kl/README.md`](../../data/vla_kl/README.md)。这些软连接不会提交到 Git；每台机器使用自己的存储路径。

Git 同步只会带来代码，不会带来被 `.gitignore` 排除的本地数据、模型权重或 `outputs/.../formal_labels/` 产物。请通过数据盘、共享存储或受控文件传输把三类文件分别放到服务器上，并核对容量和路径。

如果两台机器可以通过 SSH 互通，可以按实际用户名和主机名复制这两组样本及其正式标签版本。正式标签目录要保留版本目录本身，不要只拷贝 JSONL：

```bash
rsync -a --info=progress2 /mnt/disk3/vla_kl/sample/20261019_lin_007_out/ \
  USER@A800_HOST:/data/vla_kl/sample/20261019_lin_007_out/
rsync -a --info=progress2 /mnt/disk3/vla_kl/sample/20261111_BB_008_out/ \
  USER@A800_HOST:/data/vla_kl/sample/20261111_BB_008_out/

rsync -a --info=progress2 /path/to/formal_labels/versions/v002/ \
  USER@A800_HOST:/data/formal_labels/20261019_lin_007_out/policy_v010/v002/
rsync -a --info=progress2 /path/to/formal_labels/versions/v001/ \
  USER@A800_HOST:/data/formal_labels/20261111_BB_008_out/policy_v001/v001/
```

checkpoint 可以由目标服务器单独下载并转换，或从共享模型盘读取；不要通过 Git 或把 checkpoint 放进样本目录来传输。

## 准备 checkpoint

Stage 1 使用 A1-format checkpoint。若服务器上只有原始 `nvidia/Alpamayo-1.5-10B` checkpoint，在 `alpamayo-recipes` 根目录执行：

```bash
python scripts/convert_checkpoint.py to-a1 \
  --input /models/Alpamayo-1.5-10B \
  --output /models/Alpamayo-1.5-10B-A1-format
```

训练时把 `ALPAMAYO_A1_CHECKPOINT` 指向转换后的目录。不要把权重复制到 Git 仓库。

检查 GPU 和系统环境：

```bash
nvidia-smi
ldd --version
```

当前训练配置从 checkpoint 的 `config.json` 读取 attention 实现。若使用 `flash_attention_2`，服务器上的 `flash-attn` 扩展必须能被当前系统和 CUDA/PyTorch 环境加载。此前开发机的 glibc 2.31 无法加载要求 glibc 2.32 的扩展；本次单样本验证通过临时 SDPA 配置副本完成。A800 服务器应使用它自身兼容的环境和 checkpoint 配置，不要依赖开发机 `/tmp` 中的副本。

## 设置数据路径并启动

先进入 recipe 目录并激活环境：

```bash
cd /path/to/alpamayo-recipes/recipes/alpamayo1_5_sft
source a1_5_sft/bin/activate
```

设置数据根目录、训练/验证正式版本和 checkpoint。可以直接使用仓库 `data/vla_kl/` 下的软连接。正式版本也可以填写一个或多个路径，多个路径用逗号分隔；路径中不要包含逗号。训练集与验证集必须使用不同的完整 `record` 或数据组，不能把同一记录的相邻事件随机拆开。

例如，当前两组数据可以按组留出：用 `20261019_lin_007_out` 的 9 条训练，用 `20261111_BB_008_out` 的 24 条验证。标签路径须在服务器上实际存在：

```bash
export LOCAL_COC_SAMPLE_ROOT="$PWD/data/vla_kl/sample"
export LOCAL_COC_TRAIN_VERSIONS="$PWD/data/vla_kl/train_labels"
export LOCAL_COC_VAL_VERSIONS="$PWD/data/vla_kl/val_labels"
export ALPAMAYO_A1_CHECKPOINT="$PWD/data/vla_kl/checkpoint_official"
export NPROC_PER_NODE=8
export LOCAL_COC_OUTPUT_DIR=/data/training_runs/local_coc_stage1/run_001
```

如果使用仓库根目录下已经配置好的 `data/vla_kl/` 软链接，可以直接用固定配置启动单卡 LoRA：

```bash
./recipes/alpamayo1_5_sft/scripts/train_vla_kl_lora.sh
```

先做 10 步 smoke：

```bash
./recipes/alpamayo1_5_sft/scripts/train_vla_kl_lora.sh --max-steps 10
```

脚本默认输出到 `.training_outputs/vla_kl_lora/`，也可以用
`--output-dir /path/to/run` 覆盖。

先做一个限步训练运行，确认多卡启动、数据读取、保存路径和训练日志：

```bash
LOCAL_COC_MAX_STEPS=10 ./scripts/run_local_coc_sft.sh
```

For a single 80 GB GPU, the launcher also supports the built-in LoRA path. It
freezes the base VLM and trains rank-8 adapters on the attention projections.
Startup logs list every injected module and warn if the loaded output head has
zero rows that this target set cannot train. The saved checkpoint contains only
adapter tensors and is loaded together with the original A1 checkpoint during
evaluation:

```bash
export LOCAL_COC_LORA=1
./scripts/run_local_coc_sft.sh
```

The default remains full-parameter SFT. LoRA adapter checkpoints are not
resumable with the full optimizer state; start a new run from the base
checkpoint and pass the adapter directory for evaluation:

```bash
torchrun --nproc_per_node=1 -m alpamayo1_5_sft.evaluate_hf \
  --config-path pkg://alpamayo1_5_sft/configs \
  --config-name sft_stage1_local_coc \
  model.checkpoint_path=/path/to/Alpamayo-1.5-10B-A1-format \
  model.lora.enabled=true \
  evaluate.eval_ckpt=/path/to/smoke_lora/checkpoint-XXXX
```

## 使用挂载盘里的 indexed CoC 数据

这台机器上还有一套已经生成好的 CoC/轨迹索引：
`/cloud/cloud-ssd0/workspace/vla_sft/sft_data_v2/`。其中 `index_train.jsonl`
有 5,576 条，`index_val.jsonl` 有 313 条；每条记录有 12 张图、CoC 文本和
`tensors/*.npz` 中的 16 步历史/64 步未来轨迹。适配器会只读这些文件，并把旧的
`/mnt/disk3/...` 路径映射到当前挂载点，不会修改原始数据。

单卡 A800 建议先用 LoRA 做限步验证：

```bash
cd /path/to/alpamayo-recipes
export ALPAMAYO_A1_CHECKPOINT="$PWD/data/vla_kl/checkpoint_official"
export INDEXED_COC_TRAIN_INDEX=/cloud/cloud-ssd0/workspace/vla_sft/sft_data_v2/index_train.jsonl
export INDEXED_COC_VAL_INDEX=/cloud/cloud-ssd0/workspace/vla_sft/sft_data_v2/index_val.jsonl
export INDEXED_COC_TENSOR_ROOT=/cloud/cloud-ssd0/workspace/vla_sft/sft_data_v2
export INDEXED_COC_OUTPUT_DIR=/data/training_runs/indexed_coc_lora/run_001
export NPROC_PER_NODE=1
INDEXED_COC_MAX_STEPS=10 ./recipes/alpamayo1_5_sft/scripts/run_indexed_coc_sft.sh
```

验证通过后，去掉 `INDEXED_COC_MAX_STEPS` 即可按配置中的 epoch 数训练。当前这套
索引的训练/验证划分不是按独立数据组严格隔离的，验证 loss 只能看作训练链路检查，
不能作为泛化指标。

这 10 步会更新完整 Stage 1 模型，和先前只训练末端归一化层的 5 步内存安全 smoke test 不同。它只用于验证训练入口，不代表训练效果。确认日志、GPU 显存和输出目录都正常后，准备完整训练时不设置 `LOCAL_COC_MAX_STEPS`，脚本会使用配置中的 epoch 数和训练参数：

```bash
./scripts/run_local_coc_sft.sh
```

启动脚本还支持以下可选覆盖：

```bash
export LOCAL_COC_NUM_EPOCHS=3
export LOCAL_COC_DATALOADER_WORKERS=4
```

`NPROC_PER_NODE` 应与本次分配给任务的 GPU 数量一致。若作业系统通过 `CUDA_VISIBLE_DEVICES` 分配 GPU，保持其设置，并令 `NPROC_PER_NODE` 等于可见卡数。不要在 GPU 被其他任务占用时直接启动。

## 输出与验证边界

运行日志会显示样本根目录、输出目录和 train/validation 版本数量。Trainer 的配置、日志和 checkpoint 写入 `LOCAL_COC_OUTPUT_DIR`。每个样本会校验正式标签 manifest/hash、双重人工接受状态，并从原始记录读取 front/rear 图片和 localization。

原有两组人工确认的正式标签共 33 条。现在新增一组已审核的
`20261105_008_out/policy_v008/v001`，共 39 条、15 个 record，现有样本目录中
39 条图像和定位数据均可读取。它通过
`data/vla_kl/train_labels_20261105_008` 提供独立入口；
`sft_stage1_vla_kl_lora_with_20261105` 配置会把它和原训练集一起用于训练，
继续用 `20261111_BB_008_out` 作验证。现有基础配置仍只用原来的正式标签，
因此旧实验的数据选择不会变化。合并后训练集为 48 条、验证集为 24 条，
仍属于小规模探索数据，不能据此认定有广泛泛化能力，也不应直接用于生产。
正式微调前还应继续积累多个独立记录/数据组，并确认定位姿态坐标约定及
希望模型学习的倒车、停车行为。

这份配置监督 `cot` 和 `traj_future`。若只想训练 CoC 文本，需要另行修改模型的轨迹 token 融合与 loss 路径；不能通过删除 processor 配置中的轨迹字段来得到 CoC-only 训练。
