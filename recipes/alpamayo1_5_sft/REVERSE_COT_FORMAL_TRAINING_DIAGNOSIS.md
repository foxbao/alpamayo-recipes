# 正式训练仍不输出 reverse：欠拟合诊断

日期：2026-11-20

前置文档：[`REVERSE_COT_OVERFIT_DIAGNOSIS.md`](REVERSE_COT_OVERFIT_DIAGNOSIS.md)（lm_head 零行缺陷与 5 条过拟合）。

## 摘要

checkpoint 修复后的结果：

- 5 条样本的过拟合**成功**：同一份权重、同一套数据与评测脚本下，CoT NLL 降到 0.0137，greedy 生成 5/5 完全匹配，首 token 为 `Reverse`。
- 正式训练（124 条 train / 33 条 val）**仍不输出 reverse**。

根因不是数据、checkpoint 或评测，而是**正式训练严重欠拟合**：

> 正式 run 在**训练集**上的 CoT NLL 仍有 **3.23**，与验证集 3.26 几乎相同；模型连训练集都还没学会。首内容 token 的 top-1 仍是原始先验 `Keep`，`Reverse` 只排第 2–3，`Continue` 的概率约 `1e-4`，因此 greedy 永远选不到 reverse。

正式 run 每个样本只被更新了约 20 次（LR 1e-5），而成功的 5 条过拟合每个样本被更新了 100 次（LR 5e-5），有效学习量相差约 25 倍。

## 实验设置对比

| | 正式 run | 5 条 overfit |
|---|---|---|
| run 目录 | `normal_official_20261120_run` | `five_sample_official_overfit_run` |
| adapter | `checkpoint-620` | `checkpoint-500` |
| 训练样本 | 124 条 / 48 records | 5 条 / 4 records |
| 优化步数 | 620 | 500 |
| batch / 累积 | 1 / 4 | 1 / 1 |
| 每个样本被更新次数 | **20** | **100** |
| LoRA LR | **1e-5**，cosine → 1e-6 | **5e-5** |
| LoRA rank / alpha | 8 / 16 | 8 / 16 |
| dropout | 0.05 | 0.0 |
| 监督目标 | `["cot", "traj_future"]` | `["cot"]` |
| 最终 CoT NLL（训练） | 3.23 | 0.0137 |

两者都使用 `data/vla_kl/checkpoint_official`（官方 revision `7aba8293`）和同一份 `LocalRecordDataset`。

## 证据

### 1. 训练集和验证集一样差

用 `checkpoint-620` adapter 做 teacher-forced 评估（mask 覆盖 CoT 文本、`<|cot_end|>`、`<|im_end|>`，排除轨迹 token）：

| 数据 | base CoT NLL | formal LoRA CoT NLL |
|---|---:|---:|
| train（抽样 20 条） | 4.5152 | **3.2341** |
| val（33 条） | 4.6264 | **3.2561** |

train ≈ val，说明没有过拟合，而是**训练不足**。overfit run 在它的 5 条训练样本上可以达到 0.0137，说明模型容量、数据与训练链路都足够。

### 2. 首内容 token 仍被原始先验压住

位置定义：`<|cot_start|>` 之后的第一个内容 token（`labels_mask` 中第 2 个 CoT token）。teacher-forced 分布：

| 数据 | 目标 token 平均概率 | `Reverse` 平均概率 | `Continue` 平均概率 |
|---|---:|---:|---:|
| train | 0.0669 | 0.0736 | 0.0001 |
| val | 0.0167 | 0.0569 | 0.0001 |

典型样本：

```
2fb54650  tgt='Reverse'  p=0.078  rank=3  top5 = Keep 7.16, Stop 5.62, Reverse 5.59, Ad 5.00, Slow 4.94
1133b5a5  tgt='Reverse'  p=0.117  rank=3  top5 = Keep 7.50, N 6.53, Reverse 6.34, Stop 6.09, Slow 5.41
54bf7e72  tgt='Reverse'  p=0.054  rank=2  top5 = Keep 7.41, Reverse 5.03, Ad 4.62, No 4.56, N 3.88
545a87f3  tgt='Continue' p=0.000  rank=237 top5 = Y 7.47, Slow 7.38, Stop 7.31, Keep 7.19, N 6.41
```

`Keep` 的 logit 始终在 7 左右，`Reverse` 只被抬到 5–6.3，greedy 不可能选到它。`Continue` 甚至几乎没有概率；训练集里有 38 条以 `Continue` 开头（其中不少是 `Continue reversing ...`），说明这部分监督信号也远未学会。

### 3. base 与 LoRA 的生成几乎相同

正式 run 的 33 条验证样本：

- `prediction` 完全相同：**27 / 33**
- `raw_generation` 完全相同：**27 / 33**
- 其余 6 条只是措辞差异，例如 `"Keep distance ... is stopped ahead"` → `"Keep distance ... is directly ahead"`

LoRA 确实在学（CoT NLL 4.62 → 3.26），但幅度远不足以改变输出。

### 4. 训练预算对比

按每个样本被更新的次数计算：

- 正式：620 步 × 4（gradient accumulation）= 2480 次样本更新 / 124 条 = **20 次/样本**，LR 1e-5。
- overfit：500 步 × 1 = 500 次样本更新 / 5 条 = **100 次/样本**，LR 5e-5。

每个样本的有效学习量相差约 25 倍。overfit 在 5 条样本上也需要到第 19 个 epoch（95 步）才把 loss 降到 1 以下，第 38 个 epoch（190 步）才降到 0.05 以下：

```
overfit loss < 4.0  at epoch 5   (step 25)
overfit loss < 2.0  at epoch 12  (step 60)
overfit loss < 1.0  at epoch 19  (step 95)
overfit loss < 0.5  at epoch 24  (step 120)
overfit loss < 0.2  at epoch 30  (step 150)
overfit loss < 0.1  at epoch 34  (step 170)
overfit loss < 0.05 at epoch 38  (step 190)
```

正式 run 只有 20 个 epoch（620 步），远小于这一量级。

### 5. 训练曲线：没训完，而不是收敛到平台

正式 run 的 `eval_loss`：

| epoch | 1 | 5 | 10 | 15 | 18 | 19 | 20 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| eval_loss | 8.0504 | 7.4501 | 6.6177 | 6.4695 | 6.4604 | 6.4595 | 6.4576 |

最后一轮仍在下降，而此时 cosine schedule 的 LR 已经降到约 `1e-6`。这是**训练预算结束时还没收敛**，不是 loss 到了不可下降的平台。

另外，trainer 只记录总 loss。总 loss ≈ CoT 项 + 轨迹项：

```
eval_loss ≈ 6.46 ≈ cot 3.26 + trajectory 3.18
```

所以总 loss 看起来在 6.4 附近，实际上 CoT 项还停在 3.2，轨迹项掩盖了 CoT 的停滞。这也是为什么仅看 total loss 会误以为模型正常。

### 6. 轨迹目标共享 LoRA 容量

正式 run 的 `label_components` 是 `["cot", "traj_future"]`：

- `forward()` 先对轨迹 token 计算 `future_traj` 损失；
- 然后把轨迹 token 置为 `IGNORE_INDEX`，再对其余 token（CoT）计算 `others` 损失；
- 总损失是两者均值之和。

轨迹项已经接近饱和（base 3.44 → LoRA 3.18），但它仍占用同一组 attention LoRA 参数，与 CoT 目标竞争更新方向。overfit run 使用 `label_components: ["cot"]`，没有这个竞争。

### 7. 数据本身可学

检查历史轨迹在事件坐标系下的位移与标签方向：

| 标签 | 样本数 | 历史位移均值（m） | 符号一致 |
|---|---:|---:|---|
| reverse | 101 | -3.57 | 101/101 dx < 0 |
| forward | 12 | +2.72 | 12/12 dx > 0 |

方向信号在 `traj_history` token 中完全可分。5 条 overfit 样本也全部包含在正式训练集里，因此不存在“训练集里没有可学反向样本”的问题。

次要观察：`data/vla_kl/sample` 下没有 `chassis` 目录（`chassis_dirs=0`），`question` 恒为 `"Vehicle gear and speed history unavailable."`，没有档位/速度输入。但历史轨迹已经足够判断方向，这不是本次失败的主因。

### 8. adapter 规模也偏小

adapter `lora_B` 的范数：

- 正式 run：均值 0.188，最大 0.337
- overfit run：均值 0.274，最大 0.591

这与“正式 run 只完成了部分适配”一致。

## 为什么 `Continue` 的概率会接近 0

官方 Alpamayo 的 CoT 开头先验集中在 `Keep / Stop / Slow down / Adjust / No` 一类，本地标签的 `Reverse` 和 `Continue` 都是分布外开头。5 条 overfit 在 100 次/样本、LR 5e-5 下可以把 `Reverse` 的概率推到 1.0；正式 run 在 20 次/样本、LR 1e-5 下只能把它抬到 rank 2–3，`Continue` 则几乎没动。

这不是 tokenizer 或 mask 问题：`Continue` 的 id 为 23526，与标签逐 token 对齐；mask 的首个内容 token 位置和评测脚本一致，训练和评测的 NLL 数字也能相互复现（train 3.23 / val 3.26，与 `paired_summary.json` 的 3.2628 一致）。

## 建议的下一步

### 第一步：CoT-only 验证方向可学

在正式配置上先只监督 CoT，把训练量提上来：

```yaml
# configs/sft_stage1_vla_kl_lora_official.yaml
trainer:
  learning_rate: 1e-4          # 1e-5 -> 1e-4
  num_train_epochs: 50         # 20 -> 50
  warmup_steps: 20             # 5 -> 20
  gradient_accumulation_steps: 4
  lr_scheduler_type: cosine_warmup_with_min_lr
  lr_scheduler_kwargs: {min_lr: 1e-6}

data:
  train_dataset:
    vla_preprocess_args:
      label_components: ["cot"]
  val_dataset:
    vla_preprocess_args:
      label_components: ["cot"]
```

预期：约 1550 个优化步、每个样本 50 次更新；训练 CoT NLL 应降到 0.5 以下。验收标准不是 loss，而是在**训练集**上 greedy 生成能稳定输出 `Reverse`：

```bash
HF_HUB_OFFLINE=1 ./a1_5_sft/bin/python \
  ../../.training_outputs/confirmed_vla_kl_lora/evaluate_record_split.py \
  --run-dir ../../.training_outputs/confirmed_vla_kl_lora/<new_run> \
  --adapter ../../.training_outputs/confirmed_vla_kl_lora/<new_run>/checkpoint-<last> \
  --split-root ../../.training_outputs/confirmed_vla_kl_lora/combined_split_20261117 \
  --sample-root ../../data/vla_kl/sample \
  --splits train
```

### 第二步：恢复 cot + traj 联合训练

CoT-only 验证通过后，把 `label_components` 恢复为 `["cot", "traj_future"]`，保持同样的 LR 与 epoch 预算。如果联合训练时 CoT 学习明显变慢，可考虑：

- 给 CoT 损失加权重（目前是 cot 均值 + traj 均值各占 1）；
- 或分阶段训练：先 CoT，再联合微调。

### 第三步：如果训练集拟合了但验证集仍不行

再考虑容量与泛化手段：

- LoRA rank 16/32；
- target 增加 `gate_proj / up_proj / down_proj`；
- 增加数据或做图像/文本增强；
- 检查 val 的 11 个 record 与 train 的场景差异。

### 训练监控建议

1. **分开记录 CoT NLL 与轨迹 NLL**，不要只看 total loss；
2. `save_total_limit` 至少设为 4，并评估 epoch 20/30/40 的中间 adapter，而不是只看最后一个；
3. 先看训练集生成，再看验证集生成，以区分“没学会”和“不会泛化”；
4. 不要只用 teacher-forced NLL 判断方向能力，必须看 greedy 首 token。

## 附录：诊断脚本

### A. 训练/验证 CoT NLL 与首内容 token

关键点：`labels_mask` 的第 1 个 CoT 位置是 `<|cot_start|>`，第 2 个位置才是方向内容 token。

```python
mask = b["labels_mask"][:, 1:][0]
labels = ids[:, 1:][0]
logits = out.logits[0, :-1, :].float()
traj = (labels >= model.future_token_start_idx) & (
    labels < model.future_token_start_idx + model.config.traj_vocab_size)
for key in ("traj_future_start", "traj_future_end"):
    traj |= labels == model.special_token_ids[key]
pos = (mask & ~traj).nonzero().flatten()

nll = torch.nn.functional.cross_entropy(logits, labels, reduction="none")
cot_nll = nll[pos].mean()
first_content = pos[1]
p = torch.softmax(logits[first_content], -1)
```

### B. 轨迹方向分布

```python
it = dataset[i]
x = it["ego_history_xyz"][0, :, 0].float()
dx = (x[15] - x[0]).item()   # reverse 标签应为 dx < 0
```

### C. 复现本次数字

- 正式 run：`normal_official_20261120_run/config.yaml`，adapter `checkpoint-620`；
- overfit run：`five_sample_official_overfit_run/config.yaml`，adapter `checkpoint-500`；
- split：`combined_split_20261117/{train,val}`；
- 评测脚本：`.training_outputs/confirmed_vla_kl_lora/evaluate_record_split.py`；
- 运行环境：`recipes/alpamayo1_5_sft/a1_5_sft/bin/python`。
