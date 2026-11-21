# 反方向 CoC 过拟合失败诊断：lm_head 零行缺陷

日期：2026-11-20

## 摘要

用 5 条本地 CoC 样本做 LoRA 过拟合、期望模型生成以 `Reverse` 开头的 CoC，但训练始终学不出来。根因不在训练脚本、label mask 或标注格式，而在加载的 A1-format checkpoint 本身：

> **`vlm.lm_head.weight` 中 token id `41097–49287` 共 8191 行全部为零。5 条 GT CoC 的第一个词 `Reverse`（id `45695`）正好在这段零行内。**

LoRA 只训练 attention 的 `q_proj / k_proj / v_proj / o_proj`，`lm_head` 被冻结，且它与 embedding 不共享权重。零行意味着该 token 的 logit 恒等于 `h · 0 = 0`，梯度路径无法改变它，因此 `Reverse` 在数学上不可能被生成。训练损失卡在 0.828 的平台正是这一项的理论下限，不是训练不充分。

## 现象

- LoRA 过拟合 v2（5 条样本，100 epoch，LR 5e-5）：
  - 验证 CoT token 平均 NLL 稳定在 **0.828**，不再下降；baseline 为 **5.04**。
  - teacher-forced 下 CoT 正文 token 的 target probability 已接近 1，但首 token `Reverse` 的 NLL ≈ **9**。
  - greedy 生成输出 `Keep ...`、`Accelerate ...` 或直接 `.`，从未出现 `Reverse`。
- LoRA 过拟合 v1（LR 1e-5）：现象相同，只是正文记忆更差。LR 不是根因。

## 排查范围与结论

| 检查项 | 结果 |
|---|---|
| label mask 是否覆盖 CoT 文本、`<|cot_end|>`、`<|im_end|>` | 正确（样本 0 共 34 个 token） |
| 训练 prompt 是否泄漏 GT CoT | 未泄漏；训练与生成 prompt 前缀逐字节一致（1698 tokens） |
| tokenizer / `traj_token_ids` / 特殊 token id 是否对齐 | 对齐 |
| LoRA adapter 是否正确注入并生效 | 144 层，正文 NLL 从 5.04 降到 0.828 |
| 训练超参（LR、epoch、warmup、dropout） | v1 偏小，但 v2 已足够；非根因 |
| 是否 weight tying 导致 lm_head 行被覆盖 | 否，运行时 `emb.data_ptr() != lm_head.data_ptr()` |
| checkpoint 转换脚本是否破坏权重 | 否，`scripts/convert_checkpoint.py` 只改 config 和建软链接 |
| **`lm_head` 权重本身** | **8191 行全零，命中 GT 首 token** |

## 根因证据

### 1. checkpoint 中的零行

检查文件：

```
data/vla_kl/checkpoint -> /cloud/cloud-ssd2/data/models/Alpamayo-1.5-10B-A1-format
model-00004-of-00005.safetensors -> /cloud/cloud-ssd2/workspace/vla_sft/ckpt_a1/model-00004-of-00005.safetensors
```

```python
from safetensors import safe_open

with safe_open(
    "/cloud/cloud-ssd2/workspace/vla_sft/ckpt_a1/model-00004-of-00005.safetensors", "pt"
) as f:
    lm = f.get_tensor("vlm.lm_head.weight")

print(lm.shape, lm.dtype)                 # torch.Size([155697, 4096]) torch.bfloat16
block = lm[41097:49288]
print(block.abs().max().item())           # 0.0
print(int((block != 0).sum()))            # 0
print(lm[41096].abs().max().item())       # 0.640625
print(lm[49288].abs().max().item())       # 0.63671875
```

零行区间是连续的 `[41097, 49287]`，共 **8191** 行；前后相邻行正常。`embed_tokens` 没有任何零行。

零行覆盖的并不是什么罕见符号，而是普通英文 BPE token，例如：

```
41097 Ġspiral   41100 Ġdigging   42000 Ġbru      43000 ÐµÐ»Ñı
44000 .removeItem  45000 Blend   45695 Reverse   46000 cream
47000 ercicio   48000 Ġfrontier  49000 France    49286 .typ
49287 Ġfleeing  49292 Ġmove
```

因此这不是本任务特有的问题：**这个 checkpoint 对落在这 8191 个 id 上的任何词都无法生成**。

### 2. 5 条 GT 中被命中的不可学 token

| 样本（item_id 前缀） | 零行目标 token |
|---|---|
| `2eae596d` | `Reverse`(45695), ` steadily`(41971) |
| `c4c08465` | `Reverse`, ` steadily`, ` freight`(45117), ` lateral`(44469), ` maneuver`(44114) |
| `0aa8724f` | `Reverse`, ` parked`(42235) |
| `8e8c3ea7` | `Reverse`, ` ample`(41753) |
| `4f11732b` | `Reverse`, ` steadily`, ` parked` |

5 条样本的首 token 全部是 `Reverse`，全部不可学。

### 3. 运行时验证

- `Reverse` 的 token id 在运行时 tokenizer 中为 `45695`，与权重中的零行一致。
- base 与 LoRA 的 first-token logits 中，`Reverse` 都精确为 `0.000`，logit 变化量 `+0.000`；top-5 为 `Keep / Accelerate / ...`。
- 外层 `TrainableReasoningVLA` 的 `config.tie_word_embeddings` 显示 `True`，但真正执行 forward 的 `model.vlm`（`Qwen3VLForConditionalGeneration`，其 config 为 `tie_word_embeddings: false`）并不共享权重；实测 `embed_tokens.weight.data_ptr() != lm_head.weight.data_ptr()`，`tie_weights()` 不会把 embedding 拷回 lm_head。

### 4. 损失平台的算术解释

当 CoT 正文已完全记忆（target probability ≈ 1，贡献 ≈ 0）时，每个零行 token 的交叉熵为

```
CE = -log p_target = logsumexp(logits) - logit_target
   = logsumexp(logits) - 0 ≈ 9
```

5 条样本中平均有 2–5 个零行 token，label token 总数约 34–47，因此平均损失的下限约为 `2–5 × 9 / 34–47 ≈ 0.4–1.0`。实测 0.828 正好落在这个区间，说明模型已经把能学的部分全部背下来了。

### 5. 为什么 LoRA 无法绕过

- `recipes/alpamayo1_5_sft/models/lora.py:80-99`：`inject_lora` 先 `model.requires_grad_(False)`，再按名字后缀把匹配的 `nn.Linear` 替换为 `LoRALinear`。
- `recipes/alpamayo1_5_sft/configs/models/ar1_5_base.yaml:4-13`：`target_modules` 只有 `q_proj / k_proj / v_proj / o_proj`。
- `lm_head` 不在目标中、被冻结；且零行使 `logit = h · 0 = 0`，与 hidden state 无关。

即使在零行位置上对其他 token 存在梯度（`∂CE/∂logit_j = p_j`，会压低其他 token），也无法抬高 `Reverse` 的 logit，因为它的权重行不参与更新。

## 修复方案

### A. 修复或替换 checkpoint（推荐）

先确认上游 `nvidia/Alpamayo-1.5-10B` / `nvidia/Cosmos-Reason2-8B` 的对应行是否也为零。

- Cosmos tokenizer 与 Alpamayo 的 base 词表 id 一致：用 Cosmos tokenizer 解码 `45695` 同样得到 `Reverse`。若 Cosmos 的 `lm_head` 在这些行非零，可直接恢复：

```python
import torch
from safetensors.torch import load_file, save_file

lm = load_file("ckpt_a1/model-00004-of-00005.safetensors")["vlm.lm_head.weight"]
cosmos_lm = load_file("cosmos/model-00004-of-00005.safetensors")["lm_head.weight"]  # 前 151936 行

zero = torch.zeros(lm.shape[0], dtype=torch.bool)
zero[41097:49288] = True
lm[zero] = cosmos_lm.to(lm.dtype)[zero]

save_file({"vlm.lm_head.weight": lm}, "repaired-shard.safetensors")
```

然后把修好的权重放进独立的 checkpoint 目录（当前路径是共享 workspace 的软链接，不要在原地修改），并让 `model.checkpoint_path` 指向它。

- 若拿不到上游权重，也可以按 lm_head 非零行的行范数分布（均值约 `1.20`，标准差约 `0.15`）对零行随机初始化，再让训练去学。注意 `lm_head` 与 `embed_tokens` 并不语义对齐（同 id 行余弦相似度约 `-0.016`），直接把 embedding 拷过去只是可用的初始化，不是精确恢复。
- 同时建议向 NVIDIA 反馈该发布缺陷。

### B. 最小改动：把 `lm_head` 加入 LoRA（推荐用于继续 5 条样本实验）

`inject_lora` 的后缀匹配天然支持 `lm_head`（它是 `model.vlm` 的直接子模块）。在过拟合配置中覆盖：

```yaml
model:
  lora:
    target_modules: [q_proj, k_proj, v_proj, o_proj, lm_head]
```

- 零行的梯度 `∂CE/∂W_t = (p_t - 1)·h` 不为零，rank 8 下每个输出行是 8 维子空间中的向量，可以学出新的行。
- 额外参数约 `4096×8 + 155697×8 ≈ 1.29M`，可忽略。
- 注意：保存 adapter 后，评测脚本注入时也必须使用相同的 `target_modules`，否则 `lm_head` 的 delta 不会被加载。

### C. 全参数 SFT

官方 `configs/sft_base.yaml`（LR 1e-4，DeepSpeed zero2）会训练 `lm_head`，零行同样可以学出来。代价是 10B 全参需要多卡/DeepSpeed 环境。

### D. 临时绕过（只用于验证链路）

把 GT 开头换成零行之外的词，例如 `backward`（id `81196`）。这只适合验证数据/训练/评测链路，不建议作为长期方案：正文里 `parked`、`steadily`、`freight` 等常用词同样不可用。

### E. 评测方式

保留 `evaluate_record_split.py` 的生成式方向判定（正则 `\brevers(?:e|ing)\b|\bbackward\b|\bbacking\b`），不要只依赖 CoT NLL。存在零行 token 时，NLL 永远到不了 0，不能用它判断「是否学会」。

## 修复后的验收标准

1. `lm_head` 的 8191 行不再全零；
2. `Reverse` 在 base 或修好的模型上 first-token logit 非零；
3. 5 条样本过拟合后，验证 CoT 平均 NLL 可降到接近 0；
4. greedy 生成首 token 为 `Reverse`，`evaluate_record_split.py` 的方向判定为 reverse。

## 附录：诊断脚本

```python
# 1) 检查零行
from safetensors import safe_open

with safe_open(
    "/cloud/cloud-ssd2/workspace/vla_sft/ckpt_a1/model-00004-of-00005.safetensors", "pt"
) as f:
    lm = f.get_tensor("vlm.lm_head.weight")

zero_mask = lm.float().norm(dim=1) == 0
print("zero rows:", int(zero_mask.sum()))
idx = zero_mask.nonzero().flatten()
print("range:", int(idx.min()), int(idx.max()))

# 2) 检查 GT 中哪些 token 命中零行
import json
from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained("path/to/Cosmos-Reason2-8B")
rows = [
    json.loads(line)
    for line in open(
        ".training_outputs/confirmed_vla_kl_lora/"
        "five_sample_overfit_split/train/annotations.jsonl"
    )
]
for row in rows:
    text = row["final_content"]["ego_behavior_schema"]["effect_on_ego_behavior"]
    ids = tok(text, add_special_tokens=False).input_ids
    hits = [i for i in ids if 41097 <= i <= 49287]
    print(row["item_id"][:8], [(i, tok.convert_ids_to_tokens(i)) for i in hits])
```

运行环境：`recipes/alpamayo1_5_sft/a1_5_sft/bin/python`（系统 `python3` 没有安装 `safetensors`）。

## 后续

checkpoint 修复与重新训练后的结果见 [`REVERSE_COT_FORMAL_TRAINING_DIAGNOSIS.md`](REVERSE_COT_FORMAL_TRAINING_DIAGNOSIS.md)：5 条过拟合已成功，正式训练仍不输出 reverse，原因是训练预算不足（欠拟合）。
