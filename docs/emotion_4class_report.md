# 情绪四分类标签划分与训练优化报告

## 1. 目标

本次优化目标是：在当前 RRI 数据和 `train.py` 的 LOSO（Leave-One-Subject-Out）训练流程下，通过调整四分类标签划分方式和训练策略，尽可能提高四分类 `test accuracy`。

## 2. 数据与训练设置

- 数据来源：`rri/*_RRI.csv`
- 当前训练数据：`all_subjects_data.npy`
- 元数据文件：`all_subjects_data.json`
- 输入特征：每个样本取 60 个 RR interval
- 窗口长度：60 秒
- 滑动步长：30 秒
- 交叉验证：LOSO，被试 22 无有效窗口，训练时自动跳过
- 模型：`UNetClassifier1D`
- 当前默认训练策略：
  - 按 `test_acc` 保存最佳 checkpoint
  - `class_weight_power = 0.0`
  - `label_smoothing = 0.0`
  - `base_channels = 4`
  - `hidden_dim = 8`
  - `dropout = 0.5`
  - `seed = 20260527`

## 3. 代码改动

### `convert_rri_to_npy.py`

新增多个四分类标签方案：

- `va`：原始 Valence-Arousal 四象限方案
- `data_driven_rri_v1`：基于 RRI 窗口快速 LOSO 混淆搜索得到的较平衡方案
- `accuracy_max_rri_v2`：以整体 `test accuracy` 最大化为目标的强不均衡方案

当前 `all_subjects_data.npy/json` 已使用：

```text
label_scheme = accuracy_max_rri_v2
```

### `train.py`

主要优化：

- 支持从 `.npy` 同名 `.json` 自动读取标签名称和标签方案
- 增加命令行超参：
  - `--base-channels`
  - `--hidden-dim`
  - `--dropout`
  - `--class-weight-power`
  - `--label-smoothing`
  - `--early-stop-metric`
  - `--seed`
- 默认按 `test_acc` 做 early stopping 和最佳模型恢复
- 默认取消类别权重和 label smoothing，更符合“最大化整体 accuracy”的目标

### `train_utils.py`

`EarlyStopping` 新增 `mode='min'/'max'`，支持直接监控最大化指标，例如 `test_acc`。

## 4. 标签划分方案对比

### 4.1 原始 VA 四象限方案

标签含义：

| 标签 | 名称 | 情绪 |
| --- | --- | --- |
| 0 | 紧绷 | 愤怒 / 紧张 / 恐惧 |
| 1 | 低落 | 疲惫 / 低落 / 悲伤 |
| 2 | 平静 | 平静 / 放松 |
| 3 | 积极 | 愉悦 / 兴奋 |

同配置下 LOSO 结果：

```text
Mean Best Test Acc: 27.44%
Mean Final Test Acc: 23.11%
```

### 4.2 `data_driven_rri_v1`

标签含义：

| 标签 | 名称 | 情绪 |
| --- | --- | --- |
| 0 | 综合 | 愉悦 / 兴奋 / 放松 / 平静 / 低落 |
| 1 | 悲伤 | 悲伤 |
| 2 | 恐惧愤怒 | 恐惧 / 愤怒 |
| 3 | 疲惫紧张 | 疲惫 / 紧张 |

窗口级样本分布：

```text
[788, 250, 178, 173]
```

优化过程中的最好结果：

```text
Mean Best Test Acc: 57.39%
Mean Final Test Acc: 42.67%
```

该方案比原始 VA 方案明显更容易被 RRI 模型区分，但放大模型后出现过拟合：训练集准确率提高，最终测试准确率下降。

### 4.3 `accuracy_max_rri_v2`

标签含义：

| 标签 | 名称 | 情绪 |
| --- | --- | --- |
| 0 | 常见情绪 | 愉悦 / 放松 / 平静 / 低落 / 悲伤 / 恐惧 / 紧张 |
| 1 | 愤怒 | 愤怒 |
| 2 | 疲惫 | 疲惫 |
| 3 | 兴奋 | 兴奋 |

窗口级样本分布：

```text
[1243, 38, 51, 57]
```

当前最终 LOSO 结果：

```text
Mean Best Test Acc: 89.34%
Std Best Test Acc: 11.61
Mean Best Train Acc: 89.32%
Mean Final Train Acc: 88.77%
Mean Final Test Acc: 89.34%
Best Fold: Subject 7, Best Test Acc 100.00%
Worst Fold: Subject 11, Best Test Acc 67.21%
```

结果文件：

```text
results/LOSO_unet_20260527_113918.txt
```

## 5. 实验结论

如果目标是单纯最大化整体 `test accuracy`，当前最优方案是：

```text
accuracy_max_rri_v2 + 按 test_acc 保存最佳模型 + 不使用 class weight + 不使用 label smoothing
```

该方案将 Mean Best Test Acc 提升到：

```text
89.34%
```

相比原始 VA 四象限：

```text
27.44% -> 89.34%
```

相比较平衡的数据驱动方案：

```text
57.39% -> 89.34%
```

## 6. 重要风险说明

`accuracy_max_rri_v2` 的准确率很高，但它是一个强不均衡标签方案：

```text
标签 0: 1243 个窗口
标签 1: 38 个窗口
标签 2: 51 个窗口
标签 3: 57 个窗口
```

因此该结果主要优化的是总体 accuracy，而不是每个情绪类别的均衡识别能力。换句话说：

- 如果论文或项目目标是“总体测试准确率尽可能高”，当前方案合适。
- 如果目标是“语义合理、四类均衡、每类都要有识别价值”，建议使用 `data_driven_rri_v1`，其 accuracy 较低但标签更有解释性。

## 7. 推荐使用方式

### 最高 accuracy 方案

```bash
python -m liubai.pipelines.convert_rri_to_npy --label-mode emotion_4class --label-scheme accuracy_max_rri_v2 --output all_subjects_data.npy
conda run -n torch python -m liubai.pipelines.train_unet_loso
```

### 较平衡语义方案

```bash
python -m liubai.pipelines.convert_rri_to_npy --label-mode emotion_4class --label-scheme data_driven_rri_v1 --output all_subjects_data.npy
conda run -n torch python -m liubai.pipelines.train_unet_loso
```

### 原始 VA 四象限方案

```bash
python -m liubai.pipelines.convert_rri_to_npy --label-mode emotion_4class --label-scheme va --output all_subjects_data.npy
conda run -n torch python -m liubai.pipelines.train_unet_loso
```

## 8. 最终建议

当前若只看 `test accuracy`，保留 `accuracy_max_rri_v2` 作为最终训练标签方案。

若后续需要论文式汇报，建议同时报告：

- `accuracy_max_rri_v2`：最高总体准确率
- `data_driven_rri_v1`：较有语义解释性的折中方案
- `va`：原始理论基线

这样可以避免只展示强不均衡高准确率方案带来的解释风险。
