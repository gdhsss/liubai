# Liubai ECG/RRI Emotion Classification

本项目用于把实验采集得到的 RRI/ECG 数据整理成 `.npy` 数据集，并用 1D UNet 做跨被试 LOSO（Leave-One-Subject-Out）情绪分类训练。当前交接主线是 **RRI 四分类情绪识别**。

## 当前状态

- 主入口：`python -m liubai.pipelines.train_unet_loso`
- 当前训练数据：`all_subjects_data.npy`（本地生成文件，已被 `.gitignore` 忽略）
- 当前元数据：`all_subjects_data.json`
- 标签方案：`data_driven_rri_v1`
- 最新整理报告：`docs/emotion_4class_report.md`
- 部署产物：`rknn/model_cnnlstm_full.onnx`、`rknn/model_cnnlstm_full_int8.rknn`

`data/`、`rri/`、`llamac/` 是本地原始数据目录，不再提交机器相关的绝对路径软链接。接手人需要把数据放到这些目录，或在运行脚本时通过参数指定路径。

## 环境依赖

建议使用 Python 3.10+。核心依赖如下：

```bash
pip install numpy pandas scipy matplotlib torch tensorboard
```

可选依赖：

```bash
pip install onnx onnxruntime
```

RKNN 转换需要另外安装 `rknn-toolkit2`，通常建议单独建环境。

## 目录说明

```text
.
├── liubai/
│   ├── pipelines/                 # 数据转换、训练、迁移实验主流程
│   ├── datasets/                  # RRI/ECG Dataset 与旧数据转换
│   ├── preprocessing/             # ECG 滤波、R 波检测、RR 缺失心搏处理
│   ├── models/                    # UNet、CNNLSTM
│   ├── training/                  # 训练、验证、早停、混淆矩阵与汇总
│   ├── deployment/                # ONNX/RKNN 导出、INT8 校准
│   └── visualization/             # Valence/Arousal 可视化
├── docs/                          # 数据格式、实验报告、项目结构说明
├── results/                       # 保留的关键实验说明，运行生成的 txt 不提交
└── rknn/                          # ONNX/RKNN 部署产物
```

更完整的结构与数据流说明见 `docs/project_structure.md`。

## 数据流

```text
rri/*_RRI.csv
  -> liubai.pipelines.convert_rri_to_npy
  -> all_subjects_data.npy + all_subjects_data.json
  -> liubai.datasets.rr_interval.RRIntervalGroupDataset
  -> liubai.preprocessing 清洗、插值、窗口切片、归一化
  -> liubai.models.UNetClassifier1D
  -> liubai.pipelines.train_unet_loso
  -> results/LOSO_unet_*.txt + runs/LOSO_unet_*
```

## 数据格式

当前训练入口默认读取 `all_subjects_data.npy`，数组列含义为：

```text
subject_id, rri_ms, label, segment_id
```

对应的 `all_subjects_data.json` 会记录来源目录、标签模式、标签映射、类别计数和每个源 CSV 的统计信息。训练脚本会自动读取同名 `.json` 元数据。

当前四分类标签来自 `liubai.pipelines.convert_rri_to_npy`：

```text
0: 综合（愉悦/兴奋/放松/平静/低落）
1: 悲伤
2: 恐惧愤怒
3: 疲惫紧张
```

注意：这是当前 RRI 窗口混淆搜索后的可分性优先方案。若只想复现实验中整体 accuracy-max 的强不均衡设置，可改用 `accuracy_max_rri_v2`；若强调传统 valence-arousal 语义，可改用 `va`。详见 `docs/emotion_4class_report.md`。

## 常用流程

### 1. 从 RRI CSV 重新生成数据

```bash
python -m liubai.pipelines.convert_rri_to_npy \
  --rri-dir rri \
  --label-mode emotion_4class \
  --label-scheme data_driven_rri_v1 \
  --output all_subjects_data.npy
```

脚本会同时生成 `all_subjects_data.json`。

### 2. 训练 UNet LOSO 四分类

```bash
python -m liubai.pipelines.train_unet_loso
```

常用可调参数：

```bash
python -m liubai.pipelines.train_unet_loso \
  --num-classes 4 \
  --group-size 60 \
  --window-seconds 60 \
  --stride-seconds 30 \
  --epochs 300 \
  --base-channels 4 \
  --hidden-dim 8 \
  --dropout 0.5 \
  --early-stop-metric balanced_acc \
  --class-weight-power 0.25
```

默认训练启用 `class_weight_power=0.25` 的轻量加权交叉熵，不再默认
启用 class-balanced sampler，避免采样和 loss 双重补偿后模型偏向少数类。
若需要实验重采样，可额外传 `--balanced-sampler`。若只想复现实验中
不加权的 accuracy-max 设置，可传
`--class-weight-power 0 --early-stop-metric acc`。

输出：

- `results/LOSO_unet_*.txt`
- `runs/LOSO_unet_*`

这些都是运行产物，默认不提交。

### 3. 查看 TensorBoard

```bash
tensorboard --logdir=runs
```

### 4. CNNLSTM 全量训练与 RKNN 导出

这条链路用于已有部署产物维护，不是当前四分类主线：

```bash
python -m liubai.pipelines.train_full_cnnlstm
python -m liubai.deployment.export_onnx --checkpoint checkpoints/CNNLSTM_FULL_latest.pt --onnx-output rknn/model_cnnlstm_full.onnx
python -m liubai.deployment.prepare_calib --checkpoint checkpoints/CNNLSTM_FULL_latest.pt
python -m liubai.deployment.build_rknn --onnx rknn/model_cnnlstm_full.onnx --dataset rknn/calib.txt --output rknn/model_cnnlstm_full_int8.rknn
```

当前 Dataset 不再输出 `sdnn/rmssd` 字段，ONNX/RKNN 辅助脚本会在 62 维部署输入末尾补 2 个 0 作为兼容占位。

## 交接注意事项

- 不要提交 `runs/`、`checkpoints/`、`__pycache__/`、`results/*.txt`、`rknn/calib/` 等运行产物。
- `all_subjects_data.npy` 和 `llamac_ppg_rri_data.npy` 体积较大且可由脚本再生成，默认不提交。
- `all_subjects_data.json` 是当前数据集配置的关键说明，建议随代码保留。
- `data/`、`rri/`、`llamac/` 为本地数据入口。接手人若目录名不同，请使用脚本参数指定。
- `train_ctm.py` 已移除：它依赖仓库外的 Continuous Thought Machine 项目，并且与当前 Dataset 输出接口不一致。

## 快速检查

```bash
python -m compileall -q liubai
python -m liubai.pipelines.train_unet_loso --epochs 1
```

第二条会真正跑一轮 LOSO 训练，耗时取决于机器和数据规模。交接前若只检查语法，可执行第一条。
