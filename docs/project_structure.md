# Project Structure and Data Flow

本项目按“数据入口 -> 预处理/样本构建 -> 模型 -> 训练评估 -> 部署导出”的流水线组织。
顶层不再保留重复脚本，实际实现都在 `liubai/` 包内。

## Directory Layout

```text
.
├── liubai/
│   ├── pipelines/       # 可运行流程：数据转换、训练、迁移实验
│   ├── datasets/        # Dataset 与旧 Polar ECG 转换
│   ├── preprocessing/   # ECG/RRI 滤波、R 波与缺失心搏处理
│   ├── models/          # UNet、CNNLSTM 等模型定义
│   ├── training/        # 训练、验证、早停、指标与结果写入
│   ├── deployment/      # ONNX/RKNN 导出和 INT8 校准
│   └── visualization/   # Valence-Arousal 可视化
├── docs/                # 数据格式、实验报告与结构说明
├── results/             # 关键实验记录；运行生成的 txt 默认不提交
└── rknn/                # 部署产物
```

## Main Data Flow

```text
raw RRI CSV files under rri/
  -> liubai.pipelines.convert_rri_to_npy
  -> all_subjects_data.npy + all_subjects_data.json
  -> liubai.datasets.rr_interval.RRIntervalGroupDataset
  -> liubai.preprocessing ECG/RRI cleaning and windowing
  -> liubai.models.UNetClassifier1D
  -> liubai.pipelines.train_unet_loso
  -> results/LOSO_unet_*.txt + runs/LOSO_unet_*
```

## Deployment Flow

```text
all_subjects_data.npy
  -> liubai.pipelines.train_full_cnnlstm
  -> checkpoints/CNNLSTM_FULL_latest.pt
  -> liubai.deployment.export_onnx
  -> rknn/model_cnnlstm_full.onnx
  -> liubai.deployment.prepare_calib
  -> rknn/calib.txt + rknn/calib/*.npy
  -> liubai.deployment.build_rknn
  -> rknn/model_cnnlstm_full_int8.rknn
```

## Entry Points

推荐逐步切到模块形式：

```bash
python -m liubai.pipelines.convert_rri_to_npy
python -m liubai.pipelines.train_unet_loso
python -m liubai.deployment.export_onnx
```
