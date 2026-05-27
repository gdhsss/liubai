# Liubai ECG/RRI Emotion Classification

本项目用于把实验采集得到的 RRI/ECG 数据整理成 `.npy` 数据集，并用 1D UNet 做跨被试 LOSO（Leave-One-Subject-Out）情绪分类训练。当前交接主线是 **RRI 四分类情绪识别**。

## 当前状态

- 主入口：`python train.py`
- 当前训练数据：`all_subjects_data.npy`（本地生成文件，已被 `.gitignore` 忽略）
- 当前元数据：`all_subjects_data.json`
- 标签方案：`accuracy_max_rri_v2`
- 最新整理报告：`情绪四分类优化报告.md`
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
├── convert_rri_to_npy.py          # RRI CSV -> all_subjects_data.npy/json
├── rr_dataloader.py               # RRI/ECG 数据切窗、归一化、PyTorch Dataset
├── train.py                       # 当前主训练脚本：UNet LOSO 四分类
├── train_utils.py                 # 训练、验证、早停、结果汇总工具
├── unet.py                        # 1D UNet 分类模型
├── models.py                      # CNNLSTM 模型，用于旧全量训练/部署链路
├── train_full.py                  # CNNLSTM 全量训练 checkpoint
├── export_onnx.py                 # CNNLSTM checkpoint -> ONNX
├── build_rknn.py                  # ONNX -> RKNN
├── prepare_calib.py               # RKNN INT8 校准样本生成
├── convert_llamac_ppg_to_npy.py   # LLaMAC/KITECH PPG 数据转换实验脚本
├── data.py                        # 早期 Polar ECG 二分类数据转换脚本
├── plot_va.py                     # Valence/Arousal 分布可视化
├── datareadme.md                  # 原始生理/行为数据格式说明
└── results/                       # 保留的关键实验说明，运行生成的 txt 不提交
```

## 数据格式

当前 `train.py` 默认读取 `all_subjects_data.npy`，数组列含义为：

```text
subject_id, rri_ms, label, segment_id
```

对应的 `all_subjects_data.json` 会记录来源目录、标签模式、标签映射、类别计数和每个源 CSV 的统计信息。训练脚本会自动读取同名 `.json` 元数据。

当前四分类标签来自 `convert_rri_to_npy.py`：

```text
0: 常见情绪（愉悦/放松/平静/低落/悲伤/恐惧/紧张）
1: 愤怒
2: 疲惫
3: 兴奋
```

注意：这是以整体 test accuracy 为目标的强不均衡方案。若交接后的研究目标更强调语义解释和类别均衡，可改用 `data_driven_rri_v1` 或 `va`，详见 `情绪四分类优化报告.md`。

## 常用流程

### 1. 从 RRI CSV 重新生成数据

```bash
python convert_rri_to_npy.py \
  --rri-dir rri \
  --label-mode emotion_4class \
  --label-scheme accuracy_max_rri_v2 \
  --output all_subjects_data.npy
```

脚本会同时生成 `all_subjects_data.json`。

### 2. 训练 UNet LOSO 四分类

```bash
python train.py
```

常用可调参数：

```bash
python train.py \
  --num-classes 4 \
  --group-size 60 \
  --window-seconds 60 \
  --stride-seconds 30 \
  --epochs 300 \
  --base-channels 4 \
  --hidden-dim 8 \
  --dropout 0.5
```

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
python train_full.py
python export_onnx.py --checkpoint checkpoints/CNNLSTM_FULL_latest.pt --onnx-output rknn/model_cnnlstm_full.onnx
python prepare_calib.py --checkpoint checkpoints/CNNLSTM_FULL_latest.pt
python build_rknn.py --onnx rknn/model_cnnlstm_full.onnx --dataset rknn/calib.txt --output rknn/model_cnnlstm_full_int8.rknn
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
python -m compileall -q train.py train_utils.py rr_dataloader.py unet.py convert_rri_to_npy.py
python train.py --epochs 1
```

第二条会真正跑一轮 LOSO 训练，耗时取决于机器和数据规模。交接前若只检查语法，可执行第一条。
