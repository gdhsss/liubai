多模态生理信号与行为数据整合数据集 (Integrated Physio-Behavioral Dataset)

1. 项目概述本项目旨在整合多名被试的生理传感器数据（PPG 与 Polar ECG）与行为实验日志。数据已经过清洗、时间对齐，并打上了实验状态（State Label）及主观情绪评分（Valence/Arousal）标签。
主要处理逻辑：
- 时间对齐：统一基于 HH:MM:SS.mmm 时间戳进行毫秒级对齐。
- 数据清洗：保留了生理设备的所有原始波形数据（未进行滤波处理，仅做对齐）。
- 标签映射：根据行为日志中的事件时间戳，将数据切分为不同的实验阶段（Epochs）。

2. 文件结构说明数据文件夹包含以下内容：PlaintextData_Folder/
├── all_subjects_ppg_integrated.pkl      # [核心] 所有被试 PPG 数据汇总 (Pickle格式)
├── all_subjects_polar_integrated.pkl    # [核心] 所有被试 Polar 数据汇总 (Pickle格式)
├── behavioral_data_cleaned.csv          # 原始行为数据索引表
│
├── Subject_03_Processed/                # 单个被试的独立数据文件夹
│   ├── subject3_PPG_labeled.csv         # 该被试的带标签 PPG 数据 (CSV)
│   └── subject3_Polar_labeled.csv       # 该被试的带标签 Polar 数据 (CSV)
├── Subject_10_Processed/
│   ...
└── ...
3. 实验状态标签 (State Labels)数据中的 state_label 列包含以下 6 种状态。注意：进行特征提取时，建议过滤掉 Transition 状态。

标签名称            含义                对应行为事件区间
Baseline        基线静息期              time_baseline -->time_valence_base
Video_Rest      观看视频 (休息组)       rest_time_media_player -->rest_time_valence_video
Task_Rest       静息任务 (休息组)       time_instruction_rest --> rest_time_valence_task
Video_Breathe   观看视频 (呼吸组)       breathe_time_media_player --> breathe_time_valence_video
Task_Breathe    呼吸训练 (呼吸组)       time_instruction_task --> breathe_time_valence_task
Transition      过渡/无任务期           上述区间之外的所有时间段

4. 数据字典 (Data Dictionary)
4.1. PPG 数据汇总表 (all_subjects_ppg_integrated.pkl)该文件包含脉搏波及相关指标。
列名 (Column)               说明
subject_id              被试编号 (如 3, 10, 11...)
Timepoint               对齐后的绝对时间戳 (统一归一化到 1900-01-01)
Time_Point              原始设备记录的时间字符串
AC_Data[关键]           原始光电容积脉搏波 (范围 -128~127)
Heart_Rate              设备内置算法计算的心率
SpO2                    血氧饱和度
SDNN, RMSSD             设备内置的 HRV 指标 (建议使用原始波形重新计算)
state_label             当前时刻的实验状态 (见第3节)
valence                 该阶段结束后对应的主观愉悦度评分 (1-9)
arousal                 该阶段结束后对应的主观唤醒度评分 (1-9)

4.2. Polar 数据汇总表 (all_subjects_polar_integrated.pkl)该文件包含心电数据。

列名 (Column)              说明
subject_idI             被试编号
time                    原始设备记录的时间，UNIX epoch in nanoseconds
Timepoint               对齐后的绝对时间戳
ecg[关键]               原始心电信号 (mV)
hr实时心率              (仅在特定行有值，其余为 NaN)
rr                      RR 间期 (仅在检测到 R 波时有值，其余为 NaN)
state_label             当前时刻的实验状态
valenceFloat            主观愉悦度评分
arousalFloat            主观唤醒度评分

5. 如何在 Python 中使用由于数据量较大且包含时间对象，推荐使用 pandas 直接读取 .pkl 文件。

import pandas as pd

# 1. 读取数据
df_ppg = pd.read_pickle('all_subjects_ppg_integrated.pkl')
df_polar = pd.read_pickle('all_subjects_polar_integrated.pkl')

# 2. 检查数据概况
print(df_ppg.head())

# 3. 示例：提取 "Task_Breathe" (呼吸训练) 阶段的所有数据
breathe_data = df_ppg[df_ppg['state_label'] == 'Task_Breathe']

# 4. 示例：按被试和状态计算心率均值
summary = df_ppg.groupby(['subject_id', 'state_label'])['Heart_Rate'].mean()
print(summary)
