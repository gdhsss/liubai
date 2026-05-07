# LOSO 消融实验结果汇总

## 1. 实验来源

- `results/LOSO_full_20260327_175227.txt`
- `results/LOSO_no_cnn_20260327_175442.txt`
- `results/LOSO_no_lstm_20260327_175653.txt`

## 2. 整体结果对比

| 实验文件 | 模型变体 | 结构说明 | Mean Best Test Acc | 相对 Full | Mean Avg Test Acc | Std Best Test Acc | Mean Best Test Loss | Mean Best Train Acc | Best Fold | Worst Fold |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `LOSO_full_20260327_175227.txt` | `full` | CNN + UniLSTM + HRV | 73.06% | 0.00% | 64.74% | 10.93 | 0.4930 | 71.29% | Subject 21 (95.65%) | Subject 13 (56.52%) |
| `LOSO_no_cnn_20260327_175442.txt` | `no_cnn` | UniLSTM + HRV | 67.30% | -5.76% | 61.66% | 9.81 | 0.5629 | 65.29% | Subject 1 (83.33%) | Subject 0 (41.67%) |
| `LOSO_no_lstm_20260327_175653.txt` | `no_lstm` | CNN + GlobalPool + HRV | 73.63% | +0.57% | 67.25% | 12.08 | 0.5140 | 70.84% | Subject 21 (95.65%) | Subject 24 (52.17%) |

## 3. 各 Subject 的 Best Test Acc 对比

| Subject | Full | No CNN | No LSTM | 最优模型 |
| --- | --- | --- | --- | --- |
| 0 | 79.17% | 41.67% | 83.33% | No LSTM |
| 1 | 83.33% | 83.33% | 83.33% | 并列 |
| 2 | 58.33% | 58.33% | 54.17% | Full / No CNN |
| 3 | 78.26% | 73.91% | 78.26% | Full / No LSTM |
| 4 | 69.57% | 65.22% | 65.22% | Full |
| 5 | 73.91% | 78.26% | 82.61% | No LSTM |
| 6 | 65.22% | 65.22% | 69.57% | No LSTM |
| 7 | 70.83% | 66.67% | 75.00% | No LSTM |
| 8 | 78.26% | 73.91% | 86.96% | No LSTM |
| 9 | 75.00% | 62.50% | 83.33% | No LSTM |
| 10 | 58.33% | 62.50% | 58.33% | No CNN |
| 11 | 75.00% | 58.33% | 66.67% | Full |
| 12 | 66.67% | 58.33% | 58.33% | Full |
| 13 | 56.52% | 56.52% | 69.57% | No LSTM |
| 14 | 91.67% | 75.00% | 87.50% | Full |
| 15 | 78.26% | 82.61% | 78.26% | No CNN |
| 16 | 84.21% | 73.68% | 89.47% | No LSTM |
| 17 | 56.52% | 56.52% | 65.22% | No LSTM |
| 18 | 78.95% | 78.95% | 84.21% | No LSTM |
| 19 | 78.26% | 69.57% | 60.87% | Full |
| 20 | 78.26% | 69.57% | 73.91% | Full |
| 21 | 95.65% | 82.61% | 95.65% | Full / No LSTM |
| 22 | 87.50% | 66.67% | 87.50% | Full / No LSTM |
| 23 | 58.33% | 70.83% | 58.33% | No CNN |
| 24 | 65.22% | 60.87% | 52.17% | Full |
| 25 | 58.33% | 58.33% | 66.67% | No LSTM |

## 4. 简要结论

- 从 `Mean Best Test Acc` 看，`no_lstm` 为 73.63%，略高于 `full` 的 73.06%，高出 0.57 个百分点。
- `no_cnn` 下降最明显，`Mean Best Test Acc` 相比 `full` 低 5.76 个百分点，说明 CNN 分支对整体性能贡献较大。
- 按 Subject 统计，`no_lstm` 单独最优 11 次，`full` 单独最优 7 次，`no_cnn` 单独最优 3 次，另有 5 个 Subject 出现并列最优。
