import os
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from scipy.signal import find_peaks
from ecg_filter import preprocess_ecg, interpolate_missing_beats


class RRIntervalGroupDataset(Dataset):
    """
    RR间期分组数据集，用于LOSO交叉验证。

    从 all_subjects_data.npy（列：subject_id, ecg, label）读取数据，
    将每个被试的ECG信号按标签连续段分割，再按滑动窗口（window_seconds + stride_seconds）
    切窗，在每个窗口内做带通滤波 + R波检测 + 指数插值修复缺失心搏，
    提取 RR 间期后截取前 group_size 个作为一个样本，并计算该窗口的 SDNN、RMSSD。
    """
    def __init__(self, npy_path, group_size=60, window_seconds=60, stride_seconds=30,
                 sampling_rate=130, normalize=True,
                 min_distance=0.4, prominence=0.5,
                 rr_min=300.0, rr_max=2000.0,
                 zscore_normalize=True):
        """
        Parameters:
        -----------
        npy_path : str
            all_subjects_data.npy 文件路径，列顺序为 [subject_id, ecg, valence, arousal]
        group_size : int
            每个样本保留的 RR 间期数量（从窗口内截取前 group_size 个），默认 60
        window_seconds : int
            每个时间窗口的长度（秒），默认 60
        stride_seconds : int or float
            滑动窗口步长（秒），默认 30，即窗口重叠 30 秒以增加样本量
        sampling_rate : int
            ECG 采样率（Hz），默认 130
        normalize : bool
            是否对 RR 间期进行 Min-Max 归一化（以 rr_min/rr_max 为范围），默认 True
        min_distance : float
            R 波峰值检测最小间距（秒），默认 0.4
        prominence : float
            R 波峰值突出度阈值，默认 0.5
        rr_min : float
            RR 间期生理下限（ms），低于此值视为伪迹，默认 300 ms
        rr_max : float
            RR 间期生理上限（ms），高于此值触发缺失心搏插值，默认 2000 ms
        zscore_normalize : bool
            是否在 Min-Max 之后再对每个被试的 RR 序列做 z-score 标准化，
            使用该被试所有样本的均值和标准差，消除跨被试心率基线差异，默认 True
        """
        self.group_size = group_size
        self.window_size = int(window_seconds * sampling_rate)
        self.stride_samples = int(stride_seconds * sampling_rate)
        self.sampling_rate = sampling_rate
        self.normalize = normalize
        self.min_distance = int(sampling_rate * min_distance)
        self.prominence = prominence
        self.rr_min = rr_min
        self.rr_max = rr_max
        self.zscore_normalize = zscore_normalize

        # 存放所有样本: rr_array[group_size,], label, subject_id, sdnn, rmssd
        self.rr_groups = []
        self.labels = []
        self.subject_ids_per_sample = []


        # 被试ID列表（去重，保持顺序）
        self.subject_ids = []

        # 每个被试对应的样本索引范围
        self._subject_index_map = {}

        # 每个被试的 z-score 统计量（均值、标准差），用于推理时复现归一化
        self.subject_zscore_stats = {}

        arr = np.load(npy_path)          # (N, 3): subject_id, ecg, label
        unique_subs = sorted(np.unique(arr[:, 0]).astype(int))

        for sub_idx, raw_sub_id in enumerate(unique_subs):
            mask = arr[:, 0] == raw_sub_id
            sub_arr = arr[mask]           # 该被试所有行
            ecg_data = sub_arr[:, 1].astype(np.float32)
            labels   = sub_arr[:, 2].astype(np.int64)

            start_idx = len(self.rr_groups)
            self._process_subject(ecg_data, labels, sub_idx)
            end_idx = len(self.rr_groups)

            # 对本被试所有样本做 z-score 归一化（在 Min-Max 之后）
            if self.zscore_normalize and end_idx > start_idx:
                sub_rr = np.array(self.rr_groups[start_idx:end_idx], dtype=np.float32)
                mean = sub_rr.mean()
                std  = sub_rr.std() + 1e-8
                self.subject_zscore_stats[sub_idx] = (float(mean), float(std))
                for i in range(start_idx, end_idx):
                    self.rr_groups[i] = (self.rr_groups[i] - mean) / std

            self.subject_ids.append(sub_idx)
            self._subject_index_map[sub_idx] = list(range(start_idx, end_idx))

            print(f"  被试 {raw_sub_id} (sub_idx={sub_idx}): {end_idx - start_idx} 个样本")

        # 转为numpy数组提升访问效率
        self.rr_groups = np.array(self.rr_groups, dtype=np.float32)
        self.labels = np.array(self.labels, dtype=np.int64)
        self.subject_ids_per_sample = np.array(self.subject_ids_per_sample, dtype=np.int64)


        print(f"\n数据集总计: {len(self)} 个样本, {len(self.subject_ids)} 个被试")
        # 打印每类标签的数量
        unique, counts = np.unique(self.labels, return_counts=True)
        for u, c in zip(unique, counts):
            print(f"  标签 {u}: {c} 个样本")

    def _process_subject(self, ecg_data, label_1d, sub_idx):
        """
        处理单个被试数据：
        1. 按标签将 ECG 切成连续段
        2. 每段内按 window_size 切成固定时长窗口
        3. 每窗口：带通滤波 → R 波检测 → RR 间期 → 指数插值修复 → 取前 group_size 个
        """

        change_points = np.where(np.diff(label_1d) != 0)[0] + 1
        boundaries = np.concatenate(([0], change_points, [len(label_1d)]))

        for i in range(len(boundaries) - 1):
            seg_start = boundaries[i]
            seg_end   = boundaries[i + 1]
            seg_label = int(label_1d[seg_start])
            seg_ecg   = ecg_data[seg_start:seg_end]

            # 滑动窗口：步长 stride_samples，窗口长 window_size
            n_windows = max(0, (len(seg_ecg) - self.window_size) // self.stride_samples + 1)
            for w in range(n_windows):
                start = w * self.stride_samples
                win_ecg = seg_ecg[start:start + self.window_size]

                # 带通 + 陷波滤波
                win_ecg = preprocess_ecg(win_ecg, sampling_rate=self.sampling_rate,
                                         apply_notch=True)

                # R 波检测
                if len(win_ecg) < self.min_distance:
                    continue
                peaks, _ = find_peaks(win_ecg,
                                      distance=self.min_distance,
                                      prominence=self.prominence)
                if len(peaks) < 2:
                    continue

                # 计算 RR 间期（毫秒）
                rr_raw = (np.diff(peaks) / self.sampling_rate) * 1000

                # 指数插值修复缺失/伪迹心搏
                rr_intervals = interpolate_missing_beats(rr_raw,
                                                         rr_min=self.rr_min,
                                                         rr_max=self.rr_max)

                # 窗口内有效 RR 不足 group_size 时丢弃
                if len(rr_intervals) < self.group_size:
                    continue

                # 截取前 group_size 个（用于序列输入）
                rr_group_raw = rr_intervals[:self.group_size].copy()

                # 在归一化前计算 SDNN、RMSSD（单位：ms）
                sdnn = float(np.std(rr_group_raw))
                if len(rr_group_raw) > 1:
                    successive_diffs = np.diff(rr_group_raw)
                    rmssd = float(np.sqrt(np.mean(successive_diffs ** 2)))
                else:
                    rmssd = 0.0

                # 归一化 RR：用生理上下限做 Min-Max
                if self.normalize:
                    rr_group = (rr_group_raw - self.rr_min) / (self.rr_max - self.rr_min + 1e-8)
                else:
                    rr_group = rr_group_raw

                self.rr_groups.append(rr_group)
                self.labels.append(seg_label)
                self.subject_ids_per_sample.append(sub_idx)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return {
            'rr_intervals': torch.from_numpy(self.rr_groups[idx]).float(),
            'label': int(self.labels[idx]),
            'subject_id': int(self.subject_ids_per_sample[idx]),
        }

    def get_subject_indices(self, subject_id):
        """返回指定被试的所有样本索引"""
        return self._subject_index_map.get(subject_id, [])

    def get_all_subject_ids(self):
        """返回所有被试ID列表"""
        return list(self.subject_ids)


