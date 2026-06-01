import os
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from scipy.signal import find_peaks
from liubai.preprocessing.ecg_filter import preprocess_ecg, interpolate_missing_beats


class RRIntervalGroupDataset(Dataset):
    """
    RR间期分组数据集，用于LOSO交叉验证。

    从 all_subjects_data.npy 读取数据，支持两种输入：
    1. ECG 波形格式：列为 subject_id, ecg, label。
    2. 已提取 RR 格式：列为 subject_id, rri_ms, label，可选第 4 列 segment_id。

    ECG 格式会先做滤波和 R 波检测；RR 格式会直接按时间窗切分 RR 间期。
    """
    def __init__(self, npy_path, group_size=60, window_seconds=60, stride_seconds=30,
                 sampling_rate=130, normalize=True,
                 min_distance=0.4, prominence=0.5,
                 rr_min=300.0, rr_max=2000.0,
                 zscore_normalize=True,
                 data_mode='auto',
                 drop_unlabeled=True):
        """
        Parameters:
        -----------
        npy_path : str
            all_subjects_data.npy 文件路径。支持 [subject_id, ecg, label] 或
            [subject_id, rri_ms, label, segment_id]。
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
        data_mode : {'auto', 'ecg', 'rri'}
            输入数据类型。auto 会根据第二列数值范围推断：中位数大于 50 视为
            RR 毫秒值，否则视为 ECG 波形。
        drop_unlabeled : bool
            是否跳过 label < 0 的静息 baseline 样本，默认 True。跳过只影响
            监督训练样本生成；RRI 模式下这些样本仍会用于每个被试的 baseline
            归一化。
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
        self.drop_unlabeled = drop_unlabeled
        if data_mode not in {'auto', 'ecg', 'rri'}:
            raise ValueError("data_mode must be one of {'auto', 'ecg', 'rri'}")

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

        arr = np.load(npy_path)          # (N, 3+): subject_id, signal_or_rr, label, ...
        if arr.ndim != 2 or arr.shape[1] < 3:
            raise ValueError(
                f'Expected a 2D array with at least 3 columns, got shape {arr.shape}'
            )

        self.data_mode = self._infer_data_mode(arr, data_mode)
        print(f'  数据输入模式: {self.data_mode}')

        unique_subs = sorted(np.unique(arr[:, 0]).astype(int))

        for sub_idx, raw_sub_id in enumerate(unique_subs):
            subject_id = int(raw_sub_id)
            mask = arr[:, 0] == raw_sub_id
            sub_arr = arr[mask]           # 该被试所有行
            signal_or_rr = sub_arr[:, 1].astype(np.float32)
            labels = sub_arr[:, 2].astype(np.int64)
            segment_ids = sub_arr[:, 3].astype(np.int64) if (
                self.data_mode == 'rri' and sub_arr.shape[1] >= 4
            ) else None
            labeled_mask = labels >= 0
            baseline_rr = signal_or_rr[~labeled_mask] if self.data_mode == 'rri' else None
            if self.drop_unlabeled:
                signal_or_rr = signal_or_rr[labeled_mask]
                labels = labels[labeled_mask]
                if segment_ids is not None:
                    segment_ids = segment_ids[labeled_mask]

            start_idx = len(self.rr_groups)
            if self.data_mode == 'rri':
                self._process_subject_rri(signal_or_rr, labels, subject_id, segment_ids)
            else:
                self._process_subject_ecg(signal_or_rr, labels, subject_id)
            end_idx = len(self.rr_groups)

            # 对本被试所有样本做 z-score 归一化（在 Min-Max 之后）。
            # RRI 模式优先使用 label=-1 的静息段作为该被试 baseline。
            if self.zscore_normalize and end_idx > start_idx:
                baseline_stats = (
                    self._baseline_stats_from_rr(baseline_rr)
                    if self.data_mode == 'rri' and baseline_rr is not None
                    else None
                )
                if baseline_stats is None:
                    sub_rr = np.array(self.rr_groups[start_idx:end_idx], dtype=np.float32)
                    mean = sub_rr.mean()
                    std  = sub_rr.std() + 1e-8
                else:
                    mean, std = baseline_stats
                self.subject_zscore_stats[subject_id] = (float(mean), float(std))
                for i in range(start_idx, end_idx):
                    self.rr_groups[i] = (self.rr_groups[i] - mean) / std

            self.subject_ids.append(subject_id)
            self._subject_index_map[subject_id] = list(range(start_idx, end_idx))

            print(f"  被试 {subject_id}: {end_idx - start_idx} 个样本")

        # 转为numpy数组提升访问效率
        self.rr_groups = np.array(self.rr_groups, dtype=np.float32)
        self.labels = np.array(self.labels, dtype=np.int64)
        self.subject_ids_per_sample = np.array(self.subject_ids_per_sample, dtype=np.int64)


        print(f"\n数据集总计: {len(self)} 个样本, {len(self.subject_ids)} 个被试")
        # 打印每类标签的数量
        unique, counts = np.unique(self.labels, return_counts=True)
        for u, c in zip(unique, counts):
            print(f"  标签 {u}: {c} 个样本")

    def _infer_data_mode(self, arr, data_mode):
        if data_mode != 'auto':
            return data_mode

        values = arr[:, 1].astype(np.float32)
        values = values[np.isfinite(values)]
        if len(values) == 0:
            raise ValueError('Cannot infer data mode because the signal column is empty.')

        median_abs = float(np.median(np.abs(values)))
        return 'rri' if median_abs > 50.0 else 'ecg'

    def _append_rr_sample(self, rr_group_raw, seg_label, sub_idx):
        if self.normalize:
            rr_group = self._minmax_normalize_rr(rr_group_raw)
        else:
            rr_group = rr_group_raw

        self.rr_groups.append(rr_group)
        self.labels.append(seg_label)
        self.subject_ids_per_sample.append(sub_idx)

    def _minmax_normalize_rr(self, rr_values):
        return (rr_values - self.rr_min) / (self.rr_max - self.rr_min + 1e-8)

    def _baseline_stats_from_rr(self, rr_values):
        if rr_values is None:
            return None

        rr_values = np.asarray(rr_values, dtype=np.float32)
        rr_values = rr_values[np.isfinite(rr_values)]
        if len(rr_values) == 0:
            return None

        rr_values = interpolate_missing_beats(
            rr_values, rr_min=self.rr_min, rr_max=self.rr_max
        )
        if len(rr_values) == 0:
            return None

        if self.normalize:
            rr_values = self._minmax_normalize_rr(rr_values)

        return float(rr_values.mean()), float(rr_values.std() + 1e-8)

    def _process_subject_ecg(self, ecg_data, label_1d, sub_idx):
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

                self._append_rr_sample(rr_group_raw, seg_label, sub_idx)

    def _process_subject_rri(self, rr_data, label_1d, sub_idx, segment_ids=None):
        """
        处理已提取的 RR 间期：
        1. 按标签和 segment_id 切成连续段
        2. 每段内按真实 RR 累计时间做滑动窗口
        3. 每窗口取前 group_size 个 RR 间期作为样本
        """

        finite_mask = np.isfinite(rr_data) & np.isfinite(label_1d)
        rr_data = rr_data[finite_mask]
        label_1d = label_1d[finite_mask]
        if segment_ids is not None:
            segment_ids = segment_ids[finite_mask]

        if len(rr_data) == 0:
            return

        changed = np.diff(label_1d) != 0
        if segment_ids is not None:
            changed = changed | (np.diff(segment_ids) != 0)
        change_points = np.where(changed)[0] + 1
        boundaries = np.concatenate(([0], change_points, [len(label_1d)]))

        window_ms = float(self.window_size) / float(self.sampling_rate) * 1000.0
        stride_ms = float(self.stride_samples) / float(self.sampling_rate) * 1000.0

        for i in range(len(boundaries) - 1):
            seg_start = boundaries[i]
            seg_end = boundaries[i + 1]
            seg_label = int(label_1d[seg_start])
            seg_rr_raw = rr_data[seg_start:seg_end].astype(np.float32)

            rr_intervals = interpolate_missing_beats(
                seg_rr_raw, rr_min=self.rr_min, rr_max=self.rr_max
            )
            if len(rr_intervals) < self.group_size:
                continue

            rr_intervals = rr_intervals.astype(np.float32)
            cum_end = np.cumsum(rr_intervals)
            start_times = np.concatenate(([0.0], cum_end[:-1]))
            next_start_time = 0.0

            for start_idx, start_time in enumerate(start_times):
                if start_time + 1e-6 < next_start_time:
                    continue
                if cum_end[-1] - start_time < window_ms:
                    break

                end_time = start_time + window_ms
                end_idx = np.searchsorted(cum_end, end_time, side='right')
                win_rr = rr_intervals[start_idx:end_idx]
                if len(win_rr) >= self.group_size:
                    rr_group_raw = win_rr[:self.group_size].copy()
                    self._append_rr_sample(rr_group_raw, seg_label, sub_idx)

                next_start_time = start_time + stride_ms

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


