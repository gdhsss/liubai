import os
import h5py
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from scipy.signal import find_peaks
from pathlib import Path


class RRIntervalGroupDataset(Dataset):
    """
    RR间期分组数据集，用于LOSO交叉验证。

    将每个被试的ECG信号按标签连续段分割，在每段内提取RR间期，
    按30个一组顺序切分，不打乱数据顺序，保留被试ID标签。
    """
    def __init__(self, data_folder, group_size=30, sampling_rate=130,
                 normalize=True, min_distance=0.4, prominence=0.5):
        """
        Parameters:
        -----------
        data_folder : str
            包含HDF文件的文件夹路径
        group_size : int
            每组RR间期的数量（默认30）
        sampling_rate : int
            ECG采样率（Hz）
        normalize : bool
            是否对RR间期进行Z-score归一化
        min_distance : float
            峰值检测最小距离（秒）
        prominence : float
            峰值突出度
        """
        self.group_size = group_size
        self.sampling_rate = sampling_rate
        self.normalize = normalize
        self.min_distance = int(sampling_rate * min_distance)
        self.prominence = prominence

        # 存放所有样本: (rr_array[group_size,], label_int, subject_id_int)
        self.rr_groups = []
        self.labels = []
        self.subject_ids_per_sample = []

        # 被试ID列表（去重，保持顺序）
        self.subject_ids = []

        # 每个被试对应的样本索引范围
        self._subject_index_map = {}

        file_paths = sorted(Path(data_folder).glob('*.hdf'))
        if not file_paths:
            raise ValueError(f"在 {data_folder} 中未找到HDF文件")

        for sub_idx, file_path in enumerate(file_paths):
            start_idx = len(self.rr_groups)
            self._process_file(str(file_path), sub_idx)
            end_idx = len(self.rr_groups)

            self.subject_ids.append(sub_idx)
            self._subject_index_map[sub_idx] = list(range(start_idx, end_idx))

            print(f"  被试 {sub_idx} ({file_path.name}): {end_idx - start_idx} 个样本")

        # 转为numpy数组提升访问效率
        self.rr_groups = np.array(self.rr_groups, dtype=np.float32)
        self.labels = np.array(self.labels, dtype=np.int64)
        self.subject_ids_per_sample = np.array(self.subject_ids_per_sample, dtype=np.int64)

        print(f"\n数据集总计: {len(self)} 个样本, {len(self.subject_ids)} 个被试")
        # 打印每类标签的数量
        unique, counts = np.unique(self.labels, return_counts=True)
        for u, c in zip(unique, counts):
            print(f"  标签 {u}: {c} 个样本")

    def _process_file(self, file_path, sub_idx):
        """处理单个HDF文件：按标签连续段提取RR间期并分组"""
        with h5py.File(file_path, 'r') as f:
            ecg_data = f['data'][:]
            label_data = f['label'][:]

        # 处理多维 label (T, 2) -> 转为 1D 四分类标签
        # label_data 可能是 1D（已经是分类标签）或 2D（[Valence, Arousal]）
        if label_data.ndim == 2 and label_data.shape[1] == 2:
            v = label_data[:, 0]
            a = label_data[:, 1]
            # 四分类：0=LL, 1=LH, 2=HL, 3=HH（以 5 为阈值）
            v_bin = (v > 5).astype(np.int64)
            a_bin = (a > 5).astype(np.int64)
            label_1d = v_bin * 2 + a_bin
        else:
            label_1d = label_data.astype(np.int64).ravel()

        # 找到标签变化的边界点
        change_points = np.where(np.diff(label_1d) != 0)[0] + 1
        # 构建段的起止索引: [0, cp1, cp2, ..., N]
        boundaries = np.concatenate(([0], change_points, [len(label_1d)]))

        for i in range(len(boundaries) - 1):
            seg_start = boundaries[i]
            seg_end = boundaries[i + 1]

            # 该段的标签（段内所有时间点标签相同）
            seg_label = int(label_1d[seg_start])

            # 取出该段的ECG信号
            seg_ecg = ecg_data[seg_start:seg_end]

            # 检测R波峰值
            if len(seg_ecg) < self.min_distance:
                continue
            peaks, _ = find_peaks(
                seg_ecg,
                distance=self.min_distance,
                prominence=self.prominence
            )

            if len(peaks) < 2:
                continue

            # 计算RR间期（毫秒）
            rr_intervals = (np.diff(peaks) / self.sampling_rate) * 1000

            # 按group_size分组，不足的丢弃
            n_groups = len(rr_intervals) // self.group_size
            for g in range(n_groups):
                start = g * self.group_size
                end = start + self.group_size
                rr_group = rr_intervals[start:end].copy()

                # 可选归一化（组内Z-score）
                if self.normalize:
                    mean = np.mean(rr_group)
                    std = np.std(rr_group) + 1e-8
                    rr_group = (rr_group - mean) / std

                self.rr_groups.append(rr_group)
                self.labels.append(seg_label)
                self.subject_ids_per_sample.append(sub_idx)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return {
            'rr_intervals': torch.from_numpy(self.rr_groups[idx]).float(),
            'label': int(self.labels[idx]),
            'subject_id': int(self.subject_ids_per_sample[idx])
        }

    def get_subject_indices(self, subject_id):
        """返回指定被试的所有样本索引"""
        return self._subject_index_map.get(subject_id, [])

    def get_all_subject_ids(self):
        """返回所有被试ID列表"""
        return list(self.subject_ids)


