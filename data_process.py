import os
import h5py
import numpy as np
import pandas as pd
import os.path as osp
import glob

class PrepareData:
    def __init__(self, args):
        self.args = args
        self.label_type = args.label_type

        # ====== CSV 数据文件夹 & 列名配置 ======
        self.data_folder = args.data_folder       # 例如 'data'
        self.signal_col  = args.signal_col        # CSV 中 ECG 列名
        self.valence_col = args.valence_col
        self.arousal_col = args.arousal_col


    def run(self, subject_list, split=False, expand=False):
        for sub_idx, sub in enumerate(subject_list):
            data_, label_ = self.load_data_per_subject(sub)

            # 选择 label 形式（你原来可能做二分类/四分类等）
            label_ = self.label_selection(label_)

            if expand:
                # expand one dimension for deep learning(CNNs)
                # 如果 data_ 是 (N, T)，expand 到 (N, 1, T)
                data_ = np.expand_dims(data_, axis=1)

            if split:
                data_, label_ = self.split(
                    data=data_, label=label_,
                    segment_length=self.args.segment,
                    sampling_rate=self.args.sampling_rate
                )

            print('Data and label prepared!')
            print('data:' + str(data_.shape) + ' label:' + str(label_.shape))
            print('----------------------')
            self.save(data_, label_, sub, sub_idx)

    def load_data_per_subject(self, sub):
        """
        从 data_folder 中读取某个 subject 的 CSV 文件
        CSV 每行是一个时间点，包含 ecg、valence、arousal 等列
        返回：
          data:  (T,) 连续 ECG 信号
          label: (T, 2) -> 每个时间点的 [Valence, Arousal]
        """
        # 1) 找到该被试的 CSV 文件
        sub_folder = osp.join(self.data_folder, f'Subject_{sub}_Processed')
        csv_pattern = osp.join(sub_folder, '*.csv')
        csv_files = glob.glob(csv_pattern)
        if len(csv_files) == 0:
            raise ValueError(f"Subject {sub}: 在 {sub_folder} 中未找到 CSV 文件")
        csv_path = csv_files[0]

        # 2) 读取 CSV
        df_sub = pd.read_csv(csv_path)
        print(f"[Subject {sub}] 读取 {csv_path}, 共 {len(df_sub)} 行")

        # 3) 用 Baseline 段的 ECG 计算归一化参数
        df_baseline = df_sub[df_sub['state_label'] == 'Baseline']
        baseline_ecg = df_baseline[self.signal_col].to_numpy(dtype=np.float32)
        if len(baseline_ecg) == 0:
            raise ValueError(f"Subject {sub}: 未找到 Baseline 数据，无法计算归一化参数")
        baseline_mean = baseline_ecg.mean()
        baseline_std = baseline_ecg.std() + 1e-8
        print(f"  [Subject {sub}] Baseline: {len(baseline_ecg)} 个点, mean={baseline_mean:.4f}, std={baseline_std:.4f}")

        # 4) 排除 Baseline 和标签含 NaN 的行（如 Transition 段）
        df_sub = df_sub[df_sub['state_label'] != 'Baseline']
        before_len = len(df_sub)
        df_sub = df_sub.dropna(subset=[self.valence_col, self.arousal_col])
        if len(df_sub) < before_len:
            print(f"  [Subject {sub}] 过滤了 {before_len - len(df_sub)} 行含NaN标签的数据")

        # 5) 取 ECG 信号 → 1D 连续数组
        data = df_sub[self.signal_col].to_numpy(dtype=np.float32)  # (T,)

        # 6) 取标签（Valence/Arousal）→ 逐时间点
        v = df_sub[self.valence_col].to_numpy(dtype=np.float32).reshape(-1, 1)
        a = df_sub[self.arousal_col].to_numpy(dtype=np.float32).reshape(-1, 1)
        label = np.concatenate([v, a], axis=1)  # (T, 2)

        # 7) 用 Baseline 的 mean/std 做 z-score 归一化
        data = (data - baseline_mean) / baseline_std

        print(f"[Subject {sub}] data: {data.shape}, label: {label.shape}")
        return data, label


    def split(self, data, label, segment_length=30, overlap=0, sampling_rate=130):
        """
        This function split one trial's data into shorter segments
        Parameters
        input:
        data: (T,)
        label:(T, 2)

        output:
        data: (N,T)
        label:(N,T,2)
        """
        data_shape = data.shape
        step = int(segment_length * sampling_rate * (1 - overlap))
        data_segment = sampling_rate * segment_length
        data_split = []

        number_segment = int((data_shape[-1] - data_segment) // step)
        for i in range(number_segment + 1):
            data_split.append(data[:, :, (i * step):(i * step + data_segment)])
        data_split_array = np.stack(data_split, axis=1)
        label = np.stack([np.repeat(label[i], int(number_segment + 1)) for i in range(len(label))], axis=0)
        print("The data and label are split: Data shape:" + str(data_split_array.shape) + " Label:" + str(
            label.shape))
        data = data_split_array
        assert len(data) == len(label)
        return data, label

    def label_selection(self, label):
        """
        你原来如果 label_type 决定输出什么（比如二分类/四分类）
        现在 label 是 (N,2): [Valence, Arousal]
        你可以：
        - label_type="VA" -> 返回二维
        - label_type="V"  -> 返回 valence 一维
        - label_type="A"  -> 返回 arousal 一维
        - label_type="V_binary" -> >阈值二分类
        """

        if self.label_type == 'VA':
            # VA 模式：保留原始 Valence/Arousal 值，由 dataloader 处理分类
            return label
        elif self.label_type == 'A':
            label = label[:, 1]
        elif self.label_type == 'V':
            label = label[:, 0]


        if self.args.num_class == 2:
            label = np.where(label <= 5, 0, label)
            label = np.where(label > 5, 1, label)
            print('Binary label generated!')
            return label


        if self.args.num_class == 4:
            v = label[:, 0]
            a = label[:, 1]

            v_bin = (v > 5).astype(np.int64)  # 0: low, 1: high
            a_bin = (a > 5).astype(np.int64)  # 0: low, 1: high

            # 编码：0=LL, 1=LH, 2=HL, 3=HH
            label_4 = v_bin * 2 + a_bin
            # 解释：v_bin 决定高低（乘2），a_bin 决定 0/1，加起来就是 0..3

            print('4-class VA quadrant label generated! (0=LL,1=LH,2=HL,3=HH)')
            return label_4.astype(np.int64)

        return label

    def save(self, data, label, sub, sub_idx):
        """
        This function save the processed data into target folder
        Parameters
        ----------
        data: the processed data
        label: the corresponding label
        sub: the subject ID

        Returns
        -------
        None
        """
        save_path = os.getcwd()
        data_type = 'data_{}_{}_{}'.format(self.args.data_format, self.args.dataset, self.args.label_type)
        save_path = osp.join(save_path, data_type)
        if not os.path.exists(save_path):
            os.makedirs(save_path)
        else:
            pass
        name = f"sub{sub_idx:02d}.hdf"
        save_path = osp.join(save_path, name)
        dataset = h5py.File(save_path, 'w')
        dataset['data'] = data
        dataset['label'] = label
        dataset.close()




