import numpy as np
from scipy.signal import butter, filtfilt, iirnotch
from typing import Optional


def bandpass_filter(ecg: np.ndarray, sampling_rate: int = 130,
                    low_cut: float = 0.5, high_cut: float = 40.0,
                    order: int = 4) -> np.ndarray:
    """
    对 ECG 信号施加 Butterworth 带通滤波。

    去除基线漂移（< 0.5 Hz）和高频噪声（> 40 Hz），保留 QRS 复合波主要能量。

    Parameters
    ----------
    ecg : np.ndarray
        原始 ECG 信号（一维）
    sampling_rate : int
        采样率（Hz），默认 130
    low_cut : float
        高通截止频率（Hz），默认 0.5
    high_cut : float
        低通截止频率（Hz），默认 40.0
    order : int
        滤波器阶数，默认 4

    Returns
    -------
    np.ndarray
        滤波后的 ECG 信号，shape 与输入相同
    """
    nyq = sampling_rate / 2.0

    # filtfilt 要求信号长度 > 3 * 滤波器阶数
    min_len = 3 * order * 2 + 1
    if len(ecg) < min_len:
        return ecg.copy()

    b, a = butter(order, [low_cut / nyq, high_cut / nyq], btype='band')
    return filtfilt(b, a, ecg).astype(np.float32)


def notch_filter(ecg: np.ndarray, sampling_rate: int = 130,
                 notch_freq: float = 50.0, quality_factor: float = 30.0) -> np.ndarray:
    """
    对 ECG 信号施加陷波滤波，去除工频干扰（50 Hz 或 60 Hz）。

    Parameters
    ----------
    ecg : np.ndarray
        ECG 信号（一维）
    sampling_rate : int
        采样率（Hz），默认 130
    notch_freq : float
        陷波频率（Hz），默认 50.0（中国市电）
    quality_factor : float
        品质因数 Q，越大陷波带越窄，默认 30.0

    Returns
    -------
    np.ndarray
        陷波后的 ECG 信号
    """
    nyq = sampling_rate / 2.0

    # 陷波频率超过奈奎斯特频率时无需处理
    if notch_freq >= nyq:
        return ecg.copy()

    b, a = iirnotch(notch_freq / nyq, quality_factor)
    return filtfilt(b, a, ecg).astype(np.float32)


def preprocess_ecg(ecg: np.ndarray, sampling_rate: int = 130,
                   low_cut: float = 0.5, high_cut: float = 40.0,
                   apply_notch: bool = True, notch_freq: float = 50.0) -> np.ndarray:
    """
    ECG 预处理完整流水线：带通滤波 + 可选陷波滤波。

    Parameters
    ----------
    ecg : np.ndarray
        原始 ECG 信号（一维）
    sampling_rate : int
        采样率（Hz）
    low_cut : float
        带通高通截止频率（Hz）
    high_cut : float
        带通低通截止频率（Hz）
    apply_notch : bool
        是否施加陷波滤波，默认 True
    notch_freq : float
        陷波频率（Hz），默认 50.0

    Returns
    -------
    np.ndarray
        预处理后的 ECG 信号
    """
    ecg_filtered = bandpass_filter(ecg, sampling_rate, low_cut, high_cut)
    if apply_notch:
        ecg_filtered = notch_filter(ecg_filtered, sampling_rate, notch_freq)
    return ecg_filtered


def interpolate_missing_beats(rr_intervals: np.ndarray,
                               rr_min: float = 300.0,
                               rr_max: float = 2000.0) -> np.ndarray:
    """
    对 RR 间期序列进行缺失心搏的指数插值修复。

    处理逻辑
    --------
    - RR < rr_min：判定为异位搏动/伪迹，直接丢弃。
    - RR > rr_max：判定为漏检心搏，估计漏检数量后，在前后有效 RR
      之间生成等比数列（几何插值）并等比缩放，使子间期之和等于原长间期。
    - 正常范围内的 RR：直接保留。

    指数插值原理
    -----------
    设前一有效 RR 为 a，后一有效 RR 为 b，共插入 n 个子间期：

        x_k = a * r^k,  k = 0, 1, ..., n-1
        r = (b / a)^(1 / (n - 1))    （当 n > 1 时）

    之后对整个等比数列按比例缩放，令 sum(x_k) = rr_long，
    从而保证时间连续性的同时体现生理 HR 的渐变趋势。

    Parameters
    ----------
    rr_intervals : np.ndarray
        原始 RR 间期序列（毫秒），一维数组
    rr_min : float
        生理下限（ms），低于此值视为伪迹，默认 300 ms（200 bpm）
    rr_max : float
        生理上限（ms），高于此值视为漏检，默认 2000 ms（30 bpm）

    Returns
    -------
    np.ndarray
        修复后的 RR 间期序列（毫秒），长度 ≥ 原始序列长度
    """
    if len(rr_intervals) == 0:
        return rr_intervals.copy()

    # 用全局中位数作为参考心率
    valid_mask = (rr_intervals >= rr_min) & (rr_intervals <= rr_max)
    if valid_mask.sum() == 0:
        return np.array([], dtype=np.float32)
    median_rr: float = float(np.median(rr_intervals[valid_mask]))

    result: list[float] = []

    for i, rr in enumerate(rr_intervals):
        if rr < rr_min:
            # 伪迹/异位搏动：丢弃
            continue

        if rr <= rr_max:
            result.append(float(rr))
            continue

        # ---- 漏检心搏：指数插值 ----
        n_sub = max(2, round(rr / median_rr))   # 应有的子间期数量

        # 前后参考 RR（取已收集的最后一个有效值 & 向前看下一个有效值）
        prev_rr: float = result[-1] if result else median_rr

        next_rr: Optional[float] = None
        for j in range(i + 1, len(rr_intervals)):
            if rr_min <= rr_intervals[j] <= rr_max:
                next_rr = float(rr_intervals[j])
                break
        if next_rr is None:
            next_rr = median_rr

        # 生成等比数列：从 prev_rr 到 next_rr，共 n_sub 项
        if n_sub == 1 or abs(prev_rr) < 1e-6:
            geo_seq = np.full(n_sub, rr / n_sub, dtype=np.float64)
        else:
            ratio = (next_rr / prev_rr) ** (1.0 / (n_sub - 1))
            geo_seq = prev_rr * (ratio ** np.arange(n_sub))

        # 等比缩放：令子间期之和严格等于原始长间期
        seq_sum = geo_seq.sum()
        if seq_sum > 0:
            geo_seq = geo_seq * (rr / seq_sum)

        result.extend(geo_seq.tolist())

    return np.array(result, dtype=np.float32)
