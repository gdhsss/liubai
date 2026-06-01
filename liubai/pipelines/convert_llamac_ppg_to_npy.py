import argparse
import json
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt, find_peaks


EXCLUDED_TRIALS = {
    7: [27, 28, 36],
    19: [18],
    20: [26],
    32: list(range(1, 51)),
    37: list(range(1, 51)),
    40: list(range(1, 51)),
    47: list(range(1, 51)),
    54: list(range(1, 51)),
    55: list(range(1, 51)),
    56: list(range(1, 51)),
    59: [13, 35],
    70: list(range(1, 51)),
    89: [13],
    99: list(range(1, 51)),
    105: [38, 50],
    107: [38],
    111: [1],
}


EMOTION_ID_TO_NAME = {
    1: "neutral",
    2: "fun",
    3: "sadness",
    4: "anger",
    5: "fear",
}


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Convert KITECH llamac band_*.csv PPG signals into the RRI npy format "
            "used by RRIntervalGroupDataset."
        )
    )
    parser.add_argument(
        "--data-root",
        default="llamac",
        help="Directory containing subject folders with answer.csv and band_*.csv.",
    )
    parser.add_argument(
        "--output",
        default="llamac_ppg_rri_data.npy",
        help="Output .npy path. Use all_subjects_data.npy to train with train.py unchanged.",
    )
    parser.add_argument(
        "--neutral-policy",
        choices=["baseline", "other"],
        default="baseline",
        help=(
            "baseline writes neutral trials as label -1 for per-subject normalization; "
            "other writes neutral trials as label 0."
        ),
    )
    parser.add_argument(
        "--min-rr-ms",
        type=float,
        default=300.0,
        help="Drop RR intervals shorter than this value.",
    )
    parser.add_argument(
        "--max-rr-ms",
        type=float,
        default=2000.0,
        help="Drop RR intervals longer than this value.",
    )
    parser.add_argument(
        "--min-rr-count",
        type=int,
        default=2,
        help="Drop trials with fewer than this many valid RR intervals.",
    )
    return parser.parse_args()


def natural_key(value):
    return [int(part) if part.isdigit() else part.lower() for part in re.split(r"(\d+)", str(value))]


def safe_read_csv(path):
    for encoding in ("utf-8", "utf-8-sig", "cp949", "euc-kr"):
        try:
            return pd.read_csv(path, encoding=encoding)
        except Exception:
            continue
    warnings.warn(f"[WARN] failed to read CSV: {path}")
    return None


def sanitize_columns(df):
    df = df.copy()
    df.columns = [
        re.sub(r"_+", "_", re.sub(r"[^\w]+", "_", str(col).strip())).strip("_")
        for col in df.columns
    ]
    return df


def subject_id_from_dir(subject_dir):
    match = re.search(r"\d+", subject_dir.name)
    if not match:
        raise ValueError(f"Cannot parse subject id from {subject_dir}")
    return int(match.group(0))


def trial_number_from_path(path):
    match = re.search(r"_(\d+)\.csv$", path.name)
    return int(match.group(1)) if match else None


def parse_time_seconds(series):
    num = pd.to_numeric(series, errors="coerce")
    if num.notna().sum() >= 2:
        arr = num.to_numpy(dtype=float)
        finite = np.isfinite(arr)
        if finite.sum() >= 2:
            return arr

    dt = pd.to_datetime(series, errors="coerce")
    if dt.notna().sum() >= 2:
        return (dt.astype("int64") / 1e9).to_numpy(dtype=float)

    return np.arange(len(series), dtype=float)


def interpolate_nans(values):
    y = np.asarray(values, dtype=float)
    if y.size == 0:
        return y
    mask = np.isfinite(y)
    if mask.all():
        return y
    if not mask.any():
        return np.array([], dtype=float)

    idx = np.arange(y.size)
    first, last = np.flatnonzero(mask)[[0, -1]]
    y[:first] = y[first]
    y[last + 1:] = y[last]
    y[~mask] = np.interp(idx[~mask], idx[mask], y[mask])
    return y


def estimate_fs(time_seconds, default_fs=64.0):
    t = np.asarray(time_seconds, dtype=float)
    t = t[np.isfinite(t)]
    if t.size < 2:
        return default_fs
    dt = np.diff(t)
    dt = dt[np.isfinite(dt) & (dt > 0)]
    if dt.size == 0:
        return default_fs
    fs = 1.0 / np.median(dt)
    return float(fs) if np.isfinite(fs) and fs > 0 else default_fs


def bandpass_ppg(signal, fs):
    y = interpolate_nans(signal)
    if y.size < 8:
        return y
    y = y - np.nanmedian(y)
    if not (np.isfinite(fs) and fs > 16.0):
        return y

    nyq = 0.5 * fs
    low = 0.5 / nyq
    high = 8.0 / nyq
    if not (0 < low < high < 1):
        return y

    b, a = butter(3, [low, high], btype="band")
    padlen = 3 * max(len(a), len(b))
    if y.size <= padlen:
        return y
    return filtfilt(b, a, y)


def ppg_to_rr_ms(ppg, ppg_time, min_rr_ms, max_rr_ms):
    ppg = pd.to_numeric(ppg, errors="coerce").to_numpy(dtype=float)
    t_sec = parse_time_seconds(ppg_time)

    finite_pair = np.isfinite(ppg) & np.isfinite(t_sec)
    ppg = ppg[finite_pair]
    t_sec = t_sec[finite_pair]
    if ppg.size < 10 or t_sec.size < 10:
        return np.array([], dtype=np.float32)

    fs = estimate_fs(t_sec)
    y = bandpass_ppg(ppg, fs)
    if y.size < 10:
        return np.array([], dtype=np.float32)

    spread = np.nanpercentile(y, 95) - np.nanpercentile(y, 5)
    prominence = max(0.05 * spread, 1e-6)
    distance = max(int(round(fs * 0.35)), 1)
    peaks, _ = find_peaks(y, distance=distance, prominence=prominence)
    if peaks.size < 2:
        peaks, _ = find_peaks(-y, distance=distance, prominence=prominence)
    if peaks.size < 2:
        return np.array([], dtype=np.float32)

    rr_ms = np.diff(t_sec[peaks]) * 1000.0
    valid = np.isfinite(rr_ms) & (rr_ms >= min_rr_ms) & (rr_ms <= max_rr_ms)
    return rr_ms[valid].astype(np.float32)


def build_trial_label(emotion_id, neutral_policy):
    emotion_id = int(emotion_id)
    if emotion_id == 1 and neutral_policy == "baseline":
        return -1
    if emotion_id == 4:
        return 1
    return 0


def convert_subject(subject_dir, neutral_policy, min_rr_ms, max_rr_ms, min_rr_count):
    subject_id = subject_id_from_dir(subject_dir)
    answer_path = subject_dir / "answer.csv"
    if not answer_path.exists():
        return [], {"subject_id": subject_id, "skipped": "missing answer.csv"}

    answer = safe_read_csv(answer_path)
    if answer is None or answer.empty:
        return [], {"subject_id": subject_id, "skipped": "empty answer.csv"}

    answer = sanitize_columns(answer)
    if "Trial" not in answer.columns or "EmotType" not in answer.columns:
        raise ValueError(f"{answer_path} must contain Trial and EmotType columns")

    answer["Trial"] = pd.to_numeric(answer["Trial"], errors="coerce").astype("Int64")
    answer["EmotType"] = pd.to_numeric(answer["EmotType"], errors="coerce").astype("Int64")
    trial_to_emotion = {
        int(row.Trial): int(row.EmotType)
        for row in answer[["Trial", "EmotType"]].dropna().itertuples(index=False)
    }

    rows = []
    per_trial = []
    excluded = set(EXCLUDED_TRIALS.get(subject_id, []))
    band_paths = sorted(subject_dir.glob("band_*.csv"), key=natural_key)
    for band_path in band_paths:
        trial = trial_number_from_path(band_path)
        if trial is None:
            continue
        if trial in excluded:
            per_trial.append({"trial": trial, "status": "excluded"})
            continue
        emotion_id = trial_to_emotion.get(trial)
        if emotion_id not in EMOTION_ID_TO_NAME:
            per_trial.append({"trial": trial, "status": "missing_or_invalid_label"})
            continue

        band = safe_read_csv(band_path)
        if band is None or band.empty:
            per_trial.append({"trial": trial, "status": "empty_band"})
            continue
        band = sanitize_columns(band)
        if "PPG" not in band.columns or "PPG_Time" not in band.columns:
            per_trial.append({"trial": trial, "status": "missing_ppg"})
            continue

        rr_ms = ppg_to_rr_ms(band["PPG"], band["PPG_Time"], min_rr_ms, max_rr_ms)
        if len(rr_ms) < min_rr_count:
            per_trial.append({"trial": trial, "status": "too_few_rr", "rr_count": int(len(rr_ms))})
            continue

        label = build_trial_label(emotion_id, neutral_policy)
        segment_id = trial
        for value in rr_ms:
            rows.append((subject_id, float(value), label, segment_id))
        per_trial.append(
            {
                "trial": trial,
                "status": "ok",
                "emotion_id": emotion_id,
                "emotion": EMOTION_ID_TO_NAME[emotion_id],
                "label": label,
                "rr_count": int(len(rr_ms)),
            }
        )

    summary = {
        "subject_id": subject_id,
        "trials_total": len(band_paths),
        "trials_ok": sum(1 for item in per_trial if item["status"] == "ok"),
        "rr_rows": len(rows),
        "trials": per_trial,
    }
    return rows, summary


def main():
    args = parse_args()
    data_root = Path(args.data_root)
    if not data_root.exists():
        raise FileNotFoundError(f"Data root not found: {data_root}")

    subject_dirs = [
        path for path in sorted(data_root.iterdir(), key=natural_key)
        if path.is_dir() and re.search(r"\d+", path.name)
    ]
    if not subject_dirs:
        raise FileNotFoundError(f"No subject directories found under {data_root}")

    all_rows = []
    subject_summaries = []
    for subject_dir in subject_dirs:
        rows, summary = convert_subject(
            subject_dir,
            args.neutral_policy,
            args.min_rr_ms,
            args.max_rr_ms,
            args.min_rr_count,
        )
        all_rows.extend(rows)
        subject_summaries.append(summary)
        if "skipped" in summary:
            print(f"[SKIP] subject {summary['subject_id']}: {summary['skipped']}")
        else:
            print(
                f"[OK] subject {summary['subject_id']}: "
                f"trials={summary['trials_ok']}/{summary['trials_total']} "
                f"rr_rows={summary['rr_rows']}"
            )

    if not all_rows:
        raise RuntimeError("No PPG-derived RR intervals were produced.")

    df_all = pd.DataFrame(all_rows, columns=["subject_id", "rri_ms", "label", "segment_id"])
    arr = df_all.to_numpy(dtype=np.float32)
    output = Path(args.output)
    np.save(output, arr)

    metadata = {
        "source_dir": str(data_root),
        "output": str(output),
        "format": ["subject_id", "rri_ms", "label", "segment_id"],
        "train_py_compatible": True,
        "train_command": f"python -m liubai.pipelines.train_unet_loso --npy-path {output}",
        "source_signal": "band.csv PPG",
        "label_task": "binary anger vs other",
        "label_map": {
            "-1": "neutral baseline for normalization",
            "0": "other",
            "1": "anger",
        },
        "neutral_policy": args.neutral_policy,
        "excluded_trials": {str(k): v for k, v in sorted(EXCLUDED_TRIALS.items())},
        "rr_range_ms": [args.min_rr_ms, args.max_rr_ms],
        "subjects": sorted(df_all["subject_id"].astype(int).unique().tolist()),
        "rows": int(len(df_all)),
        "label_counts": {
            str(int(k)): int(v) for k, v in df_all["label"].value_counts().sort_index().items()
        },
        "subjects_detail": subject_summaries,
    }
    metadata_path = output.with_suffix(".json")
    metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"已保存: {output} shape={arr.shape}")
    print(f"元数据: {metadata_path}")
    print(f"被试数: {len(metadata['subjects'])}")
    print(f"标签计数: {metadata['label_counts']}")
    print(f"可直接训练: python -m liubai.pipelines.train_unet_loso --npy-path {output}")
    print("若想使用无参数训练命令，请转换时指定 --output all_subjects_data.npy")


if __name__ == "__main__":
    main()
