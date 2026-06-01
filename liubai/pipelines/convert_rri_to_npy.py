import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd


TARGET_EMOTIONS = {'愤怒', '紧张'}
EMOTION_BINARY_LABELS = {
    '其他': 0,
    '愤怒': 1,
    '紧张': 1,
}

KNOWN_EMOTIONS = ('愉悦', '兴奋', '放松', '平静', '低落', '悲伤', '恐惧', '愤怒', '疲惫', '紧张')
EMOTION_MULTICLASS_LABELS = {emotion: idx for idx, emotion in enumerate(sorted(KNOWN_EMOTIONS))}
EMOTION_4CLASS_SCHEMES = {
    'va': {
        'description': '传统 valence-arousal 四象限：紧绷/低落/平静/积极。',
        'labels': {
            '愤怒': 0,
            '紧张': 0,
            '恐惧': 0,
            '疲惫': 1,
            '低落': 1,
            '悲伤': 1,
            '平静': 2,
            '放松': 2,
            '愉悦': 3,
            '兴奋': 3,
        },
        'label_names': {
            '0': '紧绷',
            '1': '低落',
            '2': '平静',
            '3': '积极',
        },
        'groups': {
            '紧绷': '愤怒/紧张/恐惧，高唤醒负面',
            '低落': '疲惫/低落/悲伤，低唤醒负面',
            '平静': '平静/放松，低唤醒正面',
            '积极': '愉悦/兴奋，高唤醒正面',
        },
    },
    'data_driven_rri_v1': {
        'description': (
            '基于当前 RRI 窗口的快速 LOSO 混淆搜索得到的四分法，优先提高可分性。'
        ),
        'labels': {
            '愉悦': 0,
            '兴奋': 0,
            '放松': 0,
            '平静': 0,
            '低落': 0,
            '悲伤': 1,
            '恐惧': 2,
            '愤怒': 2,
            '疲惫': 3,
            '紧张': 3,
        },
        'label_names': {
            '0': '综合',
            '1': '悲伤',
            '2': '恐惧愤怒',
            '3': '疲惫紧张',
        },
        'groups': {
            '综合': '愉悦/兴奋/放松/平静/低落',
            '悲伤': '悲伤',
            '恐惧愤怒': '恐惧/愤怒',
            '疲惫紧张': '疲惫/紧张',
        },
    },
    'accuracy_max_rri_v2': {
        'description': (
            '以整体 test accuracy 为目标的强不均衡四分法：'
            '将样本最多的情绪合成大类，并把三个最少的情绪单独成类。'
        ),
        'labels': {
            '愉悦': 0,
            '放松': 0,
            '平静': 0,
            '低落': 0,
            '悲伤': 0,
            '恐惧': 0,
            '紧张': 0,
            '愤怒': 1,
            '疲惫': 2,
            '兴奋': 3,
        },
        'label_names': {
            '0': '常见情绪',
            '1': '愤怒',
            '2': '疲惫',
            '3': '兴奋',
        },
        'groups': {
            '常见情绪': '愉悦/放松/平静/低落/悲伤/恐惧/紧张',
            '愤怒': '愤怒',
            '疲惫': '疲惫',
            '兴奋': '兴奋',
        },
    },
}
EMOTION_4CLASS_LABELS = EMOTION_4CLASS_SCHEMES['va']['labels']
EMOTION_4CLASS_LABEL_NAMES = EMOTION_4CLASS_SCHEMES['va']['label_names']


def parse_args():
    parser = argparse.ArgumentParser(
        description='Convert labeled RRI CSV files into the npy format used by train.py.'
    )
    parser.add_argument('--rri-dir', default='rri', help='Directory containing *_RRI.csv files.')
    parser.add_argument(
        '--output',
        default='all_subjects_data.npy',
        help='Output .npy path. Default matches train.py.',
    )
    parser.add_argument(
        '--label-mode',
        choices=['emotion_4class', 'emotion_binary', 'emotion_multiclass', 'score_binary'],
        default='emotion_4class',
        help=(
            'emotion_4class maps emotions to 紧绷/低落/平静/积极. '
            'emotion_binary keeps train.py compatible: anger/tension=1, other labeled emotions=0.'
        ),
    )
    parser.add_argument(
        '--label-scheme',
        choices=sorted(EMOTION_4CLASS_SCHEMES),
        default='data_driven_rri_v1',
        help=(
            'Four-class emotion grouping used when --label-mode emotion_4class. '
            'data_driven_rri_v1 is the current semantic/data-driven default; '
            'accuracy_max_rri_v2 is strongly imbalanced for maximum overall accuracy; '
            'use va for the original valence-arousal grouping.'
        ),
    )
    parser.add_argument(
        '--score-threshold',
        type=float,
        default=3.0,
        help='For score_binary: score <= threshold is label 0, score > threshold is label 1.',
    )
    parser.add_argument(
        '--include-invalid-hrv',
        action='store_true',
        help='Use RRI_ms even when RRI_valid_for_HRV is false. Default keeps only valid HRV rows.',
    )
    parser.add_argument(
        '--unlabeled-policy',
        choices=['drop', 'baseline', 'keep', 'neutral'],
        default='baseline',
        help=(
            'How to handle rows without a usable label. baseline/keep writes them with label -1 '
            'so RRIntervalGroupDataset can use them for per-subject baseline normalization; '
            'drop keeps supervised training data only; neutral assigns them to label 0.'
        ),
    )
    return parser.parse_args()


def subject_id_from_name(value, fallback_name):
    text = str(value) if pd.notna(value) else fallback_name
    match = re.search(r'(\d+)', text)
    if not match:
        raise ValueError(f'Cannot parse subject id from {text!r}')
    return int(match.group(1))


def build_label_series(df, label_mode, score_threshold, label_scheme):
    if label_mode == 'emotion_4class':
        label_map = EMOTION_4CLASS_SCHEMES[label_scheme]['labels']
        return df['emotion'].map(label_map), label_map

    if label_mode == 'emotion_binary':
        emotion = df['emotion']
        labels = pd.Series(np.nan, index=df.index)
        has_emotion = emotion.notna()
        labels[has_emotion] = np.where(emotion[has_emotion].isin(TARGET_EMOTIONS), 1, 0)
        return labels, EMOTION_BINARY_LABELS

    if label_mode == 'emotion_multiclass':
        return df['emotion'].map(EMOTION_MULTICLASS_LABELS), EMOTION_MULTICLASS_LABELS

    score = df['score'].astype(float)
    labels = pd.Series(np.nan, index=df.index)
    labels[score.notna()] = np.where(score[score.notna()] <= score_threshold, 0, 1)
    return pd.Series(labels, index=df.index), {
        f'score <= {score_threshold:g}': 0,
        f'score > {score_threshold:g}': 1,
    }


def convert_file(
    csv_path,
    label_mode,
    label_scheme,
    score_threshold,
    include_invalid_hrv,
    unlabeled_policy,
):
    df = pd.read_csv(csv_path, encoding='utf-8-sig')
    required = {'sub', 'RRI_ms', 'round', 'emotion', 'score', 'RRI_valid_for_HRV'}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f'{csv_path} is missing required columns: {sorted(missing)}')

    subject_id = subject_id_from_name(df['sub'].dropna().iloc[0], csv_path.stem)
    rri_col = 'RRI_ms_for_HRV' if 'RRI_ms_for_HRV' in df.columns else 'RRI_ms'
    if include_invalid_hrv:
        rr_values = df['RRI_ms']
        valid_mask = pd.Series(True, index=df.index)
    else:
        rr_values = df[rri_col]
        valid_mask = df['RRI_valid_for_HRV'].astype(str).str.lower().eq('true')

    labels, label_map = build_label_series(df, label_mode, score_threshold, label_scheme)
    round_codes, round_names = pd.factorize(df['round'], sort=False)

    label_missing = labels.isna()
    base_keep = rr_values.notna() & valid_mask
    supervised_keep = base_keep & df['round'].notna() & labels.notna()

    labels_out = labels.copy()
    if unlabeled_policy == 'drop':
        keep = supervised_keep
    elif unlabeled_policy in {'baseline', 'keep'}:
        keep = base_keep
        labels_out[label_missing] = -1
    else:
        keep = base_keep
        labels_out[label_missing] = 0

    kept_unlabeled = keep & label_missing
    clean = pd.DataFrame(
        {
            'subject_id': subject_id,
            'rri_ms': rr_values[keep].astype(float),
            'label': labels_out[keep].astype(int),
            'segment_id': round_codes[keep].astype(int),
        }
    )
    return (
        clean,
        label_map,
        len(df),
        int(keep.sum()),
        int(label_missing.sum()),
        int((valid_mask & rr_values.notna() & label_missing).sum()),
        int(kept_unlabeled.sum()),
        sorted(map(str, round_names)),
    )


def main():
    args = parse_args()
    rri_dir = Path(args.rri_dir)
    csv_paths = sorted(rri_dir.glob('*_RRI.csv'))
    if not csv_paths:
        raise FileNotFoundError(f'No *_RRI.csv files found in {rri_dir}')

    frames = []
    per_file = []
    label_map = None
    for csv_path in csv_paths:
        (
            clean,
            current_label_map,
            total_rows,
            kept_rows,
            unlabeled_rows,
            valid_unlabeled_rows,
            kept_unlabeled_rows,
            rounds,
        ) = convert_file(
            csv_path,
            args.label_mode,
            args.label_scheme,
            args.score_threshold,
            args.include_invalid_hrv,
            args.unlabeled_policy,
        )
        label_map = current_label_map
        frames.append(clean)
        per_file.append(
            {
                'file': str(csv_path),
                'total_rows': total_rows,
                'kept_rows': kept_rows,
                'unlabeled_rows': unlabeled_rows,
                'valid_unlabeled_rows': valid_unlabeled_rows,
                'kept_unlabeled_rows': kept_unlabeled_rows,
                'dropped_unlabeled_rows': valid_unlabeled_rows - kept_unlabeled_rows,
                'subject_id': int(clean['subject_id'].iloc[0]) if len(clean) else None,
                'rounds': rounds,
            }
        )

    df_all = pd.concat(frames, ignore_index=True)
    arr = df_all[['subject_id', 'rri_ms', 'label', 'segment_id']].to_numpy(dtype=np.float32)

    output = Path(args.output)
    np.save(output, arr)

    metadata = {
        'source_dir': str(rri_dir),
        'output': str(output),
        'format': ['subject_id', 'rri_ms', 'label', 'segment_id'],
        'label_mode': args.label_mode,
        'label_scheme': args.label_scheme if args.label_mode == 'emotion_4class' else None,
        'label_map': label_map,
        'label_names': (
            EMOTION_4CLASS_SCHEMES[args.label_scheme]['label_names']
            if args.label_mode == 'emotion_4class'
            else None
        ),
        'label_groups': (
            EMOTION_4CLASS_SCHEMES[args.label_scheme]['groups']
            if args.label_mode == 'emotion_4class'
            else None
        ),
        'label_scheme_description': (
            EMOTION_4CLASS_SCHEMES[args.label_scheme]['description']
            if args.label_mode == 'emotion_4class'
            else None
        ),
        'include_invalid_hrv': args.include_invalid_hrv,
        'unlabeled_policy': args.unlabeled_policy,
        'subjects': sorted(df_all['subject_id'].astype(int).unique().tolist()),
        'rows': int(len(df_all)),
        'unlabeled_rows': int(sum(item['unlabeled_rows'] for item in per_file)),
        'valid_unlabeled_rows': int(sum(item['valid_unlabeled_rows'] for item in per_file)),
        'kept_unlabeled_rows': int(sum(item['kept_unlabeled_rows'] for item in per_file)),
        'dropped_unlabeled_rows': int(sum(item['dropped_unlabeled_rows'] for item in per_file)),
        'label_counts': {
            str(int(k)): int(v) for k, v in df_all['label'].value_counts().sort_index().items()
        },
        'files': per_file,
    }
    metadata_path = output.with_suffix('.json')
    metadata_path.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2),
        encoding='utf-8',
    )

    print(f'已保存: {output} shape={arr.shape}')
    print(f'元数据: {metadata_path}')
    print(f"被试数: {len(metadata['subjects'])}, 被试: {metadata['subjects']}")
    print(f"标签计数: {metadata['label_counts']}")


if __name__ == '__main__':
    main()
