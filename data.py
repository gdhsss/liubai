import os
import glob
import numpy as np
import pandas as pd


DATA_FOLDER = os.path.join(os.path.dirname(__file__), 'data')

STATE_TO_GROUP = {
    'Video_Rest': 'Video', 'Video_Breathe': 'Video',
    'Task_Rest': 'Task',  'Task_Breathe': 'Task',
}
GROUP_TO_LABEL = {'Video': 0, 'Task': 1}


def _find_outlier_states(data_folder: str) -> set[tuple[int, str]]:
    """
    用 IQR 方法在 ΔV / ΔA 空间中检测异常值，返回 {(subject_id, state_label)} 集合。
    ΔV、ΔA 为该状态的 V/A 减去同一被试 Baseline 的 V/A。
    """
    pattern = os.path.join(data_folder, 'Subject_*_Processed')
    folders = sorted(glob.glob(pattern))

    rows = []
    for folder in folders:
        sid = int(os.path.basename(folder).split('_')[1])
        csv_path = os.path.join(folder, f'subject{sid}_polar_labeled.csv')
        df = pd.read_csv(csv_path)
        labeled = df.dropna(subset=['valence', 'arousal'])
        for state in list(STATE_TO_GROUP) + ['Baseline']:
            sub = labeled[labeled['state_label'] == state]
            if len(sub) == 0:
                continue
            rows.append({
                'subject_id': sid, 'state_label': state,
                'group': STATE_TO_GROUP.get(state, 'Baseline'),
                'valence': sub['valence'].iloc[0],
                'arousal': sub['arousal'].iloc[0],
            })

    df_va = pd.DataFrame(rows)
    baseline = df_va[df_va['group'] == 'Baseline'].set_index('subject_id')[['valence', 'arousal']]
    baseline.columns = ['base_v', 'base_a']

    others = df_va[df_va['group'] != 'Baseline'].merge(baseline, left_on='subject_id', right_index=True)
    others['dv'] = others['valence'] - others['base_v']
    others['da'] = others['arousal'] - others['base_a']

    outliers = set()
    for group in ['Video', 'Task']:
        sub = others[others['group'] == group]
        for col in ['dv', 'da']:
            q1, q3 = sub[col].quantile(0.25), sub[col].quantile(0.75)
            iqr = q3 - q1
            lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
            bad = sub[(sub[col] < lo) | (sub[col] > hi)]
            for _, r in bad.iterrows():
                outliers.add((int(r['subject_id']), r['state_label']))

    if outliers:
        print(f'[异常值剔除] 共剔除 {len(outliers)} 个状态段:')
        for sid, sl in sorted(outliers):
            print(f'  Subject {sid} - {sl}')
    return outliers


def load_all_subjects(data_folder: str = DATA_FOLDER):
    """
    加载所有被试数据，按 Baseline 基准剔除异常值，
    Video 标签为 0，Task 标签为 1，保存二分类 npy。
    """
    outliers = _find_outlier_states(data_folder)

    pattern = os.path.join(data_folder, 'Subject_*_Processed')
    sub_folders = sorted(glob.glob(pattern))

    data = {}
    for folder in sub_folders:
        folder_name = os.path.basename(folder)
        parts = folder_name.split('_')
        subject_id = int(parts[1])

        csv_path = folder + '/subject' + str(subject_id) + '_polar_labeled.csv'
        df = pd.read_csv(csv_path)
        df = df.dropna(subset=['ecg'])[['state_label', 'ecg']].reset_index(drop=True)

        baseline_ecg = df[df['state_label'] == 'Baseline']['ecg']
        if len(baseline_ecg) == 0:
            print(f'[警告] Subject {subject_id}: 无 Baseline 段，跳过归一化')
        else:
            mean, std = baseline_ecg.mean(), baseline_ecg.std() + 1e-8
            df['ecg'] = (df['ecg'] - mean) / std

        keep_states = [s for s in STATE_TO_GROUP if (subject_id, s) not in outliers]
        df = df[df['state_label'].isin(keep_states)].copy()
        if len(df) == 0:
            print(f'[警告] Subject {subject_id}: 剔除后无有效数据')
            continue

        df['label'] = df['state_label'].map(STATE_TO_GROUP).map(GROUP_TO_LABEL)
        df = df[['ecg', 'label']].reset_index(drop=True)
        df.insert(0, 'subject_id', subject_id)

        data[subject_id] = df

    df_all = pd.concat(data.values(), ignore_index=True)
    arr = df_all[['subject_id', 'ecg', 'label']].to_numpy(dtype=np.float32)

    save_path = os.path.join(os.path.dirname(__file__), 'all_subjects_data.npy')
    np.save(save_path, arr)
    print(f'\n已保存至 {save_path}，shape: {arr.shape}')

    n_video = (arr[:, 2] == 0).sum()
    n_task = (arr[:, 2] == 1).sum()
    print(f'Video(0): {n_video} 行, Task(1): {n_task} 行')


if __name__ == '__main__':
    load_all_subjects()



