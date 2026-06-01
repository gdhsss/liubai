import os
import glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib
matplotlib.use('Agg')

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
DATA_FOLDER = os.path.join(PROJECT_ROOT, 'data')

STATE_TO_GROUP = {
    'Baseline':       'Baseline',
    'Video_Rest':     'Video',
    'Video_Breathe':  'Video',
    'Task_Rest':      'Task',
    'Task_Breathe':   'Task',
}

GROUP_CMAP = {
    'Baseline': 'Blues',
    'Video':    'Reds',
    'Task':     'Oranges',
}


def collect_va_points():
    pattern = os.path.join(DATA_FOLDER, 'Subject_*_Processed')
    folders = sorted(glob.glob(pattern))

    rows = []
    for folder in folders:
        sid = int(os.path.basename(folder).split('_')[1])
        csv_path = os.path.join(folder, f'subject{sid}_polar_labeled.csv')
        df = pd.read_csv(csv_path)
        labeled = df.dropna(subset=['valence', 'arousal'])

        for state, group in STATE_TO_GROUP.items():
            sub = labeled[labeled['state_label'] == state]
            if len(sub) == 0:
                continue
            v = sub['valence'].iloc[0]
            a = sub['arousal'].iloc[0]
            rows.append({'subject_id': sid, 'state_label': state,
                         'group': group, 'valence': v, 'arousal': a})

    return pd.DataFrame(rows)


def _setup_ax(ax, title):
    ax.axhline(y=5, color='grey', linestyle='--', linewidth=0.8, alpha=0.5)
    ax.axvline(x=5, color='grey', linestyle='--', linewidth=0.8, alpha=0.5)
    ax.set_xlabel('Valence', fontsize=13)
    ax.set_ylabel('Arousal', fontsize=13)
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.set_xlim(0.5, 9.5)
    ax.set_ylim(0.5, 9.5)
    ax.set_xticks(range(1, 10))
    ax.set_yticks(range(1, 10))
    ax.set_aspect('equal')
    ax.text(7.5, 8.5, 'High V\nHigh A', ha='center', va='center',
            fontsize=8, color='grey', alpha=0.5)
    ax.text(2.0, 8.5, 'Low V\nHigh A', ha='center', va='center',
            fontsize=8, color='grey', alpha=0.5)
    ax.text(2.0, 1.5, 'Low V\nLow A', ha='center', va='center',
            fontsize=8, color='grey', alpha=0.5)
    ax.text(7.5, 1.5, 'High V\nLow A', ha='center', va='center',
            fontsize=8, color='grey', alpha=0.5)


def plot_heatmaps(df):
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))

    v_range = np.arange(1, 10)
    a_range = np.arange(1, 10)

    for ax, (group, cmap_name) in zip(axes, GROUP_CMAP.items()):
        sub = df[df['group'] == group]
        n_samples = len(sub)

        grid = np.zeros((len(a_range), len(v_range)))
        for _, row in sub.iterrows():
            vi = int(row['valence']) - 1
            ai = int(row['arousal']) - 1
            if 0 <= vi < len(v_range) and 0 <= ai < len(a_range):
                grid[ai, vi] += 1

        max_count = grid.max()
        if max_count == 0:
            max_count = 1

        cmap = plt.get_cmap(cmap_name)
        white_cmap = cmap.copy()
        white_cmap.set_under('white')

        im = ax.imshow(grid, origin='lower', extent=[0.5, 9.5, 0.5, 9.5],
                        cmap=white_cmap, vmin=0.5, vmax=max_count,
                        interpolation='nearest', aspect='equal')

        for ai in range(len(a_range)):
            for vi in range(len(v_range)):
                count = int(grid[ai, vi])
                if count > 0:
                    text_color = 'white' if count > max_count * 0.6 else 'black'
                    ax.text(vi + 1, ai + 1, str(count),
                            ha='center', va='center', fontsize=11,
                            fontweight='bold', color=text_color)

        _setup_ax(ax, f'{group}  (n={n_samples})')
        cbar = fig.colorbar(im, ax=ax, shrink=0.8, pad=0.02)
        cbar.set_label('Count', fontsize=11)

    fig.suptitle('Valence-Arousal Heatmaps (26 Subjects)', fontsize=16,
                 fontweight='bold', y=1.02)
    fig.tight_layout()

    save_path = os.path.join(PROJECT_ROOT, 'results', 'va_heatmap.png')
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig.savefig(save_path, dpi=200, bbox_inches='tight')
    print(f'热力图已保存至 {save_path}')
    plt.close(fig)


def plot_heatmaps_relative(df):
    """以每个被试自身 Baseline 的 V/A 为基准，画 Video 和 Task 的差值热力图。"""
    baseline = df[df['group'] == 'Baseline'].set_index('subject_id')[['valence', 'arousal']]
    baseline.columns = ['base_v', 'base_a']

    others = df[df['group'].isin(['Video', 'Task'])].copy()
    others = others.merge(baseline, left_on='subject_id', right_index=True)
    others['delta_v'] = others['valence'] - others['base_v']
    others['delta_a'] = others['arousal'] - others['base_a']

    delta_abs_max = max(others['delta_v'].abs().max(), others['delta_a'].abs().max())
    bound = int(np.ceil(delta_abs_max))

    tick_range = np.arange(-bound, bound + 1)
    grid_size = len(tick_range)

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    cmaps = {'Video': 'Reds', 'Task': 'Oranges'}

    for ax, (group, cmap_name) in zip(axes, cmaps.items()):
        sub = others[others['group'] == group]
        n_samples = len(sub)

        grid = np.zeros((grid_size, grid_size))
        for _, row in sub.iterrows():
            vi = int(row['delta_v']) + bound
            ai = int(row['delta_a']) + bound
            if 0 <= vi < grid_size and 0 <= ai < grid_size:
                grid[ai, vi] += 1

        max_count = grid.max()
        if max_count == 0:
            max_count = 1

        cmap = plt.get_cmap(cmap_name).copy()
        cmap.set_under('white')

        extent = [-bound - 0.5, bound + 0.5, -bound - 0.5, bound + 0.5]
        im = ax.imshow(grid, origin='lower', extent=extent,
                       cmap=cmap, vmin=0.5, vmax=max_count,
                       interpolation='nearest', aspect='equal')

        for ai in range(grid_size):
            for vi in range(grid_size):
                count = int(grid[ai, vi])
                if count > 0:
                    text_color = 'white' if count > max_count * 0.6 else 'black'
                    ax.text(tick_range[vi], tick_range[ai], str(count),
                            ha='center', va='center', fontsize=10,
                            fontweight='bold', color=text_color)

        ax.axhline(y=0, color='grey', linestyle='--', linewidth=1, alpha=0.6)
        ax.axvline(x=0, color='grey', linestyle='--', linewidth=1, alpha=0.6)
        ax.set_xlabel('ΔValence (relative to Baseline)', fontsize=13)
        ax.set_ylabel('ΔArousal (relative to Baseline)', fontsize=13)
        ax.set_title(f'{group}  (n={n_samples})', fontsize=14, fontweight='bold')
        ax.set_xlim(-bound - 0.5, bound + 0.5)
        ax.set_ylim(-bound - 0.5, bound + 0.5)
        ax.set_xticks(tick_range)
        ax.set_yticks(tick_range)

        ax.text(bound * 0.6, bound * 0.8, '+V / +A', ha='center', va='center',
                fontsize=9, color='grey', alpha=0.5)
        ax.text(-bound * 0.6, bound * 0.8, '−V / +A', ha='center', va='center',
                fontsize=9, color='grey', alpha=0.5)
        ax.text(-bound * 0.6, -bound * 0.8, '−V / −A', ha='center', va='center',
                fontsize=9, color='grey', alpha=0.5)
        ax.text(bound * 0.6, -bound * 0.8, '+V / −A', ha='center', va='center',
                fontsize=9, color='grey', alpha=0.5)

        cbar = fig.colorbar(im, ax=ax, shrink=0.8, pad=0.02)
        cbar.set_label('Count', fontsize=11)

    fig.suptitle('Valence-Arousal Relative to Baseline (26 Subjects)',
                 fontsize=16, fontweight='bold', y=1.02)
    fig.tight_layout()

    save_path = os.path.join(PROJECT_ROOT, 'results', 'va_heatmap_relative.png')
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig.savefig(save_path, dpi=200, bbox_inches='tight')
    print(f'相对热力图已保存至 {save_path}')
    plt.close(fig)


def main():
    df = collect_va_points()
    print(f'共收集到 {len(df)} 个数据点 (期望 26×5=130)')
    print(df.groupby('group')[['valence', 'arousal']].describe().round(2))
    plot_heatmaps(df)
    plot_heatmaps_relative(df)


if __name__ == '__main__':
    main()
