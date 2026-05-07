import argparse
import os
import random
from typing import Dict, Any

import numpy as np
import torch

from rr_dataloader import RRIntervalGroupDataset


def load_checkpoint(path: str) -> Dict[str, Any]:
    if not os.path.exists(path):
        raise FileNotFoundError(f'Checkpoint not found: {path}')
    return torch.load(path, map_location='cpu')


def build_dataset(ckpt: Dict[str, Any], npy_path: str) -> RRIntervalGroupDataset:
    dcfg = ckpt.get('config', {}).get('dataset', {})
    return RRIntervalGroupDataset(
        npy_path=npy_path,
        group_size=dcfg.get('group_size', 60),
        window_seconds=dcfg.get('window_seconds', 60),
        stride_seconds=dcfg.get('stride_seconds', 30),
        sampling_rate=dcfg.get('sampling_rate', 130),
        normalize=dcfg.get('normalize', True),
        rr_min=dcfg.get('rr_min', 300.0),
        rr_max=dcfg.get('rr_max', 2000.0),
        zscore_normalize=dcfg.get('zscore_normalize', True),
    )


def parse_args():
    parser = argparse.ArgumentParser(
        description='Prepare INT8 calibration samples for RKNN from full dataset.'
    )
    parser.add_argument(
        '--checkpoint',
        default='checkpoints/CNNLSTM_FULL_latest.pt',
        help='Checkpoint for dataset/training config.',
    )
    parser.add_argument('--npy-path', default='all_subjects_data.npy')
    parser.add_argument('--num-samples', type=int, default=300)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--calib-dir', default='rknn/calib')
    parser.add_argument('--calib-list', default='rknn/calib.txt')
    return parser.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.calib_dir, exist_ok=True)
    os.makedirs(os.path.dirname(args.calib_list) or '.', exist_ok=True)

    ckpt = load_checkpoint(args.checkpoint)
    dataset = build_dataset(ckpt, args.npy_path)
    n_total = len(dataset)
    if n_total == 0:
        raise RuntimeError('Dataset is empty, cannot create calibration set.')

    n = min(args.num_samples, n_total)
    rng = random.Random(args.seed)
    indices = list(range(n_total))
    rng.shuffle(indices)
    indices = indices[:n]

    abs_paths = []
    for i, idx in enumerate(indices):
        item = dataset[idx]
        rr = item['rr_intervals'].numpy().astype(np.float32)
        hrv_norm = np.array(
            [item['sdnn'] / 150.0, item['rmssd'] / 150.0],
            dtype=np.float32,
        )
        x62 = np.concatenate([rr, hrv_norm], axis=0).reshape(1, 62).astype(np.float32)

        sample_path = os.path.join(args.calib_dir, f'sample_{i:04d}.npy')
        np.save(sample_path, x62)
        abs_paths.append(os.path.abspath(sample_path))

    with open(args.calib_list, 'w', encoding='utf-8') as f:
        for p in abs_paths:
            f.write(p + '\n')

    print(f'[OK] Calibration samples: {n}')
    print(f'[OK] Calib dir: {os.path.abspath(args.calib_dir)}')
    print(f'[OK] Calib list: {os.path.abspath(args.calib_list)}')


if __name__ == '__main__':
    main()
