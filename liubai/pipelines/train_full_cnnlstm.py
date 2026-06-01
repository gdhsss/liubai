import argparse
import os
from datetime import datetime

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from liubai.datasets.rr_interval import RRIntervalGroupDataset
from liubai.models.cnn_lstm import CNNLSTM
from liubai.training.utils import collate_fn, train_epoch


def parse_args():
    parser = argparse.ArgumentParser(
        description='Train CNNLSTM on all subjects and save a full checkpoint.'
    )
    parser.add_argument('--npy-path', default='all_subjects_data.npy')
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--num-epochs', type=int, default=300)
    parser.add_argument('--learning-rate', type=float, default=0.001)
    return parser.parse_args()


def main():
    args = parse_args()
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')

    # Baseline-aligned data/model settings.
    model_variant = 'full'
    hidden_dim = 64
    lstm_layers = 2
    num_classes = 2
    dropout = 0.3
    use_hrv = False
    hrv_dim = 2

    # Keep training strictly without augmentation/mixup.
    use_augment = False
    use_mixup = False
    mixup_alpha = 0.0

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'使用设备: {device}')
    print('\n加载全被试数据集...')
    dataset = RRIntervalGroupDataset(
        npy_path=args.npy_path,
        group_size=60,
        window_seconds=60,
        stride_seconds=30,
        sampling_rate=130,
        normalize=True,
        rr_min=300.0,
        rr_max=2000.0,
        zscore_normalize=True,
    )
    print(f'\n全量训练样本数: {len(dataset)}')
    print(f'被试数量: {len(dataset.get_all_subject_ids())}')

    train_loader = DataLoader(
        dataset, batch_size=args.batch_size, shuffle=True, collate_fn=collate_fn
    )

    model = CNNLSTM(
        hidden_dim=hidden_dim,
        lstm_layers=lstm_layers,
        num_classes=num_classes,
        dropout=dropout,
        use_hrv=use_hrv,
        hrv_dim=hrv_dim,
        model_variant=model_variant,
    ).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(
        model.parameters(), lr=args.learning_rate, weight_decay=1e-4
    )

    os.makedirs('runs', exist_ok=True)
    os.makedirs('results', exist_ok=True)
    os.makedirs('checkpoints', exist_ok=True)

    writer = SummaryWriter(log_dir='runs/CNNLSTM_FULL')
    final_train_loss = None
    final_train_acc = None

    print(f'\n开始全量训练（epochs={args.num_epochs}）...')
    for epoch in range(args.num_epochs):
        train_loss, train_acc = train_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            device,
            epoch=epoch,
            use_augment=use_augment,
            use_mixup=use_mixup,
            mixup_alpha=mixup_alpha,
        )
        final_train_loss = train_loss
        final_train_acc = train_acc

        writer.add_scalar('Loss/Train', train_loss, epoch)
        writer.add_scalar('Accuracy/Train', train_acc, epoch)

        if (epoch + 1) % 10 == 0 or epoch == 0 or (epoch + 1) == args.num_epochs:
            print(
                f'Epoch [{epoch + 1}/{args.num_epochs}] '
                f'Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%'
            )

    writer.close()

    checkpoint = {
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'epoch': args.num_epochs,
        'train_loss': final_train_loss,
        'train_acc': final_train_acc,
        'timestamp': timestamp,
        'config': {
            'npy_path': args.npy_path,
            'batch_size': args.batch_size,
            'num_epochs': args.num_epochs,
            'learning_rate': args.learning_rate,
            'hidden_dim': hidden_dim,
            'lstm_layers': lstm_layers,
            'num_classes': num_classes,
            'dropout': dropout,
            'model_variant': model_variant,
            'use_hrv': use_hrv,
            'hrv_dim': hrv_dim,
            'use_augment': use_augment,
            'use_mixup': use_mixup,
            'mixup_alpha': mixup_alpha,
            'dataset': {
                'group_size': 60,
                'window_seconds': 60,
                'stride_seconds': 30,
                'sampling_rate': 130,
                'normalize': True,
                'rr_min': 300.0,
                'rr_max': 2000.0,
                'zscore_normalize': True,
            },
        },
    }

    ckpt_timestamp = f'checkpoints/CNNLSTM_FULL_{timestamp}.pt'
    ckpt_latest = 'checkpoints/CNNLSTM_FULL_latest.pt'
    torch.save(checkpoint, ckpt_timestamp)
    torch.save(checkpoint, ckpt_latest)

    result_filename = f'results/FULL_{timestamp}.txt'
    with open(result_filename, 'w', encoding='utf-8') as f:
        f.write('CNNLSTM 全被试全量训练摘要\n')
        f.write('=' * 80 + '\n')
        f.write(f'Time: {timestamp}\n')
        f.write(f'Device: {device}\n')
        f.write(f'Samples: {len(dataset)}\n')
        f.write(f'Subjects: {len(dataset.get_all_subject_ids())}\n')
        f.write(f'Epochs: {args.num_epochs}\n')
        f.write(f'Final Train Loss: {final_train_loss:.4f}\n')
        f.write(f'Final Train Acc: {final_train_acc:.2f}%\n')
        f.write(f'Checkpoint: {ckpt_timestamp}\n')
        f.write(f'Latest Checkpoint: {ckpt_latest}\n')
        f.write('TensorBoard: runs/CNNLSTM_FULL\n')

    print('\n训练完成，文件已保存:')
    print(f'  - {ckpt_timestamp}')
    print(f'  - {ckpt_latest}')
    print(f'  - {result_filename}')
    print('  - runs/CNNLSTM_FULL')


if __name__ == '__main__':
    main()
