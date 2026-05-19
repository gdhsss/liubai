import os
import argparse
from datetime import datetime

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from torch.utils.tensorboard import SummaryWriter

from rr_dataloader import RRIntervalGroupDataset
from train_utils import (
    EarlyStopping,
    append_summary,
    collate_fn,
    summarize_results,
    train_epoch,
    validate,
    write_result_header,
)
from unet import UNetClassifier1D


def parse_args():
    parser = argparse.ArgumentParser(description='Train UNet LOSO classifier on ECG/RRI npy data.')
    parser.add_argument(
        '--npy-path',
        default='all_subjects_ppg_rri_data.npy',
        help=(
            'Path to the .npy dataset. Defaults to all_subjects_ppg_rri_data.npy; '
            'use all_subjects_data.npy for the original dataset.'
        ),
    )
    parser.add_argument('--group-size', type=int, default=60, help='Number of RR intervals per sample.')
    parser.add_argument('--window-seconds', type=float, default=60.0, help='Window length in seconds.')
    parser.add_argument('--stride-seconds', type=float, default=30.0, help='Sliding stride in seconds.')
    return parser.parse_args()


def main():
    args = parse_args()
    npy_path = args.npy_path
    batch_size = 32
    num_epochs = 300
    learning_rate = 0.001
    early_stop_patience = 30

    base_channels = 32
    hidden_dim = 64
    dropout = 0.3

    use_augment = False
    use_mixup = False
    mixup_alpha = 0.0

    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    model_name = 'unet'
    log_dir = f'runs/LOSO_{model_name}_{timestamp}'
    result_filename = f'results/LOSO_{model_name}_{timestamp}.txt'

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'使用设备: {device}')
    print('当前模型: UNetClassifier1D')
    print(f'数据文件: {npy_path}')
    print(
        f'窗口配置: group_size={args.group_size}, '
        f'window_seconds={args.window_seconds:g}, stride_seconds={args.stride_seconds:g}'
    )

    print('\n加载数据集...')
    dataset = RRIntervalGroupDataset(
        npy_path=npy_path,
        group_size=args.group_size,
        window_seconds=args.window_seconds,
        stride_seconds=args.stride_seconds,
        sampling_rate=130,
        normalize=True,
        rr_min=300.0,
        rr_max=2000.0,
        zscore_normalize=True,
    )

    all_subject_ids = dataset.get_all_subject_ids()
    print(f'\n共 {len(all_subject_ids)} 个被试，开始 LOSO 交叉验证...')
    print('=' * 70)

    os.makedirs('results', exist_ok=True)
    os.makedirs('runs', exist_ok=True)
    write_result_header(
        result_filename,
        'UNet LOSO 实验结果',
        [
            f'Time: {timestamp}',
            'Model: UNetClassifier1D',
            f'Device: {device}',
            f'Dataset: {npy_path}',
            f'Group Size: {args.group_size}',
            f'Window Seconds: {args.window_seconds:g}',
            f'Stride Seconds: {args.stride_seconds:g}',
            f'Batch Size: {batch_size}',
            f'Epochs: {num_epochs}',
            f'Learning Rate: {learning_rate}',
            f'Base Channels: {base_channels}',
            f'Hidden Dim: {hidden_dim}',
            f'Dropout: {dropout}',
            f'TensorBoard: {log_dir}',
        ],
    )

    writer = SummaryWriter(log_dir=log_dir)
    fold_results = []

    for fold, test_sub_id in enumerate(all_subject_ids):
        print(f'\n--- Fold {fold + 1}/{len(all_subject_ids)}: 测试被试 {test_sub_id} ---')

        test_indices = dataset.get_subject_indices(test_sub_id)
        train_indices = []
        for sub_id in all_subject_ids:
            if sub_id != test_sub_id:
                train_indices.extend(dataset.get_subject_indices(sub_id))

        train_subset = Subset(dataset, train_indices)
        test_subset = Subset(dataset, test_indices)

        print(f'  训练集: {len(train_subset)} 样本, 测试集: {len(test_subset)} 样本')

        if len(test_subset) == 0:
            print(f'  跳过: 被试 {test_sub_id} 无样本')
            continue

        train_loader = DataLoader(
            train_subset,
            batch_size=batch_size,
            shuffle=True,
            collate_fn=collate_fn,
        )
        test_loader = DataLoader(
            test_subset,
            batch_size=batch_size,
            shuffle=False,
            collate_fn=collate_fn,
        )

        model = UNetClassifier1D(
            in_channels=1,
            num_classes=2,
            base_channels=base_channels,
            hidden_dim=hidden_dim,
            dropout=dropout,
        ).to(device)

        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-4)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', factor=0.5, patience=10
        )
        early_stopping = EarlyStopping(patience=early_stop_patience)

        stopped_epoch = num_epochs
        final_train_acc = None
        final_test_acc = None

        for epoch in range(num_epochs):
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
            test_loss, test_acc = validate(model, test_loader, criterion, device)
            scheduler.step(test_loss)
            final_train_acc = train_acc
            final_test_acc = test_acc

            early_stopping.step(test_loss, model)

            writer.add_scalars(
                f'Fold{fold}/Loss',
                {'Train': train_loss, 'Test': test_loss},
                epoch,
            )
            writer.add_scalars(
                f'Fold{fold}/Accuracy',
                {'Train': train_acc, 'Test': test_acc},
                epoch,
            )

            if (epoch + 1) % 10 == 0:
                print(
                    f'  Epoch [{epoch + 1}/{num_epochs}] '
                    f'Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%, '
                    f'Test Loss: {test_loss:.4f}, Test Acc: {test_acc:.2f}%'
                )

            if early_stopping.should_stop():
                stopped_epoch = epoch + 1
                print(f'  Early stopping at epoch {stopped_epoch}')
                break

        early_stopping.restore_best(model)
        best_test_loss, best_test_acc = validate(model, test_loader, criterion, device)
        _, best_train_acc = validate(model, train_loader, criterion, device)

        print(
            f'  Best Test Acc for subject {test_sub_id}: {best_test_acc:.2f}%  '
            f'(stopped at epoch {stopped_epoch}, final test acc: {final_test_acc:.2f}%)'
        )

        fold_results.append(
            {
                'fold': fold + 1,
                'subject_id': test_sub_id,
                'stopped_epoch': stopped_epoch,
                'final_train_acc': final_train_acc,
                'final_test_acc': final_test_acc,
                'best_train_acc': best_train_acc,
                'best_test_loss': best_test_loss,
                'best_test_acc': best_test_acc,
            }
        )

        last_line = (
            f'Fold {fold + 1:>2}/{len(all_subject_ids)} (Subject {test_sub_id:>3}) | '
            f'Model: {model_name:<4} | '
            f'Stopped [{stopped_epoch}/{num_epochs}] '
            f'Final Train Acc: {final_train_acc:.2f}%, Final Test Acc: {final_test_acc:.2f}% | '
            f'Best Train Acc: {best_train_acc:.2f}%, '
            f'Best Test Loss: {best_test_loss:.4f}, Best Test Acc: {best_test_acc:.2f}%\n'
        )
        with open(result_filename, 'a', encoding='utf-8') as f:
            f.write(last_line)

    writer.close()

    if not fold_results:
        raise RuntimeError('No fold results were produced. Please check dataset splits.')

    summary = summarize_results(fold_results)
    append_summary(result_filename, summary)

    print(f"\nMean Best Test Acc: {summary['mean_best_test_acc']:.2f}%")
    print(f"Std Best Test Acc: {summary['std_best_test_acc']:.2f}")
    print(f"Mean Final Train Acc: {summary['mean_final_train_acc']:.2f}%")
    print(f"Mean Final Test Acc: {summary['mean_final_test_acc']:.2f}%")
    print(f'\nTensorBoard 日志已保存到 {log_dir}')
    print('运行 tensorboard --logdir=runs 查看训练曲线')
    print(f'\n实验结果已保存至 {result_filename}')


if __name__ == '__main__':
    main()
