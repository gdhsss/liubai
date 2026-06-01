import os
import argparse
import json
import random
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset, WeightedRandomSampler
from torch.utils.tensorboard import SummaryWriter

from liubai.datasets.rr_interval import RRIntervalGroupDataset
from liubai.training.utils import (
    EarlyStopping,
    append_confusion_summary,
    append_summary,
    collate_fn,
    confusion_balanced_accuracy,
    format_confusion_matrix,
    summarize_results,
    train_epoch,
    validate,
    validate_with_confusion,
    write_result_header,
)
from liubai.models.unet import UNetClassifier1D


def load_dataset_metadata(npy_path):
    metadata_path = Path(npy_path).with_suffix('.json')
    if not metadata_path.exists():
        return {}, metadata_path

    with metadata_path.open('r', encoding='utf-8') as f:
        return json.load(f), metadata_path


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def collect_subject_indices(dataset, subject_ids):
    indices = []
    for subject_id in subject_ids:
        indices.extend(dataset.get_subject_indices(subject_id))
    return indices


def split_subjects_for_validation(dataset, subject_ids, val_ratio, seed):
    available_subjects = [
        subject_id for subject_id in subject_ids if len(dataset.get_subject_indices(subject_id)) > 0
    ]
    if len(available_subjects) <= 1 or val_ratio <= 0:
        return available_subjects, []

    shuffled = available_subjects[:]
    random.Random(seed).shuffle(shuffled)

    val_count = max(1, int(round(len(shuffled) * val_ratio)))
    val_count = min(val_count, len(shuffled) - 1)
    val_subjects = shuffled[:val_count]
    train_subjects = shuffled[val_count:]
    return train_subjects, val_subjects


def parse_args():
    parser = argparse.ArgumentParser(description='Train UNet LOSO classifier on ECG/RRI npy data.')
    parser.add_argument(
        '--npy-path',
        default='all_subjects_data.npy',
        help=(
            'Path to the .npy dataset. Defaults to all_subjects_data.npy.'
        ),
    )
    parser.add_argument('--num-classes', type=int, default=4, help='Number of output classes.')
    parser.add_argument('--group-size', type=int, default=60, help='Number of RR intervals per sample.')
    parser.add_argument('--window-seconds', type=float, default=60.0, help='Window length in seconds.')
    parser.add_argument('--stride-seconds', type=float, default=30.0, help='Sliding stride in seconds.')
    parser.add_argument('--batch-size', type=int, default=32, help='Batch size.')
    parser.add_argument('--epochs', type=int, default=300, help='Maximum training epochs per fold.')
    parser.add_argument('--lr', type=float, default=0.001, help='Learning rate.')
    parser.add_argument('--weight-decay', type=float, default=1e-4, help='Adam weight decay.')
    parser.add_argument('--early-stop-patience', type=int, default=20, help='Early stopping patience.')
    parser.add_argument(
        '--early-stop-metric',
        choices=['loss', 'acc', 'balanced_acc'],
        default='balanced_acc',
        help='Metric used to keep the best fold checkpoint.',
    )
    parser.add_argument(
        '--val-subject-ratio',
        type=float,
        default=0.15,
        help='Portion of training subjects reserved for validation in each LOSO fold.',
    )
    parser.add_argument(
        '--min-epochs',
        type=int,
        default=30,
        help='Minimum epochs before early stopping is allowed to trigger.',
    )
    parser.add_argument(
        '--balanced-sampler',
        action='store_true',
        dest='balanced_sampler',
        help='Enable class-balanced sampling for the training loader.',
    )
    parser.add_argument(
        '--no-balanced-sampler',
        action='store_false',
        dest='balanced_sampler',
        help='Disable class-balanced sampling for the training loader.',
    )
    parser.set_defaults(balanced_sampler=False)
    parser.add_argument('--base-channels', type=int, default=4, help='UNet base channel count.')
    parser.add_argument('--hidden-dim', type=int, default=8, help='Classifier hidden dimension.')
    parser.add_argument('--dropout', type=float, default=0.5, help='Classifier dropout.')
    parser.add_argument(
        '--class-weight-power',
        type=float,
        default=0.25,
        help=(
            'Class weight exponent for inverse-frequency CE loss. '
            '0 disables weighted loss, 0.25 is mild, 0.5 uses sqrt inverse frequency, '
            '1 uses full inverse frequency.'
        ),
    )
    parser.add_argument('--class-weight-max', type=float, default=3.0, help='Maximum class weight.')
    parser.add_argument('--label-smoothing', type=float, default=0.0, help='Cross entropy label smoothing.')
    parser.add_argument('--seed', type=int, default=20260527, help='Random seed.')
    return parser.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)
    npy_path = args.npy_path
    dataset_metadata, metadata_path = load_dataset_metadata(npy_path)
    batch_size = args.batch_size
    num_epochs = args.epochs
    learning_rate = args.lr
    early_stop_patience = args.early_stop_patience
    num_classes = args.num_classes
    default_label_names = {
        0: '紧绷',
        1: '低落',
        2: '平静',
        3: '积极',
    }
    label_names = dataset_metadata.get('label_names') or default_label_names
    label_names = {int(k): v for k, v in label_names.items()}
    label_scheme = dataset_metadata.get('label_scheme')
    label_groups = dataset_metadata.get('label_groups')
    label_scheme_description = dataset_metadata.get('label_scheme_description')

    base_channels = args.base_channels
    hidden_dim = args.hidden_dim
    dropout = args.dropout
    class_weight_power = args.class_weight_power
    class_weight_max = args.class_weight_max
    label_smoothing = args.label_smoothing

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
    if dataset_metadata:
        print(f'元数据文件: {metadata_path}')
        if label_scheme:
            print(f'标签划分方案: {label_scheme}')
            print(f'方案说明: {label_scheme_description}')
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
    if len(dataset.labels) == 0:
        raise RuntimeError('Dataset has no supervised samples.')
    min_label = int(dataset.labels.min())
    max_label = int(dataset.labels.max())
    if min_label < 0 or max_label >= num_classes:
        raise ValueError(
            f'Dataset labels must be in [0, {num_classes - 1}], '
            f'but got range [{min_label}, {max_label}].'
        )

    all_subject_ids = dataset.get_all_subject_ids()
    print(f'\n共 {len(all_subject_ids)} 个被试，开始 LOSO 交叉验证...')
    print(f'分类数: {num_classes}')
    if num_classes == 4:
        print(f'类别名称: {label_names}')
        if label_groups:
            print(f'类别分组: {label_groups}')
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
            f'Metadata: {metadata_path if dataset_metadata else None}',
            f'Num Classes: {num_classes}',
            f'Label Names: {label_names if num_classes == 4 else None}',
            f'Label Scheme: {label_scheme}',
            f'Label Groups: {label_groups}',
            f'Label Scheme Description: {label_scheme_description}',
            f'Group Size: {args.group_size}',
            f'Window Seconds: {args.window_seconds:g}',
            f'Stride Seconds: {args.stride_seconds:g}',
            f'Batch Size: {batch_size}',
            f'Epochs: {num_epochs}',
            f'Learning Rate: {learning_rate}',
            f'Base Channels: {base_channels}',
            f'Hidden Dim: {hidden_dim}',
            f'Dropout: {dropout}',
            f'Early Stop Patience: {early_stop_patience}',
            f'Early Stop Metric: {args.early_stop_metric}',
            f'Val Subject Ratio: {args.val_subject_ratio}',
            f'Min Epochs: {args.min_epochs}',
            f'Balanced Sampler: {args.balanced_sampler}',
            f'Class Weight Power: {class_weight_power}',
            f'Class Weight Max: {class_weight_max}',
            f'Label Smoothing: {label_smoothing}',
            f'Seed: {args.seed}',
            f'TensorBoard: {log_dir}',
        ],
    )

    writer = SummaryWriter(log_dir=log_dir)
    fold_results = []

    for fold, test_sub_id in enumerate(all_subject_ids):
        print(f'\n--- Fold {fold + 1}/{len(all_subject_ids)}: 测试被试 {test_sub_id} ---')

        test_indices = collect_subject_indices(dataset, [test_sub_id])
        train_subject_ids = [sub_id for sub_id in all_subject_ids if sub_id != test_sub_id]
        train_subject_ids, val_subject_ids = split_subjects_for_validation(
            dataset,
            train_subject_ids,
            args.val_subject_ratio,
            args.seed + fold,
        )

        train_indices = collect_subject_indices(dataset, train_subject_ids)
        val_indices = collect_subject_indices(dataset, val_subject_ids)

        train_subset = Subset(dataset, train_indices)
        val_subset = Subset(dataset, val_indices)
        test_subset = Subset(dataset, test_indices)

        print(
            f'  训练被试: {train_subject_ids} | 验证被试: {val_subject_ids} | '
            f'测试被试: {test_sub_id}'
        )
        print(
            f'  训练集: {len(train_subset)} 样本, 验证集: {len(val_subset)} 样本, '
            f'测试集: {len(test_subset)} 样本'
        )

        if len(train_subset) == 0 or len(val_subset) == 0 or len(test_subset) == 0:
            print('  跳过: 当前 fold 的训练/验证/测试划分为空')
            continue

        train_labels = torch.as_tensor(dataset.labels[train_indices], dtype=torch.long)
        class_counts = torch.bincount(train_labels, minlength=num_classes).float()
        present_classes = class_counts > 0
        class_weights = torch.zeros_like(class_counts)
        inverse_freq_weights = (
            class_counts.sum() / (present_classes.sum() * class_counts[present_classes])
        )
        class_weights[present_classes] = inverse_freq_weights.pow(class_weight_power)
        class_weights = torch.clamp(class_weights, max=class_weight_max)
        class_weights = class_weights.to(device)

        train_sampler = None
        if args.balanced_sampler:
            sample_weights = torch.zeros_like(train_labels, dtype=torch.float32)
            class_sampling_weights = torch.zeros_like(class_counts)
            class_sampling_weights[present_classes] = 1.0 / class_counts[present_classes]
            sample_weights = class_sampling_weights[train_labels]
            train_sampler = WeightedRandomSampler(
                weights=sample_weights,
                num_samples=len(sample_weights),
                replacement=True,
            )

        train_loader = DataLoader(
            train_subset,
            batch_size=batch_size,
            shuffle=train_sampler is None,
            sampler=train_sampler,
            collate_fn=collate_fn,
        )
        train_eval_loader = DataLoader(
            train_subset,
            batch_size=batch_size,
            shuffle=False,
            collate_fn=collate_fn,
        )
        val_loader = DataLoader(
            val_subset,
            batch_size=batch_size,
            shuffle=False,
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
            num_classes=num_classes,
            base_channels=base_channels,
            hidden_dim=hidden_dim,
            dropout=dropout,
        ).to(device)

        print(
            f'  类别计数: {class_counts.int().tolist()}, '
            f'类别权重: {[round(w, 4) for w in class_weights.cpu().tolist()]}, '
            f'是否重采样: {args.balanced_sampler}'
        )

        criterion = nn.CrossEntropyLoss(
            weight=class_weights,
            label_smoothing=label_smoothing,
        )
        optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=args.weight_decay)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', factor=0.5, patience=10
        )
        early_stop_mode = 'min' if args.early_stop_metric == 'loss' else 'max'
        early_stopping = EarlyStopping(
            patience=early_stop_patience,
            mode=early_stop_mode,
        )

        stopped_epoch = num_epochs
        final_train_acc = None
        final_test_acc = None
        final_val_acc = None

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
            val_loss, val_acc, val_confusion = validate_with_confusion(
                model,
                val_loader,
                criterion,
                device,
                num_classes,
            )
            val_balanced_acc = confusion_balanced_accuracy(val_confusion)
            scheduler.step(val_loss)
            final_train_acc = train_acc
            final_val_acc = val_acc

            if args.early_stop_metric == 'loss':
                early_stop_score = val_loss
            elif args.early_stop_metric == 'acc':
                early_stop_score = val_acc
            else:
                early_stop_score = val_balanced_acc
            early_stopping.step(early_stop_score, model)

            writer.add_scalars(
                f'Fold{fold}/Loss',
                {'Train': train_loss, 'Val': val_loss},
                epoch,
            )
            writer.add_scalars(
                f'Fold{fold}/Accuracy',
                {'Train': train_acc, 'Val': val_acc},
                epoch,
            )
            writer.add_scalar(f'Fold{fold}/ValBalancedAcc', val_balanced_acc, epoch)

            if (epoch + 1) % 10 == 0:
                print(
                    f'  Epoch [{epoch + 1}/{num_epochs}] '
                    f'Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%, '
                    f'Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%, '
                    f'Val Balanced Acc: {val_balanced_acc:.2f}%'
                )

            if epoch + 1 >= args.min_epochs and early_stopping.should_stop():
                stopped_epoch = epoch + 1
                print(f'  Early stopping at epoch {stopped_epoch}')
                break

        early_stopping.restore_best(model)
        best_val_loss, best_val_acc, best_val_confusion = validate_with_confusion(
            model,
            val_loader,
            criterion,
            device,
            num_classes,
        )
        best_test_loss, best_test_acc, best_test_confusion = validate_with_confusion(
            model,
            test_loader,
            criterion,
            device,
            num_classes,
        )
        _, best_train_acc = validate(model, train_eval_loader, criterion, device)
        best_val_balanced_acc = confusion_balanced_accuracy(best_val_confusion)
        best_test_balanced_acc = confusion_balanced_accuracy(best_test_confusion)
        final_train_acc = best_train_acc
        final_test_acc = best_test_acc

        print(
            f'  Best Val Acc for subject {test_sub_id}: {best_val_acc:.2f}% '
            f'(balanced {best_val_balanced_acc:.2f}%), '
            f'Best Test Acc: {best_test_acc:.2f}% '
            f'(balanced {best_test_balanced_acc:.2f}%)  '
            f'(stopped at epoch {stopped_epoch})'
        )
        print('  Fold Test Confusion Matrix:')
        print(format_confusion_matrix(best_test_confusion, label_names))

        fold_results.append(
            {
                'fold': fold + 1,
                'subject_id': test_sub_id,
                'stopped_epoch': stopped_epoch,
                'final_train_acc': final_train_acc,
                'final_test_acc': final_test_acc,
                'best_train_acc': best_train_acc,
                'best_val_loss': best_val_loss,
                'best_val_acc': best_val_acc,
                'best_val_balanced_acc': best_val_balanced_acc,
                'best_test_loss': best_test_loss,
                'best_test_acc': best_test_acc,
                'best_test_balanced_acc': best_test_balanced_acc,
                'best_test_confusion': best_test_confusion,
            }
        )

        last_line = (
            f'Fold {fold + 1:>2}/{len(all_subject_ids)} (Subject {test_sub_id:>3}) | '
            f'Model: {model_name:<4} | '
            f'Stopped [{stopped_epoch}/{num_epochs}] '
            f'Final Train Acc: {final_train_acc:.2f}%, Final Test Acc: {final_test_acc:.2f}% | '
            f'Best Train Acc: {best_train_acc:.2f}%, '
            f'Best Test Loss: {best_test_loss:.4f}, Best Test Acc: {best_test_acc:.2f}%, '
            f'Best Test Balanced Acc: {best_test_balanced_acc:.2f}%\n'
        )
        with open(result_filename, 'a', encoding='utf-8') as f:
            f.write(last_line)
            f.write('Fold Test Confusion Matrix\n')
            f.write(format_confusion_matrix(best_test_confusion, label_names))
            f.write('\n')

    writer.close()

    if not fold_results:
        raise RuntimeError('No fold results were produced. Please check dataset splits.')

    summary = summarize_results(fold_results)
    append_summary(result_filename, summary)
    aggregated_confusion = np.sum(
        [item['best_test_confusion'] for item in fold_results],
        axis=0,
    )
    append_confusion_summary(result_filename, aggregated_confusion, label_names)

    print(f"\nMean Best Test Acc: {summary['mean_best_test_acc']:.2f}%")
    print(f"Std Best Test Acc: {summary['std_best_test_acc']:.2f}")
    print(f"Mean Best Test Balanced Acc: {summary['mean_best_test_balanced_acc']:.2f}%")
    print(f"Mean Final Train Acc: {summary['mean_final_train_acc']:.2f}%")
    print(f"Mean Final Test Acc: {summary['mean_final_test_acc']:.2f}%")
    print('\nAggregated Test Confusion Matrix:')
    print(format_confusion_matrix(aggregated_confusion, label_names))
    print(f'\nTensorBoard 日志已保存到 {log_dir}')
    print('运行 tensorboard --logdir=runs 查看训练曲线')
    print(f'\n实验结果已保存至 {result_filename}')


if __name__ == '__main__':
    main()
