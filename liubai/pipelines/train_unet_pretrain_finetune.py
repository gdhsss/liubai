import argparse
import os
import random
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from torch.utils.tensorboard import SummaryWriter

from liubai.datasets.rr_interval import RRIntervalGroupDataset
from liubai.models.unet import UNetClassifier1D
from liubai.training.utils import collate_fn, train_epoch, validate


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            'Pretrain UNet on a full RRI dataset, then fine-tune on 10% '
            'and test on 90% separately for each subject on another dataset.'
        )
    )
    parser.add_argument('--pretrain-npy', default='all_subjects_ppg_rri_data.npy')
    parser.add_argument('--finetune-npy', default='all_subjects_data.npy')

    parser.add_argument('--pretrain-group-size', type=int, default=55)
    parser.add_argument('--pretrain-window-seconds', type=float, default=55.0)
    parser.add_argument('--pretrain-stride-seconds', type=float, default=30.0)
    parser.add_argument('--finetune-group-size', type=int, default=55)
    parser.add_argument('--finetune-window-seconds', type=float, default=55.0)
    parser.add_argument('--finetune-stride-seconds', type=float, default=30.0)

    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--pretrain-epochs', type=int, default=100)
    parser.add_argument('--finetune-epochs', type=int, default=30)
    parser.add_argument('--pretrain-lr', type=float, default=1e-3)
    parser.add_argument('--finetune-lr', type=float, default=1e-4)
    parser.add_argument('--weight-decay', type=float, default=1e-4)
    parser.add_argument(
        '--finetune-ratio',
        type=float,
        default=0.1,
        help='Per-subject ratio used for fine-tuning. The rest is used for testing.',
    )
    parser.add_argument('--seed', type=int, default=42)

    parser.add_argument('--base-channels', type=int, default=32)
    parser.add_argument('--hidden-dim', type=int, default=64)
    parser.add_argument('--dropout', type=float, default=0.3)
    parser.add_argument('--num-classes', type=int, default=2)
    parser.add_argument(
        '--pretrained-checkpoint',
        default=None,
        help='Optional checkpoint to load instead of running the pretraining stage.',
    )
    parser.add_argument(
        '--save-finetuned',
        action='store_true',
        help='Save one fine-tuned checkpoint per subject.',
    )
    return parser.parse_args()


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_dataset(npy_path, group_size, window_seconds, stride_seconds):
    return RRIntervalGroupDataset(
        npy_path=npy_path,
        group_size=group_size,
        window_seconds=window_seconds,
        stride_seconds=stride_seconds,
        sampling_rate=130,
        normalize=True,
        rr_min=300.0,
        rr_max=2000.0,
        zscore_normalize=True,
    )


def build_model(args, device):
    return UNetClassifier1D(
        in_channels=1,
        num_classes=args.num_classes,
        base_channels=args.base_channels,
        hidden_dim=args.hidden_dim,
        dropout=args.dropout,
    ).to(device)


def label_counts(dataset, indices=None):
    labels = dataset.labels if indices is None else dataset.labels[np.asarray(indices)]
    values, counts = np.unique(labels, return_counts=True)
    return {int(value): int(count) for value, count in zip(values, counts)}


def split_subject_indices(dataset, subject_id, finetune_ratio, seed):
    indices = np.asarray(dataset.get_subject_indices(subject_id), dtype=np.int64)
    if len(indices) < 2:
        return indices.tolist(), []

    labels = dataset.labels[indices]
    rng = np.random.default_rng(seed + int(subject_id))
    train_indices = []
    test_indices = []

    for label in sorted(np.unique(labels).tolist()):
        label_indices = indices[labels == label].copy()
        rng.shuffle(label_indices)
        if len(label_indices) == 1:
            train_indices.extend(label_indices.tolist())
            continue

        n_train = max(1, int(round(len(label_indices) * finetune_ratio)))
        n_train = min(n_train, len(label_indices) - 1)
        train_indices.extend(label_indices[:n_train].tolist())
        test_indices.extend(label_indices[n_train:].tolist())

    if not test_indices and len(train_indices) > 1:
        rng.shuffle(train_indices)
        test_indices.append(train_indices.pop())

    rng.shuffle(train_indices)
    rng.shuffle(test_indices)
    return train_indices, test_indices


def load_model_state(model, checkpoint_path, device):
    checkpoint = torch.load(checkpoint_path, map_location=device)
    state_dict = checkpoint.get('model_state_dict', checkpoint)
    model.load_state_dict(state_dict)
    return checkpoint


def run_pretraining(args, device, timestamp, writer):
    print('\n[1/2] 加载预训练数据集...')
    pretrain_dataset = build_dataset(
        args.pretrain_npy,
        args.pretrain_group_size,
        args.pretrain_window_seconds,
        args.pretrain_stride_seconds,
    )
    if len(pretrain_dataset) == 0:
        raise RuntimeError('Pretraining dataset produced 0 samples. Check window/group settings.')

    print(
        f'预训练样本: {len(pretrain_dataset)}, '
        f'被试: {len(pretrain_dataset.get_all_subject_ids())}, '
        f'标签: {label_counts(pretrain_dataset)}'
    )

    pretrain_loader = DataLoader(
        pretrain_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate_fn,
    )
    model = build_model(args, device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(
        model.parameters(),
        lr=args.pretrain_lr,
        weight_decay=args.weight_decay,
    )

    print(f'\n开始全量预训练: epochs={args.pretrain_epochs}, lr={args.pretrain_lr:g}')
    final_loss = None
    final_acc = None
    for epoch in range(args.pretrain_epochs):
        train_loss, train_acc = train_epoch(
            model,
            pretrain_loader,
            criterion,
            optimizer,
            device,
            epoch=epoch,
        )
        final_loss = train_loss
        final_acc = train_acc
        writer.add_scalar('Pretrain/Loss', train_loss, epoch)
        writer.add_scalar('Pretrain/Accuracy', train_acc, epoch)

        if epoch == 0 or (epoch + 1) % 10 == 0 or (epoch + 1) == args.pretrain_epochs:
            print(
                f'  Pretrain Epoch [{epoch + 1}/{args.pretrain_epochs}] '
                f'Loss: {train_loss:.4f}, Acc: {train_acc:.2f}%'
            )

    checkpoint = {
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'epoch': args.pretrain_epochs,
        'train_loss': final_loss,
        'train_acc': final_acc,
        'timestamp': timestamp,
        'config': vars(args),
    }

    os.makedirs('checkpoints', exist_ok=True)
    ckpt_path = f'checkpoints/UNET_PRETRAIN_{timestamp}.pt'
    latest_path = 'checkpoints/UNET_PRETRAIN_latest.pt'
    torch.save(checkpoint, ckpt_path)
    torch.save(checkpoint, latest_path)
    print(f'预训练权重已保存: {ckpt_path}')
    return checkpoint, ckpt_path, latest_path


def run_finetuning(args, device, timestamp, writer, pretrained_state):
    print('\n[2/2] 加载 fine-tune 数据集...')
    finetune_dataset = build_dataset(
        args.finetune_npy,
        args.finetune_group_size,
        args.finetune_window_seconds,
        args.finetune_stride_seconds,
    )
    if len(finetune_dataset) == 0:
        raise RuntimeError('Fine-tune dataset produced 0 samples. Check window/group settings.')

    subject_ids = finetune_dataset.get_all_subject_ids()
    print(
        f'Fine-tune 总样本: {len(finetune_dataset)}, '
        f'被试: {len(subject_ids)}, 标签: {label_counts(finetune_dataset)}'
    )

    criterion = nn.CrossEntropyLoss()
    fold_results = []
    state_dict = pretrained_state.get('model_state_dict', pretrained_state)

    for fold, subject_id in enumerate(subject_ids):
        train_indices, test_indices = split_subject_indices(
            finetune_dataset,
            subject_id,
            args.finetune_ratio,
            args.seed,
        )

        print(
            f'\n--- Subject {subject_id} ({fold + 1}/{len(subject_ids)}) ---\n'
            f'  train={len(train_indices)} {label_counts(finetune_dataset, train_indices)} | '
            f'test={len(test_indices)} {label_counts(finetune_dataset, test_indices)}'
        )

        if not train_indices or not test_indices:
            print('  跳过: train 或 test 样本为空')
            continue

        train_loader = DataLoader(
            Subset(finetune_dataset, train_indices),
            batch_size=args.batch_size,
            shuffle=True,
            collate_fn=collate_fn,
        )
        test_loader = DataLoader(
            Subset(finetune_dataset, test_indices),
            batch_size=args.batch_size,
            shuffle=False,
            collate_fn=collate_fn,
        )

        model = build_model(args, device)
        model.load_state_dict(state_dict)
        optimizer = optim.Adam(
            model.parameters(),
            lr=args.finetune_lr,
            weight_decay=args.weight_decay,
        )

        final_train_loss = None
        final_train_acc = None
        for epoch in range(args.finetune_epochs):
            train_loss, train_acc = train_epoch(
                model,
                train_loader,
                criterion,
                optimizer,
                device,
                epoch=epoch,
            )
            final_train_loss = train_loss
            final_train_acc = train_acc
            writer.add_scalar(f'Finetune/Subject_{subject_id}/TrainLoss', train_loss, epoch)
            writer.add_scalar(f'Finetune/Subject_{subject_id}/TrainAcc', train_acc, epoch)

            if epoch == 0 or (epoch + 1) % 10 == 0 or (epoch + 1) == args.finetune_epochs:
                print(
                    f'  Fine-tune Epoch [{epoch + 1}/{args.finetune_epochs}] '
                    f'Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%'
                )

        test_loss, test_acc = validate(model, test_loader, criterion, device)
        writer.add_scalar(f'Finetune/Subject_{subject_id}/TestLoss', test_loss, 0)
        writer.add_scalar(f'Finetune/Subject_{subject_id}/TestAcc', test_acc, 0)
        print(f'  Final Test Loss: {test_loss:.4f}, Final Test Acc: {test_acc:.2f}%')

        subject_ckpt = None
        if args.save_finetuned:
            os.makedirs('checkpoints', exist_ok=True)
            subject_ckpt = f'checkpoints/UNET_FINETUNE_sub{subject_id}_{timestamp}.pt'
            torch.save(
                {
                    'model_state_dict': model.state_dict(),
                    'subject_id': subject_id,
                    'timestamp': timestamp,
                    'config': vars(args),
                    'train_indices': train_indices,
                    'test_indices': test_indices,
                    'test_loss': test_loss,
                    'test_acc': test_acc,
                },
                subject_ckpt,
            )

        fold_results.append(
            {
                'subject_id': int(subject_id),
                'train_samples': len(train_indices),
                'test_samples': len(test_indices),
                'train_label_counts': label_counts(finetune_dataset, train_indices),
                'test_label_counts': label_counts(finetune_dataset, test_indices),
                'final_train_loss': final_train_loss,
                'final_train_acc': final_train_acc,
                'test_loss': test_loss,
                'test_acc': test_acc,
                'checkpoint': subject_ckpt,
            }
        )

    if not fold_results:
        raise RuntimeError('No fine-tune/test results were produced.')

    return fold_results


def write_results(args, timestamp, device, pretrain_ckpt, latest_ckpt, fold_results):
    os.makedirs('results', exist_ok=True)
    result_path = Path(f'results/UNET_PRETRAIN_FINETUNE_{timestamp}.txt')
    test_accs = np.asarray([item['test_acc'] for item in fold_results], dtype=np.float32)
    train_accs = np.asarray([item['final_train_acc'] for item in fold_results], dtype=np.float32)
    best = fold_results[int(np.argmax(test_accs))]
    worst = fold_results[int(np.argmin(test_accs))]

    with result_path.open('w', encoding='utf-8') as f:
        f.write('UNet 预训练 + 个体 10/90 Fine-tuning/Test 结果\n')
        f.write('=' * 80 + '\n')
        f.write(f'Time: {timestamp}\n')
        f.write(
            f'Device: {device}\n'
            f'Pretrain Data: {args.pretrain_npy}\n'
            f'Fine-tune Data: {args.finetune_npy}\n'
        )
        f.write(
            f'Pretrain: group={args.pretrain_group_size}, '
            f'window={args.pretrain_window_seconds:g}, '
            f'stride={args.pretrain_stride_seconds:g}, '
            f'epochs={args.pretrain_epochs}, lr={args.pretrain_lr:g}\n'
        )
        f.write(
            f'Fine-tune: group={args.finetune_group_size}, '
            f'window={args.finetune_window_seconds:g}, '
            f'stride={args.finetune_stride_seconds:g}, '
            f'epochs={args.finetune_epochs}, lr={args.finetune_lr:g}, '
            f'finetune_ratio={args.finetune_ratio:g}, '
            f'test_ratio={1.0 - args.finetune_ratio:g}, seed={args.seed}\n'
        )
        f.write(f'Pretrain Checkpoint: {pretrain_ckpt}\n')
        f.write(f'Latest Pretrain Checkpoint: {latest_ckpt}\n')
        f.write('=' * 80 + '\n')

        for item in fold_results:
            f.write(
                f"Subject {item['subject_id']:>3} | "
                f"Train {item['train_samples']:>4} {item['train_label_counts']} | "
                f"Test {item['test_samples']:>3} {item['test_label_counts']} | "
                f"Final Train Acc {item['final_train_acc']:.2f}% | "
                f"Test Loss {item['test_loss']:.4f} | "
                f"Test Acc {item['test_acc']:.2f}%\n"
            )

        f.write('\n' + '=' * 80 + '\n')
        f.write('Summary\n')
        f.write(f'Mean Test Acc: {test_accs.mean():.2f}%\n')
        f.write(f'Std Test Acc: {test_accs.std():.2f}\n')
        f.write(f'Mean Final Train Acc: {train_accs.mean():.2f}%\n')
        f.write(
            f"Best Subject: {best['subject_id']}, Test Acc {best['test_acc']:.2f}%\n"
        )
        f.write(
            f"Worst Subject: {worst['subject_id']}, Test Acc {worst['test_acc']:.2f}%\n"
        )

    return result_path, {
        'mean_test_acc': float(test_accs.mean()),
        'std_test_acc': float(test_accs.std()),
        'mean_final_train_acc': float(train_accs.mean()),
        'best_subject': best,
        'worst_subject': worst,
    }


def main():
    args = parse_args()
    seed_everything(args.seed)
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    os.makedirs('runs', exist_ok=True)
    writer = SummaryWriter(log_dir=f'runs/UNET_PRETRAIN_FINETUNE_{timestamp}')
    print(f'使用设备: {device}')
    print(f'TensorBoard: runs/UNET_PRETRAIN_FINETUNE_{timestamp}')

    if args.pretrained_checkpoint:
        print(f'\n[1/2] 跳过预训练，加载已有权重: {args.pretrained_checkpoint}')
        model = build_model(args, device)
        pretrained_state = load_model_state(model, args.pretrained_checkpoint, device)
        pretrain_ckpt = args.pretrained_checkpoint
        latest_ckpt = args.pretrained_checkpoint
    else:
        pretrained_state, pretrain_ckpt, latest_ckpt = run_pretraining(
            args,
            device,
            timestamp,
            writer,
        )

    fold_results = run_finetuning(args, device, timestamp, writer, pretrained_state)
    writer.close()

    result_path, summary = write_results(
        args,
        timestamp,
        device,
        pretrain_ckpt,
        latest_ckpt,
        fold_results,
    )

    print('\n训练完成')
    print(f"Mean Test Acc: {summary['mean_test_acc']:.2f}%")
    print(f"Std Test Acc: {summary['std_test_acc']:.2f}")
    print(
        f"Best Subject: {summary['best_subject']['subject_id']} "
        f"({summary['best_subject']['test_acc']:.2f}%)"
    )
    print(
        f"Worst Subject: {summary['worst_subject']['subject_id']} "
        f"({summary['worst_subject']['test_acc']:.2f}%)"
    )
    print(f'结果文件: {result_path}')


if __name__ == '__main__':
    main()
