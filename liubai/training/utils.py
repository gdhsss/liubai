import copy

import numpy as np
import torch


def collate_fn(batch):
    """将 dict 列表转为 (rr_intervals, hrv, labels) 元组。"""
    rr = torch.stack([item['rr_intervals'] for item in batch])
    labels = torch.tensor([item['label'] for item in batch], dtype=torch.long)
    return rr, labels


def augment_jitter(rr, sigma=0.02):
    """对每个 RR 值乘以 (1 + ε), ε ~ U(-sigma, sigma)。"""
    noise = 1.0 + (torch.rand_like(rr) * 2 - 1) * sigma
    return rr * noise


def augment_noise(rr, sigma=0.01):
    """叠加高斯噪声 N(0, sigma^2)。"""
    return rr + torch.randn_like(rr) * sigma


def augment_time_shift(rr, max_shift=5):
    """循环位移 RR 序列，偏移量随机。"""
    shift = torch.randint(-max_shift, max_shift + 1, (1,)).item()
    return torch.roll(rr, shifts=shift, dims=-1)



def train_epoch(
    model,
    dataloader,
    criterion,
    optimizer,
    device,
    epoch=0,
    use_augment=False,
    use_mixup=False,
    mixup_alpha=0.0,
):
    """训练一个 epoch。"""
    del epoch

    model.train()
    total_loss = 0.0
    correct = 0
    total = 0

    for rr_intervals, labels in dataloader:
        rr_intervals = rr_intervals.to(device)
        labels = labels.to(device)



        optimizer.zero_grad()
        outputs = model(rr_intervals)
        loss = criterion(outputs, labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        total_loss += loss.item()
        predicted = torch.max(outputs.data, 1)[1]
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

    avg_loss = total_loss / len(dataloader)
    accuracy = 100.0 * correct / total
    return avg_loss, accuracy


def validate(model, dataloader, criterion, device):
    """验证模型。"""
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for rr_intervals, labels in dataloader:
            rr_intervals = rr_intervals.to(device)
            labels = labels.to(device)

            outputs = model(rr_intervals)
            loss = criterion(outputs, labels)

            total_loss += loss.item()
            predicted = torch.max(outputs.data, 1)[1]
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    avg_loss = total_loss / len(dataloader)
    accuracy = 100.0 * correct / total
    return avg_loss, accuracy


def validate_with_confusion(model, dataloader, criterion, device, num_classes):
    """验证模型，并返回混淆矩阵。"""
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    confusion = torch.zeros((num_classes, num_classes), dtype=torch.long)

    with torch.no_grad():
        for rr_intervals, labels in dataloader:
            rr_intervals = rr_intervals.to(device)
            labels = labels.to(device)

            outputs = model(rr_intervals)
            loss = criterion(outputs, labels)

            total_loss += loss.item()
            predicted = torch.max(outputs.data, 1)[1]
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

            pairs = labels.cpu() * num_classes + predicted.cpu()
            confusion += torch.bincount(
                pairs,
                minlength=num_classes * num_classes,
            ).reshape(num_classes, num_classes)

    avg_loss = total_loss / len(dataloader)
    accuracy = 100.0 * correct / total
    return avg_loss, accuracy, confusion.numpy()


def format_confusion_matrix(confusion, label_names=None):
    label_names = label_names or {}
    headers = ['True\\Pred']
    headers.extend(str(label_names.get(i, i)) for i in range(confusion.shape[1]))

    rows = [headers]
    for i in range(confusion.shape[0]):
        row = [str(label_names.get(i, i))]
        row.extend(str(int(v)) for v in confusion[i])
        rows.append(row)

    widths = [max(len(row[col]) for row in rows) for col in range(len(headers))]
    lines = []
    for row_idx, row in enumerate(rows):
        line = ' | '.join(value.rjust(widths[col]) for col, value in enumerate(row))
        lines.append(line)
        if row_idx == 0:
            lines.append('-+-'.join('-' * width for width in widths))
    return '\n'.join(lines)


def confusion_classification_report(confusion, label_names=None):
    label_names = label_names or {}
    rows = []
    for i in range(confusion.shape[0]):
        tp = float(confusion[i, i])
        support = float(confusion[i].sum())
        predicted = float(confusion[:, i].sum())
        precision = tp / predicted if predicted > 0 else 0.0
        recall = tp / support if support > 0 else 0.0
        f1 = (
            2.0 * precision * recall / (precision + recall)
            if precision + recall > 0
            else 0.0
        )
        rows.append(
            {
                'label': i,
                'name': label_names.get(i, str(i)),
                'precision': precision,
                'recall': recall,
                'f1': f1,
                'support': int(support),
            }
        )
    return rows


def confusion_balanced_accuracy(confusion):
    recalls = []
    for i in range(confusion.shape[0]):
        support = float(confusion[i].sum())
        if support > 0:
            recalls.append(float(confusion[i, i]) / support)
    return 100.0 * float(np.mean(recalls)) if recalls else 0.0


class EarlyStopping:
    """监控验证指标，连续 patience 个 epoch 无改善则停止训练并恢复最优权重。"""

    def __init__(self, patience=30, min_delta=1e-4, mode='min'):
        if mode not in {'min', 'max'}:
            raise ValueError("mode must be either 'min' or 'max'")
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.best_score = float('inf') if mode == 'min' else -float('inf')
        self.best_weights = None
        self.counter = 0

    def step(self, score, model):
        if self.mode == 'min':
            improved = score < self.best_score - self.min_delta
        else:
            improved = score > self.best_score + self.min_delta

        if improved:
            self.best_score = score
            self.best_weights = copy.deepcopy(model.state_dict())
            self.counter = 0
        else:
            self.counter += 1

    def should_stop(self):
        return self.counter >= self.patience

    def restore_best(self, model):
        if self.best_weights is not None:
            model.load_state_dict(self.best_weights)


def write_result_header(result_filename, title, config_lines):
    with open(result_filename, 'w', encoding='utf-8') as f:
        f.write(f'{title}\n')
        f.write('=' * 80 + '\n')
        for line in config_lines:
            f.write(f'{line}\n')
        f.write('=' * 80 + '\n')


def summarize_results(fold_results):
    best_test_accs = np.array([item['best_test_acc'] for item in fold_results], dtype=np.float32)
    best_test_balanced_accs = np.array(
        [item['best_test_balanced_acc'] for item in fold_results],
        dtype=np.float32,
    )
    best_test_losses = np.array([item['best_test_loss'] for item in fold_results], dtype=np.float32)
    train_accs = np.array([item['best_train_acc'] for item in fold_results], dtype=np.float32)
    final_train_accs = np.array([item['final_train_acc'] for item in fold_results], dtype=np.float32)
    final_test_accs = np.array([item['final_test_acc'] for item in fold_results], dtype=np.float32)

    best_idx = int(np.argmax(best_test_accs))
    worst_idx = int(np.argmin(best_test_accs))

    return {
        'mean_best_test_acc': float(best_test_accs.mean()),
        'std_best_test_acc': float(best_test_accs.std()),
        'mean_best_test_balanced_acc': float(best_test_balanced_accs.mean()),
        'std_best_test_balanced_acc': float(best_test_balanced_accs.std()),
        'mean_best_test_loss': float(best_test_losses.mean()),
        'mean_best_train_acc': float(train_accs.mean()),
        'mean_final_train_acc': float(final_train_accs.mean()),
        'mean_final_test_acc': float(final_test_accs.mean()),
        'best_fold': fold_results[best_idx],
        'worst_fold': fold_results[worst_idx],
    }


def append_summary(result_filename, summary):
    with open(result_filename, 'a', encoding='utf-8') as f:
        f.write('\n' + '=' * 80 + '\n')
        f.write('Summary\n')
        f.write(f"Mean Best Test Acc: {summary['mean_best_test_acc']:.2f}%\n")
        f.write(f"Std Best Test Acc: {summary['std_best_test_acc']:.2f}\n")
        f.write(
            f"Mean Best Test Balanced Acc: "
            f"{summary['mean_best_test_balanced_acc']:.2f}%\n"
        )
        f.write(
            f"Std Best Test Balanced Acc: "
            f"{summary['std_best_test_balanced_acc']:.2f}\n"
        )
        f.write(f"Mean Best Test Loss: {summary['mean_best_test_loss']:.4f}\n")
        f.write(f"Mean Best Train Acc: {summary['mean_best_train_acc']:.2f}%\n")
        f.write(f"Mean Final Train Acc: {summary['mean_final_train_acc']:.2f}%\n")
        f.write(f"Mean Final Test Acc: {summary['mean_final_test_acc']:.2f}%\n")
        f.write(
            f"Best Fold: Subject {summary['best_fold']['subject_id']}, "
            f"Best Test Acc {summary['best_fold']['best_test_acc']:.2f}%, "
            f"Balanced {summary['best_fold']['best_test_balanced_acc']:.2f}%\n"
        )
        f.write(
            f"Worst Fold: Subject {summary['worst_fold']['subject_id']}, "
            f"Best Test Acc {summary['worst_fold']['best_test_acc']:.2f}%, "
            f"Balanced {summary['worst_fold']['best_test_balanced_acc']:.2f}%\n"
        )


def append_confusion_summary(result_filename, confusion, label_names=None):
    report = confusion_classification_report(confusion, label_names)
    macro_f1 = float(np.mean([item['f1'] for item in report]))
    balanced_acc = float(np.mean([item['recall'] for item in report]))

    with open(result_filename, 'a', encoding='utf-8') as f:
        f.write('\n' + '=' * 80 + '\n')
        f.write('Aggregated Test Confusion Matrix\n')
        f.write('Rows are true labels, columns are predicted labels.\n')
        f.write(format_confusion_matrix(confusion, label_names))
        f.write('\n\nPer-class metrics\n')
        f.write('Label | Precision | Recall | F1 | Support\n')
        f.write('--- | ---: | ---: | ---: | ---:\n')
        for item in report:
            f.write(
                f"{item['label']} {item['name']} | "
                f"{item['precision']:.4f} | {item['recall']:.4f} | "
                f"{item['f1']:.4f} | {item['support']}\n"
            )
        f.write(f'\nMacro F1: {macro_f1:.4f}\n')
        f.write(f'Balanced Accuracy: {balanced_acc:.4f}\n')
