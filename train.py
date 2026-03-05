import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from torch.utils.tensorboard import SummaryWriter
from rr_dataloader import RRIntervalGroupDataset
import numpy as np
import os
from datetime import datetime


class CNNLSTM(nn.Module):
    """CNN+LSTM分类模型，可选融合 SDNN、RMSSD 等 HRV 标量特征"""
    def __init__(self, hidden_dim=128, lstm_layers=2, num_classes=2, dropout=0.3, use_hrv=True, hrv_dim=2):
        super(CNNLSTM, self).__init__()
        self.use_hrv = use_hrv
        self.hrv_dim = hrv_dim

        # CNN层：提取局部特征
        self.conv1 = nn.Conv1d(in_channels=1, out_channels=64, kernel_size=5, padding=2)
        self.conv2 = nn.Conv1d(in_channels=64, out_channels=128, kernel_size=5, padding=2)
        self.bn1 = nn.BatchNorm1d(64)
        self.bn2 = nn.BatchNorm1d(128)
        self.pool = nn.MaxPool1d(kernel_size=2)
        self.dropout_conv = nn.Dropout(dropout)

        # LSTM层：捕捉时序依赖（60 -> pool 30 个时间步）
        self.lstm = nn.LSTM(
            input_size=128,
            hidden_size=hidden_dim,
            num_layers=lstm_layers,
            batch_first=True,
            dropout=dropout if lstm_layers > 1 else 0,
            bidirectional=True
        )

        # 全连接层：LSTM 输出 + 可选 HRV 特征
        lstm_out_dim = hidden_dim * 2
        fc1_in = lstm_out_dim + (hrv_dim if use_hrv else 0)
        self.fc1 = nn.Linear(fc1_in, 64)
        self.fc2 = nn.Linear(64, num_classes)
        self.dropout = nn.Dropout(dropout)
        self.relu = nn.ReLU()

        # HRV 标量归一化尺度（ms -> 约 0~2 范围，便于与 LSTM 输出联合）
        self.hrv_scale = 150.0

    def forward(self, x, hrv=None):
        # x shape: (batch, seq_len)，seq_len=60
        # hrv shape: (batch, 2) 即 [sdnn, rmssd]，单位 ms

        # CNN 提取特征
        x = x.unsqueeze(1)  # (batch, 1, seq_len)
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.pool(x)          # 60 -> 30
        x = self.dropout_conv(x)

        x = self.relu(self.bn2(self.conv2(x)))
        x = self.dropout_conv(x)

        x = x.permute(0, 2, 1)  # (batch, seq_len, channels)
        lstm_out, _ = self.lstm(x)
        x = lstm_out[:, -1, :]    # (batch, hidden_dim*2)

        if self.use_hrv and hrv is not None:
            hrv_norm = hrv / self.hrv_scale
            x = torch.cat([x, hrv_norm], dim=1)

        x = self.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        return x


def collate_fn(batch):
    """将 dict 列表转为 (rr_intervals, hrv, labels) 元组，hrv 为 (batch, 2) [sdnn, rmssd]"""
    rr = torch.stack([item['rr_intervals'] for item in batch])
    hrv = torch.tensor([[item['sdnn'], item['rmssd']] for item in batch], dtype=torch.float32)
    labels = torch.tensor([item['label'] for item in batch], dtype=torch.long)
    return rr, hrv, labels


def train_epoch(model, dataloader, criterion, optimizer, device, epoch=0):
    """训练一个epoch"""
    model.train()
    total_loss = 0
    correct = 0
    total = 0
    for batch_idx, batch_data in enumerate(dataloader):
        rr_intervals, hrv, labels = batch_data
        rr_intervals = rr_intervals.to(device)
        hrv = hrv.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        outputs = model(rr_intervals, hrv)
        loss = criterion(outputs, labels)

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        total_loss += loss.item()
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

    avg_loss = total_loss / len(dataloader)
    accuracy = 100 * correct / total

    return avg_loss, accuracy


def validate(model, dataloader, criterion, device):
    """验证模型"""
    model.eval()
    total_loss = 0
    correct = 0
    total = 0

    with torch.no_grad():
        for batch_data in dataloader:
            rr_intervals, hrv, labels = batch_data

            rr_intervals = rr_intervals.to(device)
            hrv = hrv.to(device)
            labels = labels.to(device)

            outputs = model(rr_intervals, hrv)
            loss = criterion(outputs, labels)

            total_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    avg_loss = total_loss / len(dataloader)
    accuracy = 100 * correct / total

    return avg_loss, accuracy


def main():
    # ==================== 配置参数 ====================
    npy_path = 'all_subjects_data.npy'
    batch_size = 32
    num_epochs = 100
    learning_rate = 0.001
    hidden_dim = 64
    lstm_layers = 2
    num_classes = 2
    dropout = 0.3

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'使用设备: {device}')

    # ==================== 加载数据集 ====================
    print('\n加载数据集...')
    dataset = RRIntervalGroupDataset(
        npy_path=npy_path,
        group_size=60,
        window_seconds=60,
        stride_seconds=60,
        sampling_rate=130,
        normalize=True,
        rr_min=300.0,
        rr_max=2000.0,
    )

    all_subject_ids = dataset.get_all_subject_ids()
    print(f'\n共 {len(all_subject_ids)} 个被试，开始LOSO交叉验证...')
    print('=' * 70)

    # ==================== 初始化结果文件 ====================
    os.makedirs('results', exist_ok=True)
    result_filename = f'results/LOSO_{datetime.now().strftime("%Y%m%d_%H%M%S")}.txt'


    # ==================== LOSO交叉验证 ====================
    results = {}
    writer = SummaryWriter(log_dir='runs/CNNLSTM_LOSO')

    for fold, test_sub_id in enumerate(all_subject_ids):
        print(f'\n--- Fold {fold + 1}/{len(all_subject_ids)}: 测试被试 {test_sub_id} ---')

        # 划分训练集和测试集索引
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
            train_subset, batch_size=batch_size, shuffle=True, collate_fn=collate_fn
        )
        test_loader = DataLoader(
            test_subset, batch_size=batch_size, shuffle=False, collate_fn=collate_fn
        )

        # 每折重新初始化模型（融合 RR 序列 + SDNN/RMSSD）
        model = CNNLSTM(
            hidden_dim=hidden_dim,
            lstm_layers=lstm_layers,
            num_classes=num_classes,
            dropout=dropout,
            use_hrv=True,
            hrv_dim=2,
        ).to(device)

        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-4)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', factor=0.5, patience=10
        )

        test_accs = []

        for epoch in range(num_epochs):
            train_loss, train_acc = train_epoch(
                model, train_loader, criterion, optimizer, device, epoch
            )
            test_loss, test_acc = validate(
                model, test_loader, criterion, device
            )
            scheduler.step(test_loss)
            test_accs.append(test_acc)

            # TensorBoard 记录
            global_step = epoch
            writer.add_scalars(f'Fold{fold}/Loss', {
                'Train': train_loss,
                'Test': test_loss
            }, global_step)
            writer.add_scalars(f'Fold{fold}/Accuracy', {
                'Train': train_acc,
                'Test': test_acc
            }, global_step)

            if (epoch + 1) % 10 == 0:
                print(f'  Epoch [{epoch+1}/{num_epochs}] '
                      f'Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%, '
                      f'Test Loss: {test_loss:.4f}, Test Acc: {test_acc:.2f}%')

        avg_test_acc = np.mean(test_accs)
        print(f"average Test Acc for subject {test_sub_id}: {avg_test_acc:.2f}%")

        # 记录最后一个 epoch 的结果到文件
        last_line = (f'Fold {fold + 1:>2}/{len(all_subject_ids)} (Subject {test_sub_id:>3}) | '
                     f'Epoch [{num_epochs}/{num_epochs}] '
                     f'Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%, '
                     f'Test Loss: {test_loss:.4f}, Test Acc: {test_acc:.2f}% | '
                     f'Avg Test Acc: {avg_test_acc:.2f}%\n')
        with open(result_filename, 'a', encoding='utf-8') as f:
            f.write(last_line)

    writer.close()
    print('\nTensorBoard 日志已保存到 runs/CNNLSTM_LOSO')
    print('运行 tensorboard --logdir=runs 查看训练曲线')
    print(f'\n实验结果已保存至 {result_filename}')

if __name__ == '__main__':
    main()
