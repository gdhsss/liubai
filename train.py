import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from torch.utils.tensorboard import SummaryWriter
from rr_dataloader import RRIntervalGroupDataset
import numpy as np


class CNNLSTM(nn.Module):
    """CNN+LSTM分类模型"""
    def __init__(self, hidden_dim=128, lstm_layers=2, num_classes=2, dropout=0.3):
        super(CNNLSTM, self).__init__()

        # CNN层：提取局部特征
        self.conv1 = nn.Conv1d(in_channels=1, out_channels=64, kernel_size=5, padding=2)
        self.conv2 = nn.Conv1d(in_channels=64, out_channels=128, kernel_size=5, padding=2)
        self.bn1 = nn.BatchNorm1d(64)
        self.bn2 = nn.BatchNorm1d(128)
        self.pool = nn.MaxPool1d(kernel_size=2)
        self.dropout_conv = nn.Dropout(dropout)

        # LSTM层：捕捉时序依赖
        self.lstm = nn.LSTM(
            input_size=128,
            hidden_size=hidden_dim,
            num_layers=lstm_layers,
            batch_first=True,
            dropout=dropout if lstm_layers > 1 else 0,
            bidirectional=True
        )

        # 全连接层
        self.fc1 = nn.Linear(hidden_dim * 2, 64)  # *2 因为是双向LSTM
        self.fc2 = nn.Linear(64, num_classes)
        self.dropout = nn.Dropout(dropout)
        self.relu = nn.ReLU()

    def forward(self, x):
        # x shape: (batch, seq_len)

        # CNN提取特征
        x = x.unsqueeze(1)  # (batch, 1, seq_len)
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.pool(x)
        x = self.dropout_conv(x)

        x = self.relu(self.bn2(self.conv2(x)))
        x = self.pool(x)
        x = self.dropout_conv(x)

        # 转换维度用于LSTM
        x = x.permute(0, 2, 1)  # (batch, seq_len, channels)

        # LSTM处理序列
        lstm_out, (hidden, cell) = self.lstm(x)

        # 使用最后一个时间步的输出
        x = lstm_out[:, -1, :]  # (batch, hidden_dim*2)

        # 全连接分类
        x = self.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)

        return x


def collate_fn(batch):
    """将dict列表转为 (rr_intervals, labels) 元组"""
    rr = torch.stack([item['rr_intervals'] for item in batch])
    labels = torch.tensor([item['label'] for item in batch], dtype=torch.long)
    return rr, labels


def train_epoch(model, dataloader, criterion, optimizer, device, epoch=0):
    """训练一个epoch"""
    model.train()
    total_loss = 0
    correct = 0
    total = 0
    for batch_idx, batch_data in enumerate(dataloader):
        rr_intervals, labels = batch_data
        rr_intervals = rr_intervals.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        outputs = model(rr_intervals)
        loss = criterion(outputs, labels)

        loss.backward()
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
            rr_intervals, labels = batch_data

            rr_intervals = rr_intervals.to(device)
            labels = labels.to(device)

            outputs = model(rr_intervals)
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
    data_folder = 'data_ecg_Our_VA'
    batch_size = 32
    num_epochs = 100
    learning_rate = 0.001
    hidden_dim = 64
    lstm_layers = 1
    num_classes = 4
    dropout = 0.5

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'使用设备: {device}')

    # ==================== 加载数据集 ====================
    print('\n加载数据集...')
    dataset = RRIntervalGroupDataset(
        data_folder=data_folder,
        group_size=30,
        sampling_rate=130,
        normalize=False
    )

    all_subject_ids = dataset.get_all_subject_ids()
    print(f'\n共 {len(all_subject_ids)} 个被试，开始LOSO交叉验证...')
    print('=' * 70)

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

        # 每折重新初始化模型
        model = CNNLSTM(
            hidden_dim=hidden_dim,
            lstm_layers=lstm_layers,
            num_classes=num_classes,
            dropout=dropout
        ).to(device)

        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-3)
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
        print(f"arerage Test Acc for subject {test_sub_id}: {np.mean(test_accs):.2f}%")

    writer.close()
    print('\nTensorBoard 日志已保存到 runs/CNNLSTM_LOSO')
    print('运行 tensorboard --logdir=runs 查看训练曲线')

if __name__ == '__main__':
    main()
