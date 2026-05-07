"""
将 Continuous Thought Machine (CTM) 应用于 liubai ECG 数据集的 Video/Task 二分类任务。

数据流:
  RRIntervalGroupDataset → (B, 60) RR 序列 → reshape (B, 1, 60) → CTM → predictions (B, 2, T)
  可选: 将归一化 SDNN/RMSSD 追加为额外 token，输入变为 (B, 1, 62)

CTM 配置:
  backbone_type='none': 不使用图像骨干，每个 RR 值作为独立 token（LazyLinear 投影到 d_input）
  positional_embedding_type='none': 不使用位置编码
  out_dims=2, prediction_reshaper=[2]: 二分类输出，用于计算 softmax certainty

损失函数 (image_classification_loss):
  L = (L_best + L_certain) / 2
  L_best   = 各迭代中 CE 最小的那步
  L_certain = certainty (1-归一化熵) 最大的那步
"""

import sys
import os

# 将 CTM 根目录加入 sys.path，以便使用 models/utils 等模块
CTM_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'continuous-thought-machines')
sys.path.insert(0, CTM_ROOT)

import copy
from datetime import datetime

import torch
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from torch.utils.tensorboard import SummaryWriter

from rr_dataloader import RRIntervalGroupDataset
from models.ctm import ContinuousThoughtMachine
from utils.losses import image_classification_loss


# ==================== 数据工具 ====================

def collate_fn(batch):
    """将 dict 列表转为 (rr_intervals, hrv, labels) 元组"""
    rr = torch.stack([item['rr_intervals'] for item in batch])
    hrv = torch.tensor([[item['sdnn'], item['rmssd']] for item in batch], dtype=torch.float32)
    labels = torch.tensor([item['label'] for item in batch], dtype=torch.long)
    return rr, hrv, labels


def build_ctm_input(rr, hrv, use_hrv=True, hrv_scale=150.0):
    """
    组合 CTM 输入，形状 (B, 1, seq_len)。
    use_hrv=True 时将归一化 [sdnn, rmssd] 追加为末尾 2 个 token，
    使序列长度从 60 变为 62，CTM 注意力可主动关注这些 HRV token。
    """
    if use_hrv and hrv is not None:
        hrv_norm = hrv / hrv_scale          # (B, 2)，量纲统一至 ~[0, 1]
        x = torch.cat([rr, hrv_norm], dim=1)  # (B, 62)
    else:
        x = rr                               # (B, 60)
    return x.unsqueeze(1)                    # (B, 1, seq_len)


# ==================== 早停 ====================

class EarlyStopping:
    """监控 val_loss，连续 patience 个 epoch 无改善则停止并恢复最优权重。"""
    def __init__(self, patience=30, min_delta=1e-4):
        self.patience = patience
        self.min_delta = min_delta
        self.best_loss = float('inf')
        self.best_weights = None
        self.counter = 0

    def step(self, val_loss, model):
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.best_weights = copy.deepcopy(model.state_dict())
            self.counter = 0
        else:
            self.counter += 1

    def should_stop(self):
        return self.counter >= self.patience

    def restore_best(self, model):
        if self.best_weights is not None:
            model.load_state_dict(self.best_weights)


# ==================== 训练 / 验证 ====================

def train_epoch(model, dataloader, optimizer, device, use_hrv):
    model.train()
    total_loss, correct, total = 0.0, 0, 0

    for rr, hrv, labels in dataloader:
        rr, hrv, labels = rr.to(device), hrv.to(device), labels.to(device)

        x = build_ctm_input(rr, hrv, use_hrv=use_hrv)
        predictions, certainties, _ = model(x)
        # predictions: (B, 2, iterations)，certainties: (B, 2, iterations)

        loss, where_certain = image_classification_loss(predictions, certainties, labels)

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        total_loss += loss.item()
        batch_idx = torch.arange(predictions.size(0), device=device)
        # 取 certainty 最高那步的预测作为本轮准确率统计
        predicted = predictions[batch_idx, :, where_certain].argmax(dim=1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

    return total_loss / len(dataloader), 100.0 * correct / total


def validate(model, dataloader, device, use_hrv):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0

    with torch.no_grad():
        for rr, hrv, labels in dataloader:
            rr, hrv, labels = rr.to(device), hrv.to(device), labels.to(device)

            x = build_ctm_input(rr, hrv, use_hrv=use_hrv)
            predictions, certainties, _ = model(x)

            loss, where_certain = image_classification_loss(predictions, certainties, labels)

            total_loss += loss.item()
            batch_idx = torch.arange(predictions.size(0), device=device)
            predicted = predictions[batch_idx, :, where_certain].argmax(dim=1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    return total_loss / len(dataloader), 100.0 * correct / total


# ==================== 主函数 ====================

def main():
    # ---------- 数据集参数 ----------
    npy_path = 'all_subjects_data.npy'
    batch_size = 32

    # ---------- 训练参数 ----------
    num_epochs = 300
    learning_rate = 3e-4
    early_stop_patience = 30

    # ---------- 是否融合 HRV 特征 ----------
    use_hrv = True   # True: 将 SDNN/RMSSD 追加为末尾 2 个 token

    # ---------- CTM 超参数 ----------
    iterations = 10          # 内部思考迭代步数 T
    d_model = 256            # CTM 核心隐层维度 D
    d_input = 64             # 注意力键值投影维度
    heads = 4                # 多头注意力头数
    n_synch_out = 32         # 输出同步神经元数 D_out
    n_synch_action = 32      # 动作同步神经元数 D_action
    synapse_depth = 2        # 突触深度 (>1 使用 U-NET，=1 使用单层 MLP)
    memory_length = 5        # NLM 历史长度 M
    deep_nlms = True         # 使用双层 NLM（论文默认）
    memory_hidden_dims = 32  # NLM 中间层维度
    dropout = 0.1

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'使用设备: {device}')
    print(f'CTM 根目录: {CTM_ROOT}')

    # ==================== 加载数据集 ====================
    print('\n加载数据集...')
    dataset = RRIntervalGroupDataset(
        npy_path=npy_path,
        group_size=60,
        window_seconds=60,
        stride_seconds=30,
        sampling_rate=130,
        normalize=True,
        rr_min=300.0,
        rr_max=2000.0,
    )

    all_subject_ids = dataset.get_all_subject_ids()
    print(f'\n共 {len(all_subject_ids)} 个被试，开始 LOSO 交叉验证...')
    print('=' * 70)

    # ==================== 初始化结果文件 ====================
    os.makedirs('results', exist_ok=True)
    result_filename = f'results/CTM_LOSO_{datetime.now().strftime("%Y%m%d_%H%M%S")}.txt'
    writer = SummaryWriter(log_dir='runs/CTM_LOSO')

    # ==================== LOSO 交叉验证 ====================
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

        train_loader = DataLoader(train_subset, batch_size=batch_size, shuffle=True,
                                  collate_fn=collate_fn)
        test_loader = DataLoader(test_subset, batch_size=batch_size, shuffle=False,
                                 collate_fn=collate_fn)

        # 每折重新初始化 CTM
        model = ContinuousThoughtMachine(
            iterations=iterations,
            d_model=d_model,
            d_input=d_input,
            heads=heads,
            n_synch_out=n_synch_out,
            n_synch_action=n_synch_action,
            synapse_depth=synapse_depth,
            memory_length=memory_length,
            deep_nlms=deep_nlms,
            memory_hidden_dims=memory_hidden_dims,
            do_layernorm_nlm=False,
            backbone_type='none',              # 不使用图像骨干
            positional_embedding_type='none',  # backbone='none' 时必须为 'none'
            out_dims=2,                        # 二分类: Video=0, Task=1
            prediction_reshaper=[2],           # 与 out_dims=2 对应，用于计算 softmax certainty
            dropout=dropout,
            neuron_select_type='random-pairing',  # 论文默认
            n_random_pairing_self=0,
        ).to(device)

        # LazyLinear 需要一次 forward 才能初始化权重
        with torch.no_grad():
            seq_len = 62 if use_hrv else 60
            dummy_x = torch.zeros(1, 1, seq_len, device=device)
            model(dummy_x)

        optimizer = optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', factor=0.5, patience=10
        )
        early_stopping = EarlyStopping(patience=early_stop_patience)

        stopped_epoch = num_epochs
        final_train_acc = None
        final_test_acc = None

        for epoch in range(num_epochs):
            train_loss, train_acc = train_epoch(
                model, train_loader, optimizer, device, use_hrv=use_hrv
            )
            test_loss, test_acc = validate(
                model, test_loader, device, use_hrv=use_hrv
            )

            scheduler.step(test_loss)
            final_train_acc = train_acc
            final_test_acc = test_acc
            early_stopping.step(test_loss, model)

            writer.add_scalars(f'Fold{fold}/Loss',
                               {'Train': train_loss, 'Test': test_loss}, epoch)
            writer.add_scalars(f'Fold{fold}/Accuracy',
                               {'Train': train_acc, 'Test': test_acc}, epoch)

            if (epoch + 1) % 10 == 0:
                print(f'  Epoch [{epoch + 1}/{num_epochs}] '
                      f'Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%, '
                      f'Test Loss: {test_loss:.4f}, Test Acc: {test_acc:.2f}%')

            if early_stopping.should_stop():
                stopped_epoch = epoch + 1
                print(f'  Early stopping at epoch {stopped_epoch}')
                break

        # 恢复最优权重后再做最终评估
        early_stopping.restore_best(model)
        best_test_loss, best_test_acc = validate(model, test_loader, device, use_hrv=use_hrv)
        _, best_train_acc = validate(model, train_loader, device, use_hrv=use_hrv)

        print(f'  Best Test Acc for subject {test_sub_id}: {best_test_acc:.2f}%  '
              f'(stopped at epoch {stopped_epoch}, final test acc: {final_test_acc:.2f}%)')

        line = (f'Fold {fold + 1:>2}/{len(all_subject_ids)} (Subject {test_sub_id:>3}) | '
                f'Stopped [{stopped_epoch}/{num_epochs}] '
                f'Final Train Acc: {final_train_acc:.2f}%, '
                f'Final Test Acc: {final_test_acc:.2f}% | '
                f'Best Train Acc: {best_train_acc:.2f}%, '
                f'Best Test Loss: {best_test_loss:.4f}, Best Test Acc: {best_test_acc:.2f}%\n')
        with open(result_filename, 'a', encoding='utf-8') as f:
            f.write(line)

    writer.close()
    print(f'\n实验结果已保存至 {result_filename}')
    print('运行 tensorboard --logdir=runs 查看训练曲线')


if __name__ == '__main__':
    main()
