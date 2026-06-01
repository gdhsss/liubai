import torch
import torch.nn as nn


MODEL_VARIANTS = {
    'full': 'CNN + UniLSTM + HRV',
    'no_cnn': 'UniLSTM + HRV',
    'no_lstm': 'CNN + GlobalPool + HRV',
}


class CNNLSTM(nn.Module):
    """CNN/LSTM 消融模型，可选融合 SDNN、RMSSD 等 HRV 标量特征。"""

    def __init__(
        self,
        hidden_dim=128,
        lstm_layers=2,
        num_classes=2,
        dropout=0.3,
        use_hrv=True,
        hrv_dim=2,
        model_variant='full',
    ):
        super().__init__()
        if model_variant not in MODEL_VARIANTS:
            raise ValueError(
                f'Unsupported model_variant: {model_variant}. '
                f'Expected one of {list(MODEL_VARIANTS)}'
            )

        self.use_hrv = use_hrv
        self.hrv_dim = hrv_dim
        self.hidden_dim = hidden_dim
        self.model_variant = model_variant
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)

        if model_variant in ('full', 'no_lstm'):
            self.conv1 = nn.Conv1d(in_channels=1, out_channels=64, kernel_size=7, padding=2)
            self.conv2 = nn.Conv1d(in_channels=64, out_channels=128, kernel_size=7, padding=2)
            self.bn1 = nn.BatchNorm1d(64)
            self.bn2 = nn.BatchNorm1d(128)
            self.pool = nn.MaxPool1d(kernel_size=2)
            self.dropout_conv = nn.Dropout(dropout)

        if model_variant in ('full', 'no_cnn'):
            lstm_input_size = 128 if model_variant == 'full' else 1
            self.lstm = nn.LSTM(
                input_size=lstm_input_size,
                hidden_size=hidden_dim,
                num_layers=lstm_layers,
                batch_first=True,
                dropout=dropout if lstm_layers > 1 else 0,
                bidirectional=False,
            )

        if model_variant == 'no_lstm':
            self.global_pool = nn.AdaptiveAvgPool1d(1)

        feature_dim = 128 if model_variant == 'no_lstm' else hidden_dim
        fc1_in = feature_dim + (hrv_dim if use_hrv else 0)
        self.fc1 = nn.Linear(fc1_in, 64)
        self.fc2 = nn.Linear(64, num_classes)

        # HRV 标量归一化尺度（ms -> 约 0~2 范围，便于与深度特征联合）
        self.hrv_scale = 150.0

    def _cnn_backbone(self, x):
        x = x.unsqueeze(1)
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.pool(x)
        x = self.dropout_conv(x)

        x = self.relu(self.bn2(self.conv2(x)))
        x = self.dropout_conv(x)
        return x

    def _extract_rr_features(self, x):
        if self.model_variant == 'full':
            x = self._cnn_backbone(x)
            x = x.permute(0, 2, 1)
            lstm_out, _ = self.lstm(x)
            return lstm_out[:, -1, :]

        if self.model_variant == 'no_cnn':
            x = x.unsqueeze(-1)
            lstm_out, _ = self.lstm(x)
            return lstm_out[:, -1, :]

        x = self._cnn_backbone(x)
        return self.global_pool(x).squeeze(-1)

    def forward(self, x, hrv=None):
        x = self._extract_rr_features(x)

        if self.use_hrv and hrv is not None:
            hrv_norm = hrv / self.hrv_scale
            x = torch.cat([x, hrv_norm], dim=1)

        x = self.relu(self.fc1(x))
        x = self.dropout(x)
        return self.fc2(x)
