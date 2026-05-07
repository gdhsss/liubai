import argparse
import os
from typing import Dict, Any

import numpy as np
import torch
import torch.nn as nn

from models import CNNLSTM
from rr_dataloader import RRIntervalGroupDataset


class ExportWrapper(nn.Module):
    """Single-input wrapper: [B,62] -> logits [B,2]."""

    def __init__(self, model: CNNLSTM):
        super().__init__()
        self.model = model

    def forward(self, x62: torch.Tensor) -> torch.Tensor:
        rr = x62[:, :60]
        # Expect normalized HRV tokens at export/deploy input.
        hrv_norm = x62[:, 60:]
        hrv_raw = hrv_norm * self.model.hrv_scale
        return self.model(rr, hrv_raw)


def load_checkpoint(path: str) -> Dict[str, Any]:
    if not os.path.exists(path):
        raise FileNotFoundError(f'Checkpoint not found: {path}')
    return torch.load(path, map_location='cpu')


def build_model_from_checkpoint(ckpt: Dict[str, Any]) -> CNNLSTM:
    cfg = ckpt.get('config', {})
    model = CNNLSTM(
        hidden_dim=cfg.get('hidden_dim', 64),
        lstm_layers=cfg.get('lstm_layers', 2),
        num_classes=cfg.get('num_classes', 2),
        dropout=cfg.get('dropout', 0.3),
        use_hrv=cfg.get('use_hrv', True),
        hrv_dim=cfg.get('hrv_dim', 2),
        model_variant=cfg.get('model_variant', 'full'),
    )
    model.load_state_dict(ckpt['model_state_dict'])
    model.eval()
    return model


def get_dataset_from_ckpt(ckpt: Dict[str, Any], npy_path: str) -> RRIntervalGroupDataset:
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


def verify_onnx(
    wrapper: nn.Module,
    onnx_path: str,
    ckpt: Dict[str, Any],
    npy_path: str,
    verify_samples: int,
) -> None:
    try:
        import onnxruntime as ort
    except Exception as exc:  # pragma: no cover
        print(f'[WARN] onnxruntime not available, skip verify: {exc}')
        return

    dataset = get_dataset_from_ckpt(ckpt, npy_path)
    n = min(verify_samples, len(dataset))
    if n == 0:
        print('[WARN] Empty dataset, skip ONNX verification.')
        return

    session = ort.InferenceSession(onnx_path, providers=['CPUExecutionProvider'])
    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name

    mae_list = []
    match = 0

    with torch.no_grad():
        for i in range(n):
            item = dataset[i]
            rr = item['rr_intervals'].numpy().astype(np.float32)
            hrv_norm = np.array(
                [item['sdnn'] / 150.0, item['rmssd'] / 150.0],
                dtype=np.float32,
            )
            x62 = np.concatenate([rr, hrv_norm], axis=0).reshape(1, 62)

            pt_out = wrapper(torch.from_numpy(x62)).cpu().numpy()
            ort_out = session.run([output_name], {input_name: x62})[0]

            mae = float(np.mean(np.abs(pt_out - ort_out)))
            mae_list.append(mae)

            if int(np.argmax(pt_out, axis=1)[0]) == int(np.argmax(ort_out, axis=1)[0]):
                match += 1

    consistency = match / n
    mean_mae = float(np.mean(mae_list))
    print(f'[VERIFY] samples={n}, class_consistency={consistency:.4f}, logits_mae={mean_mae:.6f}')


def parse_args():
    parser = argparse.ArgumentParser(
        description='Export CNNLSTM checkpoint to single-input ONNX [B,62].'
    )
    parser.add_argument(
        '--checkpoint',
        default='checkpoints/CNNLSTM_FULL_latest.pt',
        help='Path to PyTorch checkpoint.',
    )
    parser.add_argument(
        '--onnx-output',
        default='rknn/model_cnnlstm_full.onnx',
        help='Output ONNX path.',
    )
    parser.add_argument('--opset', type=int, default=12)
    parser.add_argument(
        '--npy-path',
        default='all_subjects_data.npy',
        help='Dataset file used for optional ONNX verification.',
    )
    parser.add_argument('--verify', action='store_true', help='Run ONNX consistency check.')
    parser.add_argument('--verify-samples', type=int, default=100)
    return parser.parse_args()


def main():
    args = parse_args()
    os.makedirs(os.path.dirname(args.onnx_output) or '.', exist_ok=True)

    ckpt = load_checkpoint(args.checkpoint)
    model = build_model_from_checkpoint(ckpt)
    wrapper = ExportWrapper(model).eval()

    dummy = torch.zeros(1, 62, dtype=torch.float32)
    torch.onnx.export(
        wrapper,
        dummy,
        args.onnx_output,
        input_names=['input_62'],
        output_names=['logits'],
        opset_version=args.opset,
        do_constant_folding=True,
    )
    print(f'[OK] ONNX exported: {os.path.abspath(args.onnx_output)}')

    if args.verify:
        verify_onnx(wrapper, args.onnx_output, ckpt, args.npy_path, args.verify_samples)


if __name__ == '__main__':
    main()
