import argparse
import os
import sys

try:
    import onnx  # type: ignore
    # RKNN toolkit still uses old ONNX mapping APIs removed in newer ONNX.
    if not hasattr(onnx, 'mapping') and hasattr(onnx, '_mapping'):
        onnx.mapping = onnx._mapping  # type: ignore[attr-defined]

    mapping = getattr(onnx, 'mapping', None)
    if mapping is not None:
        if not hasattr(mapping, 'TENSOR_TYPE_TO_NP_TYPE') and hasattr(mapping, 'TENSOR_TYPE_MAP'):
            mapping.TENSOR_TYPE_TO_NP_TYPE = {  # type: ignore[attr-defined]
                k: v.np_dtype for k, v in mapping.TENSOR_TYPE_MAP.items()
            }
        if not hasattr(mapping, 'NP_TYPE_TO_TENSOR_TYPE') and hasattr(mapping, 'TENSOR_TYPE_TO_NP_TYPE'):
            mapping.NP_TYPE_TO_TENSOR_TYPE = {  # type: ignore[attr-defined]
                v: k for k, v in mapping.TENSOR_TYPE_TO_NP_TYPE.items()
            }
except Exception:
    # Keep compatibility patch best-effort; RKNN import path will report real errors later.
    pass


def parse_args():
    parser = argparse.ArgumentParser(
        description='Build RKNN model from ONNX for RK3568/RK3566.'
    )
    parser.add_argument('--onnx', default='rknn/model_cnnlstm_full.onnx')
    parser.add_argument('--dataset', default='rknn/calib.txt')
    parser.add_argument('--output', default='rknn/model_cnnlstm_full_int8.rknn')
    parser.add_argument('--target-platform', default='rk3568')
    parser.add_argument(
        '--no-quant',
        action='store_true',
        help='Disable INT8 quantization (for quick debug).',
    )
    return parser.parse_args()


def main():
    args = parse_args()
    os.makedirs(os.path.dirname(args.output) or '.', exist_ok=True)

    try:
        from rknn.api import RKNN
    except Exception as exc:
        print(f'[ERROR] rknn-toolkit2 not available: {exc}')
        print('[HINT] Install in your python env, then rerun this script.')
        sys.exit(1)

    if not os.path.exists(args.onnx):
        raise FileNotFoundError(f'ONNX file not found: {args.onnx}')

    do_quantization = not args.no_quant
    if do_quantization and not os.path.exists(args.dataset):
        raise FileNotFoundError(f'Calibration list not found: {args.dataset}')

    rknn = RKNN(verbose=True)

    ret = rknn.config(
        target_platform=args.target_platform,
        # Input is a 62-dim vector [RR(60), HRV(2)].
        mean_values=[[0.0] * 62],
        std_values=[[1.0] * 62],
        optimization_level=3,
    )
    if ret != 0:
        raise RuntimeError(f'rknn.config failed: {ret}')

    ret = rknn.load_onnx(model=args.onnx)
    if ret != 0:
        raise RuntimeError(f'rknn.load_onnx failed: {ret}')

    ret = rknn.build(
        do_quantization=do_quantization,
        dataset=args.dataset if do_quantization else None,
    )
    if ret != 0:
        raise RuntimeError(f'rknn.build failed: {ret}')

    ret = rknn.export_rknn(args.output)
    if ret != 0:
        raise RuntimeError(f'rknn.export_rknn failed: {ret}')

    rknn.release()
    print(f'[OK] RKNN exported: {os.path.abspath(args.output)}')


if __name__ == '__main__':
    main()
