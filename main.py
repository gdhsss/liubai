# from cross_validation import *
from data_process import *
import argparse
import numpy as np
# from utils import *

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    ######## Data ########
    parser.add_argument('--dataset', type=str, default='Our')
    parser.add_argument('--data-folder', type=str, default='data', help='CSV 数据所在的根文件夹')
    parser.add_argument('--signal_col', type=str, default='ecg')
    parser.add_argument('--valence_col', type=str, default='valence')
    parser.add_argument('--arousal_col', type=str, default='arousal')


    parser.add_argument('--subjects', type=int, default=23)
    parser.add_argument('--num-class', type=int, default=2, choices=[2, 4])
    parser.add_argument('--label-type', type=str, default='VA', choices=['A', 'V','VA'])
    parser.add_argument('--segment', type=int, default=4, help="how many seconds to use")
    parser.add_argument('--overlap', type=float, default=0)
    parser.add_argument('--sampling-rate', type=int, default=130)
    parser.add_argument('--scale-coefficient', type=float, default=1)
    parser.add_argument('--input-shape', type=tuple, default=(1, 32, 512))
    parser.add_argument('--data-format', type=str, default='ecg')



    ######## Training Process ########
    parser.add_argument('--random-seed', type=int, default=42)
    parser.add_argument('--max-epoch', type=int, default=100)
    parser.add_argument('--patient', type=int, default=200)
    parser.add_argument('--patient-cmb', type=int, default=8)
    parser.add_argument('--max-epoch-cmb', type=int, default=20)
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--learning-rate', type=float, default=1e-3)
    parser.add_argument('--step-size', type=int, default=5)
    parser.add_argument('--dropout', type=float, default=0.5)
    parser.add_argument('--LS', type=bool, default=True, help="Label smoothing")
    parser.add_argument('--LS-rate', type=float, default=0.1)

    parser.add_argument('--save-path', default='C:\\Users\\around006\\Desktop\\调研资料\\all_sub_data\\save\\')
    parser.add_argument('--load-path', default='C:\\Users\\around006\\Desktop\\调研资料\\all_sub_data\\save\\max-acc.pth')
    parser.add_argument('--load-path-final', default='')
    parser.add_argument('--gpu', default=0)# 0,1
    parser.add_argument('--save-model', type=bool, default=True)
    ######## Model Parameters ########
    parser.add_argument('--model', type=str, default='UDA')
    parser.add_argument('--pool', type=int, default=2)
    parser.add_argument('--pool-step-rate', type=float, default=0.25)
    parser.add_argument('--T', type=int, default=32)
    parser.add_argument('--patch-size', type=int, default=16)
    parser.add_argument('--patch-stride', type=int, default=8)
    parser.add_argument('--m', type=int, default=3)
    parser.add_argument('--depth', type=int, default=2)
    parser.add_argument('--num-head', type=int, default=32)
    parser.add_argument('--hidden', type=int, default=32)

    ######## Reproduce the result using the saved model ######
    parser.add_argument('--reproduce', action='store_true')



    args = parser.parse_args()
    subject_list = [10, 11, 12, 13, 14, 15, 16, 17, 19, 20, 21, 22, 23, 24,25,26,27,28, 2, 3, 4, 5, 6, 7, 8, 9]
    pd = PrepareData(args)
    pd.run(subject_list, split=False, expand=False)
    # cv = CrossValidation(args)
    # seed_all(args.random_seed)
    # cv.leave_sub_out(subject=sub_to_run)
