import argparse
import torch
from sklearn.exceptions import UndefinedMetricWarning
from MyModel.trainer_3 import MyTrainer, MySubTrainer
import warnings
warnings.filterwarnings('ignore', category=UndefinedMetricWarning)

DEVICE = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
print(f'Device: {DEVICE}')

if __name__ == '__main__':

    parser = argparse.ArgumentParser()
    parser.add_argument("-d", "--dataset", type=str, help='数据集', default='cicddos2019')  # 可选参数
    parser.add_argument("-o", "--only_s2", type=str, help='只使用第二阶段', default='false')  # 可选参数
    args = parser.parse_args()

    all_dataset = ["cicddos2019", "cicids2017", 'cicids2018', 'ciciiot2024']
    if args.dataset not in all_dataset:
        error_msg = f'参数错误，支持的参数只包括 {all_dataset}'
        assert False, error_msg


    STAGE1 = True
    STAGE2 = True
    if args.only_s2 == 'true':
        STAGE1 = False

    print(f' dataset {args.dataset} - only stage 2 ? {args.only_s2}')

    if STAGE1:
        # stage 1:
        print('Stage 1--->>')
        save_path = './models'
        t = MyTrainer(save_path, DEVICE)
        t.dataset_name = args.dataset

        data_path = f'data/{args.dataset}.parquet'
        t.used_dataset(data_path, 1024)
        t.baselines_MLP(1)

    if STAGE2:
        # stage 2:
        print('Stage 2--->>')
        t = MySubTrainer(DEVICE)
        t.dataset_name = args.dataset
        t.Stage2(used_multimodel=True, used_cas=True)
