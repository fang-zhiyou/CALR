import argparse
import os
import time

import joblib
import numpy as np
import torch
from matplotlib import pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay
from torch.utils.data import TensorDataset, DataLoader
from tqdm import tqdm
from MyModel.ConfusionGraph import build_confusion_graph, find_confused_groups
from MyModel.data_loader import  Stage1_load_CICIDS
from MyModel.my_disc import DeepDisc

USED_ML = True

def load_models():
    # 主分类器
    main_model = DeepDisc(input_dim=Xtr.shape[1], n_class=len(class_names), num_heads=4, key_dim=16, use_attention=True)
    # 次分类器
    cm = np.load(f'models/{dataset_name}_cm.npy')
    G, W = build_confusion_graph(cm, topk=2, alpha=0.2)
    groups = find_confused_groups(G)

    main_model.load_state_dict(torch.load('models/deepdisc.pth'))
    main_model.eval()

    if not USED_ML:
        sub_models = [DeepDisc(input_dim=Xtr.shape[1],
                               n_class=len(g),
                               num_heads=4,
                               key_dim=16,
                               use_attention=True) for g in groups]
    else:
        sub_models = []
        for i, g in enumerate(groups):
            tmp = joblib.load(f"models/submodel_{i}.pkl")
            sub_models.append(tmp)
    return main_model, sub_models, groups

def predict_all(main_model, sub_models, groups):
    confident_score = 0.6
    all_cnt = 0
    group_cnt = 0

    start_t = time.time()
    y_true = []
    y_pred = []
    for x, y in tqdm(valid_loader):
        re = main_model(x)
        idx = torch.argmax(re, dim=1)
        all_cnt += re.shape[0]
        values, indices = torch.topk(re, k=2, dim=1)
        result = 2 * values[:, 0] - values[:, 1]
        re_vector = result < confident_score
        for i, sub in enumerate(sub_models):
            g = torch.tensor(groups[i])
            if not USED_ML:
                sub_re = sub(x)
                sub_idx = torch.argmax(sub_re, dim=1)
                sub_idx = g[sub_idx]
                mask = torch.isin(idx, g)
                idx[mask] = sub_idx[mask]
                group_cnt += re_vector.sum().item()
            else:
                sub_re = sub.predict(x)
                sub_idx = torch.tensor(sub_re)
                sub_idx = g[sub_idx]
                mask = torch.isin(idx, g)
                idx[mask] = sub_idx[mask]
                group_cnt += re_vector.sum().item()
        y_true += y.detach().cpu().tolist()
        y_pred += idx.detach().cpu().tolist()
    end_t = time.time()
    print(f'Times {end_t - start_t:.6f} s')
    return y_true, y_pred

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("-d", "--dataset", type=str, help='数据集', default='cicddos2019')  # 可选参数
    args = parser.parse_args()

    all_dataset = ["cicddos2019", "cicids2017", 'cicids2018', 'ciciiot2024']
    if args.dataset not in all_dataset:
        error_msg = f'参数错误，支持的参数只包括 {all_dataset}'
        assert False, error_msg

    dataset_name = args.dataset


    Xtr, ytr, Xte, yte, class_names, _, _ = Stage1_load_CICIDS(f'data/{dataset_name}.parquet', save=False)
    print(f'Xtr: {Xtr.shape}, ytr: {ytr.shape}, Xte: {Xte.shape}, yte: {yte.shape}')
    print(f'class_names: {class_names}')
    test_dataset = TensorDataset(
        torch.tensor(Xte, dtype=torch.float32),
        torch.tensor(yte, dtype=torch.long)
    )
    valid_loader = DataLoader(test_dataset, batch_size=1024, shuffle=True)


    main_model, sub_models, groups = load_models()
    y_true, y_pred = predict_all(main_model, sub_models, groups)

    # 需要输出结果
    print(classification_report(y_true, y_pred, target_names=class_names, digits=4))

    plt.rcParams['figure.dpi'] = 300
    plt.rcParams['figure.figsize'] = (10, 8)
    plt.rcParams['font.family'] = 'Serif'  # 字体类型
    plt.rcParams['font.size'] = 14
    plt.rcParams['axes.labelsize'] = 14      # 轴标签字体大小

    cm_normalized = confusion_matrix(y_true, y_pred, normalize='true')
    disp = ConfusionMatrixDisplay(confusion_matrix=cm_normalized, display_labels=class_names)
    disp.plot(cmap='Blues', values_format='.2f')
    plt.xticks(rotation=45, ha='center')
    plt.yticks()
    plt.title('Normalized Confusion Matrix with CALR')
    plt.savefig(f'results/confusion_matrix.png',
                                dpi=300,  # 分辨率（PDF 默认矢量，dpi 影响嵌入的光栅元素）
                                bbox_inches='tight')
    plt.show()

