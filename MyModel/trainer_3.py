import os
import sys

import joblib
import numpy as np
import torch
import torch.nn as nn
from matplotlib import pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay, balanced_accuracy_score
from sklearn.utils import compute_sample_weight
from torch import optim
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

from MyModel.ConfusionGraph import build_confusion_graph, find_confused_groups
from MyModel.data_loader import load_data_by_groups, Stage1_load_CICIDS
from MyModel.my_disc import DeepDisc, create_model
from MyModel.my_loss import IMMAXLoss
from MyModel.utils import build_sampler, make_confusion_aware_sampler, Confusion_Degree
from dotenv import load_dotenv

load_dotenv()
plt.rcParams['figure.dpi'] = 300
plt.rcParams['figure.figsize'] = (10, 8)
plt.rcParams['font.family'] = 'Serif'  # 字体类型
plt.rcParams['font.size'] = 14
plt.rcParams['axes.labelsize'] = 14      # 轴标签字体大小

def init_weight(model):
    for p in model.parameters():
        if p.dim() > 1:
            nn.init.xavier_uniform_(p)

class MyTrainer:
    def __init__(self, save_path, device):
        self.device = device
        self.save_path = save_path

        # 数据集相关 used_dataset 函数
        self.dataset_name = None
        self.n_class = None
        self.cls_name = None
        self.id_to_label = None
        self.samples_per_cls = None
        self.train_loader = None
        self.test_loader = None
        self.input_dim = None

        # opti
        self.optimizer = None
        self.used_loss = None


    def used_dataset(self, dataset_path, batch_size):
        Xtr, ytr, Xtest, ytest, uniques, _, _ = Stage1_load_CICIDS(dataset_path, save=True)
        self.input_dim = Xtr.shape[1]
        self.id_to_label = {idx: value for idx, value in enumerate(uniques)}
        self.cls_name = uniques
        self.n_class = len(uniques)

        _, samples_per_cls, _ = build_sampler(ytr)
        self.samples_per_cls = samples_per_cls
        train_dataset = TensorDataset(
            torch.tensor(Xtr, dtype=torch.float32),
            torch.tensor(ytr, dtype=torch.long))
        test_dataset = TensorDataset(
            torch.tensor(Xtest, dtype=torch.float32),
            torch.tensor(ytest, dtype=torch.long))


        self.train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        self.test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)


    def baselines_MLP(self, epochs=10):
        model = DeepDisc(input_dim=self.input_dim, n_class=self.n_class, num_heads=4, key_dim=16, use_attention=True).to(self.device)
        init_weight(model)

        # optimizer
        self.optimizer = optim.Adam(model.parameters(), lr=2e-4, betas=(0.5, 0.999))
        self.used_loss = IMMAXLoss(self.samples_per_cls, scale=1.0)

        # use deepdisc
        max_acc = -1
        best_report = None
        for epoch in range(epochs):
            all_loss = 0
            model.train()
            for x, y in self.train_loader:
                x, y = x.to(self.device), y.to(self.device)
                re = model(x)
                loss = self.used_loss(re, y)
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()
                all_loss += loss.item()

            model.eval()
            y_true = []
            y_pred = []
            for x, y in self.test_loader:
                x = x.to(self.device)
                y = y.to(self.device)
                re = model(x)
                idx = torch.argmax(re, dim=1)
                y_true += y.detach().cpu().tolist()
                y_pred += idx.detach().cpu().tolist()

            re = classification_report(y_true, y_pred, output_dict=True)
            now_acc = re['accuracy']
            if now_acc > max_acc:
                max_acc = now_acc
                best_report = classification_report(y_true, y_pred, target_names=self.cls_name, digits=4)

                # 先不用
                torch.save(model.state_dict(), f'{self.save_path}/deepdisc.pth')
                cm = confusion_matrix(y_true, y_pred)
                np.save(f'{self.save_path}/{self.dataset_name}_cm.npy', cm)

                cm_normalized = confusion_matrix(y_true, y_pred, normalize='true')
                disp = ConfusionMatrixDisplay(confusion_matrix=cm_normalized, display_labels=self.cls_name)
                disp.plot(cmap='Blues', values_format='.2f')
                plt.xticks(rotation=45, ha='center')
                plt.yticks()
                plt.title('Normalized Confusion Matrix')
                # plt.savefig(f'{self.save_path}/confusion_matrix.png')
                plt.savefig(f'{self.save_path}/confusion_matrix.pdf',
                            dpi=300,  # 分辨率（PDF 默认矢量，dpi 影响嵌入的光栅元素）
                            bbox_inches='tight',  # 自动裁剪白边
                            pad_inches=0.1)  # 边距
                plt.close()

            print(f'epoch {epoch:4}: loss: {all_loss:8.4f} acc: {now_acc:8.4f}')

        if best_report is not None:
            print(best_report)
        else:
            print('Best_report is None.')


class MySubTrainer:
    def __init__(self, device):
        self.input_dim = None
        self.device = device

        # graph
        self.groups = None
        self.samples_per_cls = None # 动态变化
        self.cls_name = None # 动态变化

        self.dataset_name = None

    def gen_graph(self):
        cm = np.load(f'models/{self.dataset_name}_cm.npy')
        G, W = build_confusion_graph(cm, topk=2, alpha=0.2)
        self.groups = find_confused_groups(G)

        if len(self.groups) == 0:
            print('基础模型分类效果很好，不用进行更细致的区分')
            sys.exit()

    def load_sub_dataset(self, g, used_cas=False, used_tensor=False):
        Xtr, ytr, Xte, yte, uniques = load_data_by_groups(g)
        self.input_dim = Xtr.shape[1]
        self.cls_name = uniques

        # ours
        GAMMA = float(os.getenv('GAMMA'))
        BETA = float(os.getenv('BETA'))
        cd = Confusion_Degree(g)
        sampler, samples_per_cls, sample_weight = make_confusion_aware_sampler(ytr, cd, gamma=GAMMA, beta=BETA)
        self.samples_per_cls = samples_per_cls

        if used_tensor == False:
            if not used_cas:
                return Xtr, ytr, Xte, yte, sample_weight
            else:
                sample_weight = compute_sample_weight(class_weight="balanced", y=ytr)
                return Xtr, ytr, Xte, yte, sample_weight
        else:
            train_dataset = TensorDataset(
                torch.tensor(Xtr, dtype=torch.float32),
                torch.tensor(ytr, dtype=torch.long)
            )
            test_dataset = TensorDataset(
                torch.tensor(Xte, dtype=torch.float32),
                torch.tensor(yte, dtype=torch.long)
            )
            train_loader = DataLoader(train_dataset, batch_size=1024, sampler=sampler)
            test_dataset = DataLoader(test_dataset, batch_size=1024, shuffle=False)
            return train_loader, test_dataset

    def Stage2(self, used_multimodel=False, used_cas=True):
        # 生成图
        self.gen_graph()
        print(f'组: {self.groups}')

        # 依次训练模型
        if not used_multimodel:
            for i, g in enumerate(self.groups):
                print(f'---------- training submodel {i + 1}: ----------')
                print(f'组: {g}')
                train_loader, test_loader = self.load_sub_dataset(g)
                model = DeepDisc(input_dim=self.input_dim,
                               n_class=len(g),
                               num_heads=4,
                               key_dim=16,
                               use_attention=True)
                model.to(self.device)
                init_weight(model)
                self.train_submodel(i, model, train_loader, test_loader, epochs=50)
        else:
            for i, g in enumerate(self.groups):
                print(f'---------- training submodel {i + 1}: ----------')
                print(f'组: {g}')
                Xtr, ytr, Xte, yte, sampler = self.load_sub_dataset(g, used_cas=used_cas)
                model = create_model(g)
                model.fit(Xtr, ytr, sample_weight=sampler, eval_set=[(Xte, yte)], verbose=50)
                # 预测
                y_pred = model.predict(Xte)
                print("\n========== Classification Report ==========")
                cls_report = classification_report(yte, y_pred, digits=4)
                print(cls_report)
                joblib.dump(model, f"models/submodel_{i}.pkl")


    def train_submodel(self, index, model, train_loader, test_loader, epochs=30):

        optimizer = optim.AdamW(model.parameters(), lr=3e-4, betas=(0.9, 0.999), weight_decay=1e-5)
        loss_func = nn.CrossEntropyLoss()

        max_acc = -1
        for epoch in range(epochs):
            all_loss = 0
            model.train()
            for x, y in tqdm(train_loader):
                x, y = x.to(self.device), y.to(self.device)
                re = model(x)
                loss = loss_func(re, y)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                all_loss += loss.item()

            model.eval()
            y_true = []
            y_pred = []
            for x, y in tqdm(test_loader):
                x, y = x.to(self.device), y.to(self.device)
                re = model(x)
                idx = torch.argmax(re, dim=1)
                y_true += y.detach().cpu().tolist()
                y_pred += idx.detach().cpu().tolist()

            re = classification_report(y_true, y_pred, output_dict=True)
            # now_acc = re['accuracy']
            now_acc = re["macro avg"]["recall"]
            if now_acc > max_acc:
                max_acc = now_acc
                torch.save(model.state_dict(), f'models/submodel_{index}.pth')
                print(f'epoch {epoch:4}: loss: {all_loss:8.4f} acc: {max_acc:8.4f}')

                cm_normalized = confusion_matrix(y_true, y_pred, normalize='true')
                disp = ConfusionMatrixDisplay(confusion_matrix=cm_normalized, display_labels=self.cls_name)
                disp.plot(cmap='Blues', values_format='.2f')
                plt.xticks(rotation=45, ha='right', fontsize=12)
                plt.yticks(fontsize=12)
                plt.title('Confusion Matrix')
                plt.show()

