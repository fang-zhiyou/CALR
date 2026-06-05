import os

import numpy as np
import torch
from torch.utils.data import WeightedRandomSampler

def compute_class_weight_balanced(y, add_fake=True):
    classes = np.unique(y)
    n_samples = len(y)
    n_classes = len(classes)
    class_cnt = [(y == c).sum() for c in classes]

    if add_fake:
        class_cnt.append(n_samples)
        n_classes += 1
        n_samples *= 2

    class_counts = np.array(class_cnt, dtype=np.float64)
    if np.any(class_counts == 0):
        raise ValueError("There are classes in 'classes' that do not exist in 'y'.")
    weights = n_samples / (n_classes * class_counts)
    return weights


def build_sampler(y_train):
    Y = torch.tensor(y_train, dtype=torch.long)
    n_classes = len(torch.unique(Y))
    class_cnt = torch.bincount(Y, minlength=n_classes)

    class_weights = 1.0 / (class_cnt + 1e-8)

    sample_weights = class_weights[Y]
    sampler = WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(sample_weights),
        replacement=True
    )
    return sampler, class_cnt, n_classes

def Confusion_Degree(g):
    dataset_name = os.getenv('DATASET_NAME')
    cm = np.load(f'models/{dataset_name}_cm.npy')
    eps =  1e-12
    row_sum = cm.sum(axis=1)
    recall_per_class = np.diag(cm) / row_sum
    confusion_degree = 1.0 - recall_per_class

    max_value = confusion_degree.max()
    if max_value > 0:
        confusion_degree = confusion_degree / (max_value + eps)
    return confusion_degree[g]

def make_confusion_aware_sampler(
    y_train,
    confusion_degree,
    gamma=0.5,
    beta=1.0,
    eps=1e-12
):
    y_train = np.asarray(y_train).astype(np.int64)
    num_classes = len(confusion_degree)
    class_counts = np.bincount(y_train, minlength=num_classes).astype(np.float32)
    confusion_degree = np.asarray(confusion_degree, dtype=np.float32)

    freq_weight = np.power(class_counts + eps, -gamma)
    confusion_weight = 1.0 + beta * confusion_degree
    class_weights = freq_weight * confusion_weight
    sample_weights = class_weights[y_train]

    sampler = WeightedRandomSampler(
        weights=torch.DoubleTensor(sample_weights),
        num_samples=len(y_train),
        replacement=True
    )

    return sampler, class_counts, sample_weights


