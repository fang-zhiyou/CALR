import json
from sklearn.model_selection import train_test_split
import numpy as np
import pandas as pd

def Stage1_load_CICIDS(path, save=False):
    df = pd.read_parquet(path)
    df['Label'], uniques = pd.factorize(df['Label'])
    if save:
        df.to_parquet(f'models/tmp.parquet')

    Y = np.array(df["Label"], dtype=np.int32)
    X = df.drop(columns=["Label"]).values.astype('float32')
    Xtr, Xtest, ytr, ytest = train_test_split(X, Y, test_size=0.4, random_state=42, stratify=Y)
    Xval, Xtest, yval, ytest = train_test_split(Xtest, ytest, test_size=0.5, random_state=42, stratify=ytest)
    return Xtr, ytr, Xtest, ytest, uniques.tolist(), Xval, yval


def load_data_by_groups(group):
    """ 直接使用 models/tmp.parquet"""
    df = pd.read_parquet('models/tmp.parquet')

    df = df[df['Label'].isin(group)]
    print('子数据集个数', df["Label"].value_counts().to_dict())

    df['Label'], uniques = pd.factorize(df['Label'])
    mapping = {value: idx for idx, value in enumerate(uniques)}
    print(f'数据集类别映射: {mapping}')

    Y = np.array(df["Label"], dtype=np.int32)
    X = df.drop(columns=["Label"]).values.astype('float32')

    Xtr, Xtmp, ytr, ytmp = train_test_split(X, Y, test_size=0.4, random_state=42, stratify=Y)
    return Xtr, ytr, Xtmp, ytmp, uniques.tolist()


