import numpy as np
import networkx as nx

def build_confusion_graph(cm, topk=2, alpha=0.03):
    cm = cm.astype(np.float64)
    row_sum = cm.sum(axis=1, keepdims=True) + 1e-12
    p = cm / row_sum   # row-normalized confusion
    np.fill_diagonal(p, 0.0)
    W = p + p.T
    C = cm.shape[0]
    G = nx.Graph()
    for i in range(C):
        G.add_node(i)

    for i in range(C):
        idx = np.argsort(W[i])[::-1][:topk].tolist()
        for j in idx:
            if i != j and W[i, j] > alpha:
                G.add_edge(i, j, weight=float(W[i, j]))
    return G, W

def find_confused_groups(G):
    result = []
    for component in nx.connected_components(G):  # 直接迭代，不转list
        if len(component) > 1:
            result.append(list(component))
    return result