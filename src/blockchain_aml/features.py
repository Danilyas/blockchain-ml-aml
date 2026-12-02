"""Извлечение графовых признаков окрестности (G) с контролем утечки меток теста."""
from __future__ import annotations

import numpy as np


def build_adjacency(n_nodes: int, src: np.ndarray, dst: np.ndarray) -> tuple[list[list[int]], list[list[int]]]:
    """Строит списки входящих и исходящих соседей."""
    out_adj: list[list[int]] = [[] for _ in range(n_nodes)]
    in_adj: list[list[int]] = [[] for _ in range(n_nodes)]
    for u, v in zip(src.tolist(), dst.tolist(), strict=False):
        out_adj[u].append(v)
        in_adj[v].append(u)
    return out_adj, in_adj


def extract_graph_features(
    X: np.ndarray,
    src: np.ndarray,
    dst: np.ndarray,
    y_train_known: np.ndarray,
    train_mask: np.ndarray,
    n_agg_cols: int = 4,
) -> np.ndarray:
    """Вычисляет матрицу графовых признаков окрестности G для всех узлов.

    Критическое требование (защита от утечки): при расчёте расстояния до известных
    нелегитимных узлов используются ТОЛЬКО метки узлов, для которых train_mask[u] == True.
    Метки тестовых узлов принудительно скрываются.
    """
    n_nodes = X.shape[0]
    out_adj, in_adj = build_adjacency(n_nodes, src, dst)
    known_illicit = (y_train_known == 1) & train_mask
    k = min(n_agg_cols, X.shape[1])

    G = np.zeros((n_nodes, 5 + 2 * k), dtype=np.float32)
    for node in range(n_nodes):
        in_nb = in_adj[node]
        out_nb = out_adj[node]
        nb1 = set(in_nb)
        nb1.update(out_nb)
        in_deg, out_deg, uniq1 = len(in_nb), len(out_nb), len(nb1)

        if uniq1 == 0:
            G[node, 4] = 3.0
            continue

        nb2 = set()
        for u in nb1:
            nb2.update(out_adj[u])
            nb2.update(in_adj[u])
        nb2.discard(node)
        nb2.difference_update(nb1)

        if any(known_illicit[u] for u in nb1):
            dist = 1.0
        elif any(known_illicit[u] for u in nb2):
            dist = 2.0
        else:
            dist = 3.0

        agg1 = X[list(nb1), :k].mean(axis=0)
        agg2 = X[list(nb2), :k].mean(axis=0) if nb2 else np.zeros(k, dtype=np.float32)
        G[node, 0] = in_deg
        G[node, 1] = out_deg
        G[node, 2] = uniq1
        G[node, 3] = len(nb2)
        G[node, 4] = dist
        G[node, 5 : 5 + k] = agg1
        G[node, 5 + k : 5 + 2 * k] = agg2
    return G
