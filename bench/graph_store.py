"""Модуль генерации графа транзакций и извлечения графовых признаков (G).

Поддерживает два бэкенда хранения графа:
  - SQLiteGraphStore: реляционная таблица рёбер с B-tree индексами (src, dst);
  - MemoryGraphStore: списки смежности в оперативной памяти (in-memory).
Оба бэкенда вычисляют идентичный вектор из 25 графовых признаков окрестности:
  - входящая и исходящая степени, число уникальных контрагентов 1-го и 2-го шага;
  - минимальное расстояние до известных нелегитимных узлов (1, 2 или >=3);
  - средние значения первых 10 локальных признаков по соседям 1-го и 2-го шага.
"""
from __future__ import annotations

import sqlite3
from pathlib import Path

import numpy as np


def generate_transaction_graph(n_nodes: int, seed: int = 42, n_features: int = 94):
    """Генерирует направленный граф транзакций с масштабом и плотностью Elliptic."""
    rng = np.random.default_rng(seed)
    n_edges = int(n_nodes * 1.15)  # ~230k рёбер при 200k узлах (как в Elliptic)
    # Смесь равномерных связей и «хабов» (биржи/миксеры) для реалистичной топологии
    n_hub_edges = int(n_edges * 0.25)
    n_rand_edges = n_edges - n_hub_edges
    hubs = rng.integers(0, n_nodes, size=max(100, n_nodes // 500), dtype=np.int32)

    src_r = rng.integers(0, n_nodes, size=n_rand_edges, dtype=np.int32)
    dst_r = rng.integers(0, n_nodes, size=n_rand_edges, dtype=np.int32)
    src_h = rng.choice(hubs, size=n_hub_edges)
    dst_h = rng.integers(0, n_nodes, size=n_hub_edges, dtype=np.int32)

    src = np.concatenate([src_r, src_h])
    dst = np.concatenate([dst_r, dst_h])
    mask = src != dst
    src, dst = src[mask], dst[mask]

    X = rng.standard_normal((n_nodes, n_features)).astype(np.float32)
    illicit_mask = rng.random(n_nodes) < 0.02  # ~2 % нелегитимных (как в Elliptic)
    return src, dst, X, illicit_mask


class MemoryGraphStore:
    """In-memory хранилище графа транзакций на основе списков смежности."""

    def __init__(self, n_nodes: int, src: np.ndarray, dst: np.ndarray,
                 X: np.ndarray, illicit_mask: np.ndarray) -> None:
        self.X = X
        self.illicit = illicit_mask
        out_adj: list[list[int]] = [[] for _ in range(n_nodes)]
        in_adj: list[list[int]] = [[] for _ in range(n_nodes)]
        for u, v in zip(src.tolist(), dst.tolist(), strict=False):
            out_adj[u].append(v)
            in_adj[v].append(u)
        self.out_adj = out_adj
        self.in_adj = in_adj

    def extract_g(self, node: int) -> np.ndarray:
        in_nb = self.in_adj[node]
        out_nb = self.out_adj[node]
        nb1 = set(in_nb)
        nb1.update(out_nb)
        in_deg, out_deg, uniq1 = len(in_nb), len(out_nb), len(nb1)

        if uniq1 == 0:
            return np.array([0.0, 0.0, 0.0, 0.0, 3.0] + [0.0] * 20, dtype=np.float32)

        nb2 = set()
        out_adj, in_adj = self.out_adj, self.in_adj
        for u in nb1:
            nb2.update(out_adj[u])
            nb2.update(in_adj[u])
        nb2.discard(node)
        nb2.difference_update(nb1)

        illicit = self.illicit
        if any(illicit[u] for u in nb1):
            dist = 1.0
        elif any(illicit[u] for u in nb2):
            dist = 2.0
        else:
            dist = 3.0

        agg1 = self.X[list(nb1), :10].mean(axis=0)
        agg2 = self.X[list(nb2), :10].mean(axis=0) if nb2 else np.zeros(10, dtype=np.float32)
        return np.concatenate((np.array([in_deg, out_deg, uniq1, len(nb2), dist], dtype=np.float32), agg1, agg2))


class SQLiteGraphStore:
    """Хранилище графа транзакций в реляционной БД SQLite с B-tree индексами."""

    def __init__(self, db_path: str | Path, src: np.ndarray, dst: np.ndarray,
                 X: np.ndarray, illicit_mask: np.ndarray) -> None:
        self.db_path = str(db_path)
        self.X = X
        self.illicit = illicit_mask
        conn = sqlite3.connect(self.db_path)
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=OFF;")
        conn.execute("DROP TABLE IF EXISTS edges;")
        conn.execute("CREATE TABLE edges (src INTEGER NOT NULL, dst INTEGER NOT NULL);")
        conn.executemany("INSERT INTO edges (src, dst) VALUES (?, ?);", zip(src.tolist(), dst.tolist(), strict=False))
        conn.execute("CREATE INDEX idx_edges_src ON edges(src);")
        conn.execute("CREATE INDEX idx_edges_dst ON edges(dst);")
        conn.commit()
        conn.close()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, check_same_thread=False)
        conn.execute("PRAGMA query_only=ON;")
        return conn

    def extract_g(self, node: int, conn: sqlite3.Connection) -> np.ndarray:
        cur = conn.cursor()
        out_nb = [r[0] for r in cur.execute("SELECT dst FROM edges WHERE src = ?", (node,))]
        in_nb = [r[0] for r in cur.execute("SELECT src FROM edges WHERE dst = ?", (node,))]
        nb1 = set(in_nb)
        nb1.update(out_nb)
        in_deg, out_deg, uniq1 = len(in_nb), len(out_nb), len(nb1)

        if uniq1 == 0:
            return np.array([0.0, 0.0, 0.0, 0.0, 3.0] + [0.0] * 20, dtype=np.float32)

        placeholders = ",".join("?" * uniq1)
        nb1_tuple = tuple(nb1)
        nb2 = set(r[0] for r in cur.execute(f"SELECT dst FROM edges WHERE src IN ({placeholders})", nb1_tuple))
        nb2.update(r[0] for r in cur.execute(f"SELECT src FROM edges WHERE dst IN ({placeholders})", nb1_tuple))
        nb2.discard(node)
        nb2.difference_update(nb1)

        illicit = self.illicit
        if any(illicit[u] for u in nb1):
            dist = 1.0
        elif any(illicit[u] for u in nb2):
            dist = 2.0
        else:
            dist = 3.0

        agg1 = self.X[list(nb1), :10].mean(axis=0)
        agg2 = self.X[list(nb2), :10].mean(axis=0) if nb2 else np.zeros(10, dtype=np.float32)
        return np.concatenate((np.array([in_deg, out_deg, uniq1, len(nb2), dist], dtype=np.float32), agg1, agg2))
