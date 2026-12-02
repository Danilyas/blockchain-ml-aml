"""Генерация контрольного графа, загрузка и разделение выборок без утечки."""
from __future__ import annotations

import numpy as np


def generate_synthetic_blockchain(
    n_nodes: int = 1200,
    n_timesteps: int = 20,
    n_features: int = 16,
    illicit_rate: float = 0.08,
    seed: int = 42,
) -> dict:
    """Генерирует воспроизводимый временной граф транзакций для тестов и CI-проверок."""
    rng = np.random.default_rng(seed)
    timesteps = np.repeat(np.arange(1, n_timesteps + 1), n_nodes // n_timesteps)
    if len(timesteps) < n_nodes:
        timesteps = np.concatenate([timesteps, np.full(n_nodes - len(timesteps), n_timesteps)])

    y = (rng.random(n_nodes) < illicit_rate).astype(np.int32)
    X = rng.standard_normal((n_nodes, n_features)).astype(np.float32)
    # Слабый локальный сигнал для класса illicit
    X[y == 1, :3] += 0.65

    # Рёбра преимущественно внутри близких временных шагов; нелегитимные чаще связаны между собой
    src_list, dst_list = [], []
    illicit_idx = np.where(y == 1)[0]
    licit_idx = np.where(y == 0)[0]
    for u in range(n_nodes):
        deg = int(rng.integers(1, 4))
        for _ in range(deg):
            if y[u] == 1 and rng.random() < 0.55 and len(illicit_idx) > 1:
                v = int(rng.choice(illicit_idx))
            else:
                v = int(rng.choice(licit_idx))
            if u != v:
                src_list.append(u)
                dst_list.append(v)

    return {
        "X": X,
        "y": y,
        "timesteps": timesteps,
        "src": np.array(src_list, dtype=np.int32),
        "dst": np.array(dst_list, dtype=np.int32),
    }


def temporal_split(timesteps: np.ndarray, train_ratio: float = 0.7) -> tuple[np.ndarray, np.ndarray]:
    """Строгое хронологическое разделение: все шаги train строго меньше всех шагов test."""
    unique_steps = np.sort(np.unique(timesteps))
    cutoff_idx = max(1, int(len(unique_steps) * train_ratio))
    cutoff_step = unique_steps[cutoff_idx - 1]
    train_idx = np.where(timesteps <= cutoff_step)[0]
    test_idx = np.where(timesteps > cutoff_step)[0]
    return train_idx, test_idx
