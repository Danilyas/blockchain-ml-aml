"""Модульные тесты конвейера на реальных данных (проверки 13–16).

Тесты не требуют загрузки наборов Elliptic и Ethereum: они проверяют инварианты
на небольших искусственных примерах и поэтому выполняются в CI.
"""
from __future__ import annotations

import unittest

import numpy as np

from blockchain_aml.features import extract_graph_features
from blockchain_aml.real_data import ETH_G_COLUMNS, cross_split_edge_share, ethereum_feature_partition
from blockchain_aml.real_experiment import best_f1_threshold
from blockchain_aml.stats import paired_wilcoxon_two_sided


class TestRealPipeline(unittest.TestCase):
    def test_13_ethereum_partition_is_disjoint_and_complete(self):
        cols = ["Index", "Address", "FLAG", "avg_val_sent", "total_ether_balance", *ETH_G_COLUMNS,
                "ERC20_most_sent_token_type"]
        a_cols, g_cols = ethereum_feature_partition(cols)
        self.assertEqual(set(a_cols) & set(g_cols), set())
        self.assertEqual(set(g_cols), set(ETH_G_COLUMNS))
        self.assertEqual(set(a_cols), {"avg_val_sent", "total_ether_balance"})
        self.assertNotIn("FLAG", a_cols + g_cols)  # метка не попадает в признаки

    def test_14_best_threshold_maximizes_f1(self):
        y = np.array([0, 0, 0, 0, 1, 1])
        p = np.array([0.1, 0.2, 0.3, 0.6, 0.7, 0.9])
        thr = best_f1_threshold(y, p)
        self.assertAlmostEqual(thr, 0.7)  # порог 0,7 даёт F1 = 1,0

    def test_15_label_feature_is_uninformative_without_cross_split_edges(self):
        """Если рёбра не пересекают границу train/test (как в Elliptic), тестовые узлы не видят меток."""
        ts = np.array([1, 1, 1, 2, 2, 2])
        src = np.array([0, 1, 3, 4], dtype=np.int32)
        dst = np.array([1, 2, 4, 5], dtype=np.int32)
        y = np.array([1, 0, 0, 1, 0, 0])
        train_mask = ts <= 1
        self.assertEqual(cross_split_edge_share(src, dst, ts, cutoff=1), 0.0)
        G = extract_graph_features(np.ones((6, 4), dtype=np.float32), src, dst, y, train_mask, n_agg_cols=2)
        self.assertTrue(np.all(G[ts == 2, 4] == 3.0))  # в тесте признак постоянен
        self.assertEqual(G[1, 4], 1.0)  # в обучении тот же признак информативен

    def test_16_two_sided_wilcoxon_detects_decrease(self):
        base = [0.80, 0.81, 0.79, 0.82, 0.80, 0.81, 0.78, 0.80, 0.79, 0.83]
        worse = [v - 0.03 - 0.001 * i for i, v in enumerate(base)]
        res = paired_wilcoxon_two_sided(base, worse)
        self.assertLess(res["p_value"], 0.05)
        self.assertEqual(res["rank_biserial"], -1.0)
        self.assertEqual(res["n_positive"], 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
