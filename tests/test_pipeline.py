"""Модульные тесты конвейера blockchain-ml-aml (12 проверок).

Совместимы с pytest и стандартным unittest. Проверяют:
  - отсутствие временной утечки при разделении данных;
  - отсутствие утечки меток тестового периода при расчёте графовых признаков G;
  - корректность топологических признаков (степени, уникальные соседи, расстояние);
  - детерминированность запусков и корректность статистических тестов (Уилкоксон, Холм, ДИ).
"""
from __future__ import annotations

import unittest

import numpy as np

from blockchain_aml.data import generate_synthetic_blockchain, temporal_split
from blockchain_aml.experiment import evaluate_once
from blockchain_aml.features import extract_graph_features
from blockchain_aml.stats import describe_effect, holm_correction, paired_wilcoxon_test


class TestBlockchainAMLPipeline(unittest.TestCase):
    def test_01_temporal_split_has_no_overlap(self):
        ts = np.repeat(np.arange(1, 21), 10)
        tr, te = temporal_split(ts, train_ratio=0.7)
        self.assertEqual(len(set(tr) & set(te)), 0)
        self.assertEqual(len(tr) + len(te), len(ts))

    def test_02_temporal_split_strictly_chronological(self):
        ts = np.repeat(np.arange(1, 21), 10)
        tr, te = temporal_split(ts, train_ratio=0.7)
        self.assertLess(int(ts[tr].max()), int(ts[te].min()))

    def test_03_graph_features_isolated_node(self):
        X = np.ones((3, 6), dtype=np.float32)
        src = np.array([0], dtype=np.int32)
        dst = np.array([1], dtype=np.int32)
        y = np.array([1, 0, 0], dtype=np.int32)
        train_mask = np.array([True, True, False])
        G = extract_graph_features(X, src, dst, y, train_mask, n_agg_cols=4)
        # Узел 2 изолирован: степени 0, расстояние до illicit = 3.0
        self.assertEqual(G[2, 0], 0.0)
        self.assertEqual(G[2, 1], 0.0)
        self.assertEqual(G[2, 4], 3.0)

    def test_04_graph_features_degrees_and_1hop_distance(self):
        X = np.arange(18, dtype=np.float32).reshape(3, 6)
        src = np.array([0, 1], dtype=np.int32)
        dst = np.array([1, 2], dtype=np.int32)
        y = np.array([1, 0, 0], dtype=np.int32)
        train_mask = np.array([True, True, False])
        G = extract_graph_features(X, src, dst, y, train_mask, n_agg_cols=4)
        # Узел 1 имеет 1 входящее и 1 исходящее ребро, сосед 0 (train illicit) -> dist=1
        self.assertEqual(G[1, 0], 1.0)
        self.assertEqual(G[1, 1], 1.0)
        self.assertEqual(G[1, 2], 2.0)
        self.assertEqual(G[1, 4], 1.0)

    def test_05_graph_features_2hop_distance(self):
        X = np.ones((3, 6), dtype=np.float32)
        src = np.array([0, 1], dtype=np.int32)
        dst = np.array([1, 2], dtype=np.int32)
        y = np.array([1, 0, 0], dtype=np.int32)
        train_mask = np.array([True, True, False])
        G = extract_graph_features(X, src, dst, y, train_mask, n_agg_cols=4)
        # Узел 2 связан с illicit-узлом 0 через 2 шага -> dist=2
        self.assertEqual(G[2, 4], 2.0)

    def test_06_no_test_label_leakage_in_graph_features(self):
        """Критическая проверка: изменение меток тестовых узлов НЕ должно менять признаки G."""
        data = generate_synthetic_blockchain(n_nodes=200, n_timesteps=10, seed=7)
        tr, te = temporal_split(data["timesteps"], train_ratio=0.7)
        train_mask = np.zeros(len(data["y"]), dtype=bool)
        train_mask[tr] = True

        y_orig = data["y"].copy()
        y_flipped = data["y"].copy()
        y_flipped[te] = 1 - y_flipped[te]  # инвертируем все метки тестового периода

        G1 = extract_graph_features(data["X"], data["src"], data["dst"], y_orig, train_mask)
        G2 = extract_graph_features(data["X"], data["src"], data["dst"], y_flipped, train_mask)
        np.testing.assert_array_equal(G1, G2)

    def test_07_graph_features_no_nan_or_inf(self):
        data = generate_synthetic_blockchain(n_nodes=300, n_timesteps=10, seed=3)
        tr, _ = temporal_split(data["timesteps"], train_ratio=0.7)
        train_mask = np.zeros(len(data["y"]), dtype=bool)
        train_mask[tr] = True
        G = extract_graph_features(data["X"], data["src"], data["dst"], data["y"], train_mask)
        self.assertTrue(np.all(np.isfinite(G)))

    def test_08_experiment_run_is_deterministic(self):
        data = generate_synthetic_blockchain(n_nodes=400, n_timesteps=10, seed=11)
        r1 = evaluate_once(data, "RF", "A+G", seed=0)
        r2 = evaluate_once(data, "RF", "A+G", seed=0)
        self.assertEqual(r1, r2)

    def test_09_metrics_within_valid_bounds(self):
        data = generate_synthetic_blockchain(n_nodes=400, n_timesteps=10, seed=12)
        res = evaluate_once(data, "LR", "A", seed=1)
        for m in ("f1", "pr_auc", "precision", "recall"):
            self.assertGreaterEqual(res[m], 0.0)
            self.assertLessEqual(res[m], 1.0)

    def test_10_holm_correction_monotone_and_bounded(self):
        adj = holm_correction([0.01, 0.04, 0.03, 0.5])
        expected = [0.04, 0.09, 0.09, 0.5]
        for a, e in zip(adj, expected, strict=False):
            self.assertAlmostEqual(a, e, places=6)
        self.assertTrue(all(0.0 <= p <= 1.0 for p in adj))

    def test_11_confidence_interval_contains_mean(self):
        eff = describe_effect([0.02, 0.04, 0.03, 0.05, 0.06])
        self.assertLess(eff["ci_low"], eff["mean"])
        self.assertLess(eff["mean"], eff["ci_high"])

    def test_12_paired_wilcoxon_detects_positive_shift(self):
        base = [0.60, 0.61, 0.59, 0.62, 0.60, 0.61, 0.58, 0.60]
        improved = [v + 0.08 for v in base]
        res = paired_wilcoxon_test(base, improved)
        self.assertLess(res["p_value"], 0.05)
        self.assertGreater(res["median"], 0.05)


if __name__ == "__main__":
    unittest.main(verbosity=2)
