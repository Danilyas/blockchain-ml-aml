"""Статистическая обработка результатов: критерий Уилкоксона, поправка Холма, 95% ДИ."""
from __future__ import annotations

import numpy as np
from scipy.stats import rankdata, wilcoxon
from scipy.stats import t as student_t


def holm_correction(p_values: list[float]) -> list[float]:
    """Поправка Холма (Holm-Bonferroni) для контроля групповой ошибки при множественных сравнениях."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda pair: pair[1])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p_val) in enumerate(indexed):
        corr = min(1.0, p_val * (m - rank))
        running_max = max(running_max, corr)
        adjusted[orig_idx] = running_max
    return adjusted


def describe_effect(diffs: list[float], confidence: float = 0.95) -> dict:
    """Вычисляет среднее, медиану, стд. отклонение и доверительный интервал прироста метрики."""
    arr = np.asarray(diffs, dtype=np.float64)
    n = len(arr)
    mean_v = float(np.mean(arr))
    med_v = float(np.median(arr))
    if n < 2:
        return {"mean": mean_v, "median": med_v, "ci_low": mean_v, "ci_high": mean_v}
    se = float(np.std(arr, ddof=1) / np.sqrt(n))
    t_crit = float(student_t.ppf((1.0 + confidence) / 2.0, df=n - 1))
    return {
        "mean": round(mean_v, 6),
        "median": round(med_v, 6),
        "ci_low": round(mean_v - t_crit * se, 6),
        "ci_high": round(mean_v + t_crit * se, 6),
    }


def rank_biserial(diffs: list[float]) -> float:
    """Рангово-бисериальная корреляция для парных разностей: (W+ - W-) / (W+ + W-)."""
    arr = np.asarray(diffs, dtype=np.float64)
    arr = arr[~np.isclose(arr, 0.0)]
    if len(arr) == 0:
        return 0.0
    ranks = rankdata(np.abs(arr))
    w_plus = float(ranks[arr > 0].sum())
    w_minus = float(ranks[arr < 0].sum())
    return (w_plus - w_minus) / (w_plus + w_minus)


def paired_wilcoxon_two_sided(scores_base: list[float], scores_new: list[float]) -> dict:
    """Двусторонний парный критерий Уилкоксона: обнаруживает как прирост, так и ухудшение."""
    a = np.asarray(scores_base, dtype=np.float64)
    b = np.asarray(scores_new, dtype=np.float64)
    diffs = b - a
    if np.allclose(diffs, 0.0):
        stat, p_val = 0.0, 1.0
    else:
        stat, p_val = wilcoxon(b, a, alternative="two-sided", zero_method="wilcox")
    eff = describe_effect(diffs.tolist())
    return {
        "n": int(len(diffs)),
        "W": float(stat),
        "p_value": float(p_val),
        "rank_biserial": round(rank_biserial(diffs.tolist()), 4),
        "n_positive": int(np.sum(diffs > 1e-12)),
        **eff,
    }


def paired_wilcoxon_test(scores_a: list[float], scores_ag: list[float]) -> dict:
    """Парный критерий Уилкоксона (односторонний: A+G > A) с оценкой размера эффекта."""
    a = np.asarray(scores_a, dtype=np.float64)
    ag = np.asarray(scores_ag, dtype=np.float64)
    diffs = ag - a
    if np.allclose(diffs, 0.0):
        p_val = 1.0
    else:
        _, p_val = wilcoxon(ag, a, alternative="greater")
    eff = describe_effect(diffs.tolist())
    return {"p_value": float(p_val), **eff}
