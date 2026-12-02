"""Воспроизводимый конвейер сравнения базовой модели (A) и комбинированной (A+G)."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score
from sklearn.preprocessing import StandardScaler

from .data import generate_synthetic_blockchain, temporal_split
from .features import extract_graph_features
from .stats import holm_correction, paired_wilcoxon_test


def make_model(algo: str, seed: int):
    if algo == "LR":
        return LogisticRegression(max_iter=500, class_weight="balanced", random_state=seed)
    if algo == "RF":
        return RandomForestClassifier(n_estimators=60, max_depth=10, class_weight="balanced",
            random_state=seed, n_jobs=1)
    if algo == "GB":
        return GradientBoostingClassifier(n_estimators=60, max_depth=3, random_state=seed)
    raise ValueError(f"Unknown algorithm: {algo}")


def evaluate_once(data: dict, algo: str, feature_set: str, seed: int) -> dict:
    """Выполняет один детерминированный прогон обучения и оценки на хронологическом сплите."""
    train_idx, test_idx = temporal_split(data["timesteps"], train_ratio=0.7)
    train_mask = np.zeros(len(data["y"]), dtype=bool)
    train_mask[train_idx] = True

    X_base = data["X"]
    if feature_set == "A":
        X_all = X_base
    elif feature_set == "A+G":
        G = extract_graph_features(X_base, data["src"], data["dst"], data["y"], train_mask)
        X_all = np.hstack([X_base, G])
    else:
        raise ValueError(f"Unknown feature_set: {feature_set}")

    # Стандартизация строго по обучающей выборке
    scaler = StandardScaler()
    X_tr = scaler.fit_transform(X_all[train_idx])
    X_te = scaler.transform(X_all[test_idx])
    y_tr, y_te = data["y"][train_idx], data["y"][test_idx]

    model = make_model(algo, seed)
    model.fit(X_tr, y_tr)
    probs = model.predict_proba(X_te)[:, 1]
    preds = (probs >= 0.5).astype(np.int32)

    return {
        "algo": algo,
        "feature_set": feature_set,
        "seed": seed,
        "f1": round(float(f1_score(y_te, preds, zero_division=0)), 4),
        "pr_auc": round(float(average_precision_score(y_te, probs)), 4),
        "precision": round(float(precision_score(y_te, preds, zero_division=0)), 4),
        "recall": round(float(recall_score(y_te, preds, zero_division=0)), 4),
    }


def run_smoke_experiment(config_path: str | Path, out_dir: str | Path) -> dict:
    cfg = json.loads(Path(config_path).read_text(encoding="utf-8"))
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    rows = []
    for seed in cfg["seeds"]:
        data = generate_synthetic_blockchain(
            n_nodes=cfg["n_nodes"], n_timesteps=cfg["n_timesteps"],
            n_features=cfg["n_features"], seed=seed,
        )
        for algo in cfg["algorithms"]:
            for fs in ("A", "A+G"):
                rows.append(evaluate_once(data, algo, fs, seed))

    csv_path = out / "smoke_runs.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)

    # Статистическое сравнение A vs A+G по каждому алгоритму
    raw_p = []
    stats_out = {}
    for algo in cfg["algorithms"]:
        f1_a = [r["f1"] for r in rows if r["algo"] == algo and r["feature_set"] == "A"]
        f1_ag = [r["f1"] for r in rows if r["algo"] == algo and r["feature_set"] == "A+G"]
        res = paired_wilcoxon_test(f1_a, f1_ag)
        stats_out[algo] = res
        raw_p.append(res["p_value"])

    adj_p = holm_correction(raw_p)
    for algo, p_adj in zip(cfg["algorithms"], adj_p, strict=False):
        stats_out[algo]["p_holm"] = round(p_adj, 6)

    (out / "smoke_stats.json").write_text(json.dumps(stats_out, indent=2) + "\n", encoding="utf-8")
    return stats_out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/experiment.json")
    parser.add_argument("--out", default="results")
    args = parser.parse_args()
    summary = run_smoke_experiment(args.config, args.out)
    print(json.dumps(summary, indent=2))
