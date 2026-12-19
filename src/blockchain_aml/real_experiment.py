"""Эксперимент A vs A+G на реальных данных: Elliptic (Bitcoin) и Farrugia et al. (Ethereum).

Запуск: python -m blockchain_aml.real_experiment --config configs/real_experiment.json --out results/real

Протокол (ПЗ 5, уточнён по итогам аудита собственных утверждений):
  * Elliptic: обучение на временных шагах 1–34, тест на шагах 35–49. Порог классификации
    выбирается по F1 на шагах 30–34 моделью, обученной на шагах 1–29, затем модель
    переобучается на шагах 1–34 с тем же порогом. Метки неразмеченных транзакций и метки
    тестового периода при расчёте признаков не используются.
  * Ethereum: стратифицированная 5-кратная кросс-валидация, повторённая для каждого seed;
    порог выбирается на внутренней валидационной части (20 %) обучающего фолда.
  * Признаки A и A+G обрабатываются одними и теми же алгоритмами и гиперпараметрами.
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, precision_recall_curve, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler

from .features import extract_graph_features
from .real_data import cross_split_edge_share, load_elliptic, load_ethereum, signed_log1p
from .stats import holm_correction, paired_wilcoxon_two_sided

G_NAMES_BASE = ["in_deg", "out_deg", "uniq_1hop", "uniq_2hop", "dist_illicit"]


def make_model(algo: str, seed: int):
    """Гиперпараметры фиксированы заранее и одинаковы для всех наборов признаков."""
    if algo == "LR":
        return LogisticRegression(C=1.0, max_iter=3000, class_weight="balanced")
    if algo == "RF":
        return RandomForestClassifier(n_estimators=200, max_features="sqrt", min_samples_leaf=2,
                                      class_weight="balanced_subsample", n_jobs=1, random_state=seed)
    if algo == "GB":
        return GradientBoostingClassifier(n_estimators=100, max_depth=3, learning_rate=0.1,
                                          subsample=0.8, random_state=seed)
    raise ValueError(f"Unknown algorithm: {algo}")


def best_f1_threshold(y_true: np.ndarray, probs: np.ndarray) -> float:
    """Порог, максимизирующий F1 нелегитимного класса на валидационной выборке."""
    precision, recall, thresholds = precision_recall_curve(y_true, probs)
    if len(thresholds) == 0:
        return 0.5
    f1 = 2 * precision[:-1] * recall[:-1] / np.clip(precision[:-1] + recall[:-1], 1e-12, None)
    return float(thresholds[int(np.argmax(f1))])


def fit_predict(algo: str, seed: int, X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray):
    scaler = StandardScaler().fit(X_tr)
    model = make_model(algo, seed)
    model.fit(scaler.transform(X_tr), y_tr)
    return model.predict_proba(scaler.transform(X_te))[:, 1], model, scaler


def metrics(y_true: np.ndarray, probs: np.ndarray, threshold: float) -> dict:
    preds = (probs >= threshold).astype(np.int8)
    return {
        "f1": float(f1_score(y_true, preds, zero_division=0)),
        "pr_auc": float(average_precision_score(y_true, probs)),
        "precision": float(precision_score(y_true, preds, zero_division=0)),
        "recall": float(recall_score(y_true, preds, zero_division=0)),
        "f1_at_05": float(f1_score(y_true, (probs >= 0.5).astype(np.int8), zero_division=0)),
    }


# ----------------------------------------------------------------------------------------------
# Elliptic (Bitcoin)
# ----------------------------------------------------------------------------------------------
def elliptic_graph_features(data: dict, known_mask: np.ndarray, n_agg_cols: int) -> np.ndarray:
    """25 графовых признаков окрестности; метки берутся только у узлов known_mask."""
    G = extract_graph_features(data["X_local"], data["src"], data["dst"], data["y"], known_mask,
                               n_agg_cols=n_agg_cols)
    G[:, :4] = signed_log1p(G[:, :4])  # степени и размеры окрестностей имеют тяжёлые хвосты
    return G


def elliptic_feature_matrix(data: dict, G: np.ndarray, feature_set: str) -> np.ndarray:
    XL, XA = data["X_local"], data["X_agg"]
    Gs = np.delete(G, 4, axis=1)  # без признака, зависящего от меток (dist_illicit)
    blocks = {
        "A": [XL],
        "A+G": [XL, G],
        "A+Gs": [XL, Gs],
        "AF": [XL, XA],
        "AF+Gs": [XL, XA, Gs],
    }[feature_set]
    return np.hstack(blocks).astype(np.float32)


def elliptic_job(data: dict, G1: np.ndarray, G2: np.ndarray, algo: str, fs: str, seed: int, cfg: dict) -> dict:
    ts, y = data["timesteps"], data["y"]
    labeled = y >= 0
    v0, t_last = cfg["val_first_step"], cfg["train_last_step"]
    fit1 = labeled & (ts < v0)
    val = labeled & (ts >= v0) & (ts <= t_last)
    train = labeled & (ts <= t_last)
    test = labeled & (ts > t_last)

    # Этап 1: выбор порога (признаки рассчитаны по меткам шагов 1–29)
    X1 = elliptic_feature_matrix(data, G1, fs)
    p_val, _, _ = fit_predict(algo, seed, X1[fit1], y[fit1], X1[val])
    thr = best_f1_threshold(y[val], p_val)

    # Этап 2: обучение на шагах 1–34 (признаки по меткам шагов 1–34), тест на шагах 35–49
    X2 = elliptic_feature_matrix(data, G2, fs)
    t0 = time.perf_counter()
    p_te, model, scaler = fit_predict(algo, seed, X2[train], y[train], X2[test])
    fit_s = time.perf_counter() - t0
    row = {"dataset": "elliptic", "algo": algo, "feature_set": fs, "seed": seed,
           "threshold": thr, **metrics(y[test], p_te, thr), "fit_s": fit_s}

    per_step = []
    ts_te, y_te = ts[test], y[test]
    for step in np.unique(ts_te):
        m = ts_te == step
        pred = (p_te[m] >= thr).astype(np.int8)
        per_step.append({"algo": algo, "feature_set": fs, "seed": seed, "timestep": int(step),
                         "n_illicit": int(y_te[m].sum()),
                         "f1": float(f1_score(y_te[m], pred, zero_division=0))})
    return {"row": row, "per_step": per_step}


# ----------------------------------------------------------------------------------------------
# Ethereum (Farrugia et al.)
# ----------------------------------------------------------------------------------------------
def ethereum_job(Xa: np.ndarray, Xg: np.ndarray, y: np.ndarray, algos: list[str], fsets: list[str],
                 seed: int, cfg: dict) -> list[dict]:
    skf = StratifiedKFold(n_splits=cfg["n_folds"], shuffle=True, random_state=seed)
    acc: dict[tuple[str, str], list[dict]] = {}
    for tr, te in skf.split(Xa, y):
        in_tr, in_val = train_test_split(tr, test_size=cfg["inner_val_share"], stratify=y[tr], random_state=seed)
        for fs in fsets:
            X = Xa if fs == "A" else np.hstack([Xa, Xg])
            for algo in algos:
                p_val, _, _ = fit_predict(algo, seed, X[in_tr], y[in_tr], X[in_val])
                thr = best_f1_threshold(y[in_val], p_val)
                p_te, _, _ = fit_predict(algo, seed, X[tr], y[tr], X[te])
                acc.setdefault((algo, fs), []).append({"threshold": thr, **metrics(y[te], p_te, thr)})
    rows = []
    for (algo, fs), folds in acc.items():
        row = {"dataset": "ethereum", "algo": algo, "feature_set": fs, "seed": seed}
        for key in folds[0]:
            row[key] = float(np.mean([f[key] for f in folds]))
        rows.append(row)
    return rows


# ----------------------------------------------------------------------------------------------
# Важность признаков
# ----------------------------------------------------------------------------------------------
def group_permutation_drop(model, scaler, X: np.ndarray, y: np.ndarray, cols: np.ndarray, n_repeats: int,
                           seed: int) -> list[float]:
    """Падение PR-AUC при совместной перестановке строк блока признаков cols."""
    rng = np.random.default_rng(seed)
    base = average_precision_score(y, model.predict_proba(scaler.transform(X))[:, 1])
    drops = []
    for _ in range(n_repeats):
        Xp = X.copy()
        Xp[:, cols] = X[rng.permutation(len(X))][:, cols]
        drops.append(base - average_precision_score(y, model.predict_proba(scaler.transform(Xp))[:, 1]))
    return drops


def importance_analysis(data: dict, G2: np.ndarray, eth: tuple, cfg: dict, imp_cfg: dict) -> dict:
    seed, reps = imp_cfg["seed"], imp_cfg["n_repeats"]
    ts, y = data["timesteps"], data["y"]
    labeled = y >= 0
    train = labeled & (ts <= cfg["elliptic"]["train_last_step"])
    test = labeled & (ts > cfg["elliptic"]["train_last_step"])
    out = {}
    for fs in ("A+G", "A+Gs"):
        X = elliptic_feature_matrix(data, G2, fs)
        _, model, scaler = fit_predict("RF", seed, X[train], y[train], X[test])
        n_a = data["X_local"].shape[1]
        g_cols = np.arange(n_a, X.shape[1])
        a_cols = np.arange(n_a)
        gini = model.feature_importances_
        names = [f"A{i + 1}" for i in range(n_a)] + _g_names(cfg["elliptic"]["n_agg_cols"], fs)
        top = np.argsort(gini)[::-1][:10]
        out[f"elliptic_RF_{fs}"] = {
            "gini_share_G": float(gini[g_cols].sum()),
            "perm_drop_G_mean": float(np.mean(group_permutation_drop(model, scaler, X[test], y[test], g_cols, reps,
                                                                     seed))),
            "perm_drop_A_mean": float(np.mean(group_permutation_drop(model, scaler, X[test], y[test], a_cols, reps,
                                                                     seed))),
            "gini_top10": [[names[i], float(gini[i])] for i in top],
        }
    Xa, Xg, ye = eth
    X = np.hstack([Xa, Xg])
    tr, te = train_test_split(np.arange(len(ye)), test_size=0.2, stratify=ye, random_state=seed)
    _, model, scaler = fit_predict("RF", seed, X[tr], ye[tr], X[te])
    g_cols = np.arange(Xa.shape[1], X.shape[1])
    out["ethereum_RF_A+G"] = {
        "gini_share_G": float(model.feature_importances_[g_cols].sum()),
        "perm_drop_G_mean": float(np.mean(group_permutation_drop(model, scaler, X[te], ye[te], g_cols, reps, seed))),
        "perm_drop_A_mean": float(np.mean(group_permutation_drop(model, scaler, X[te], ye[te],
                                                                 np.arange(Xa.shape[1]), reps, seed))),
    }
    return out


def _g_names(k: int, fs: str) -> list[str]:
    names = G_NAMES_BASE + [f"nb1_mean_A{i + 1}" for i in range(k)] + [f"nb2_mean_A{i + 1}" for i in range(k)]
    if fs.endswith("Gs"):
        names.remove("dist_illicit")
    return names


# ----------------------------------------------------------------------------------------------
# Статистика и сохранение
# ----------------------------------------------------------------------------------------------
def compare(per_unit: dict, base: str, new: str, algos: list[str]) -> dict:
    res = {}
    for algo in algos:
        res[algo] = paired_wilcoxon_two_sided(per_unit[(algo, base)], per_unit[(algo, new)])
    return res


def summarize(rows: list[dict]) -> list[dict]:
    from .stats import describe_effect

    keys = sorted({(r["dataset"], r["algo"], r["feature_set"]) for r in rows})
    out = []
    for ds, algo, fs in keys:
        sel = [r for r in rows if (r["dataset"], r["algo"], r["feature_set"]) == (ds, algo, fs)]
        item = {"dataset": ds, "algo": algo, "feature_set": fs, "n": len(sel)}
        for m in ("f1", "pr_auc", "precision", "recall", "f1_at_05"):
            eff = describe_effect([r[m] for r in sel])
            item[f"{m}_mean"] = round(eff["mean"], 4)
            item[f"{m}_ci_low"] = round(eff["ci_low"], 4)
            item[f"{m}_ci_high"] = round(eff["ci_high"], 4)
        item["f1_sd"] = round(float(np.std([r["f1"] for r in sel], ddof=1)), 4)
        out.append(item)
    return out


def write_csv(path: Path, rows: list[dict], digits: int = 4) -> None:
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({k: round(v, digits) if isinstance(v, float) else v for k, v in r.items()})


def run(config_path: str | Path, out_dir: str | Path) -> dict:
    cfg = json.loads(Path(config_path).read_text(encoding="utf-8"))
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    seeds, algos, n_jobs = cfg["seeds"], cfg["algorithms"], cfg["n_jobs"]
    ecfg = cfg["elliptic"]

    # --- Elliptic ---
    data = load_elliptic(ecfg["raw_dir"])
    ts, y = data["timesteps"], data["y"]
    labeled = y >= 0
    t0 = time.perf_counter()
    G1 = elliptic_graph_features(data, labeled & (ts < ecfg["val_first_step"]), ecfg["n_agg_cols"])
    g_time = time.perf_counter() - t0
    G2 = elliptic_graph_features(data, labeled & (ts <= ecfg["train_last_step"]), ecfg["n_agg_cols"])

    train = labeled & (ts <= ecfg["train_last_step"])
    test = labeled & (ts > ecfg["train_last_step"])
    diagnostics = {
        "n_nodes": int(len(y)),
        "n_edges": int(len(data["src"])),
        "n_labeled": int(labeled.sum()),
        "illicit_share_labeled": float(y[labeled].mean()),
        "n_train": int(train.sum()),
        "n_test": int(test.sum()),
        "illicit_train": int(y[train].sum()),
        "illicit_test": int(y[test].sum()),
        "edges_crossing_timesteps": int(np.sum(ts[data["src"]] != ts[data["dst"]])),
        "edges_crossing_train_test": cross_split_edge_share(data["src"], data["dst"], ts, ecfg["train_last_step"]),
        "dist_lt3_share_train": float(np.mean(G2[train, 4] < 3)),
        "dist_lt3_share_train_illicit": float(np.mean(G2[train & (y == 1), 4] < 3)),
        "dist_lt3_share_train_licit": float(np.mean(G2[train & (y == 0), 4] < 3)),
        "dist_lt3_share_test": float(np.mean(G2[test, 4] < 3)),
        "graph_feature_time_s": g_time,
    }

    jobs = [(algo, fs, seed) for seed in seeds for algo in algos for fs in ecfg["feature_sets"]]
    res = Parallel(n_jobs=n_jobs, verbose=5)(
        delayed(elliptic_job)(data, G1, G2, a, f, s, ecfg) for a, f, s in jobs)
    e_rows = [r["row"] for r in res]
    e_steps = [p for r in res for p in r["per_step"]]

    # --- Ethereum ---
    Xdf, ye, a_cols, g_cols = load_ethereum(cfg["ethereum"]["path"])
    Xa = signed_log1p(Xdf[a_cols].to_numpy(dtype=np.float64))
    Xg = signed_log1p(Xdf[g_cols].to_numpy(dtype=np.float64))
    eth_res = Parallel(n_jobs=n_jobs)(
        delayed(ethereum_job)(Xa, Xg, ye, algos, cfg["ethereum"]["feature_sets"], s, cfg["ethereum"]) for s in seeds)
    t_rows = [r for chunk in eth_res for r in chunk]
    diagnostics["ethereum"] = {"n_accounts": int(len(ye)), "illicit_share": float(ye.mean()),
                               "n_A": len(a_cols), "n_G": len(g_cols), "G_columns": g_cols}

    # --- Статистика ---
    # Elliptic: парные наблюдения — временные шаги тестового периода (F1, усреднённая по seed)
    per_step_mean: dict[tuple[str, str], list[float]] = {}
    steps = sorted({p["timestep"] for p in e_steps})
    for algo in algos:
        for fs in ecfg["feature_sets"]:
            per_step_mean[(algo, fs)] = [
                float(np.mean([p["f1"] for p in e_steps
                               if p["algo"] == algo and p["feature_set"] == fs and p["timestep"] == st]))
                for st in steps]
    # Ethereum: парные наблюдения — повторения кросс-валидации (seed)
    per_rep: dict[tuple[str, str], list[float]] = {}
    for algo in algos:
        for fs in cfg["ethereum"]["feature_sets"]:
            per_rep[(algo, fs)] = [next(r["f1"] for r in t_rows
                                        if r["algo"] == algo and r["feature_set"] == fs and r["seed"] == s)
                                   for s in seeds]

    primary = {"elliptic": compare(per_step_mean, "A", "A+G", algos),
               "ethereum": compare(per_rep, "A", "A+G", algos)}
    p_raw = [primary[d][a]["p_value"] for d in ("elliptic", "ethereum") for a in algos]
    for (d, a), p in zip([(d, a) for d in ("elliptic", "ethereum") for a in algos], holm_correction(p_raw),
                         strict=True):
        primary[d][a]["p_holm"] = p

    secondary = {"A_vs_A+Gs": compare(per_step_mean, "A", "A+Gs", algos),
                 "A_vs_AF": compare(per_step_mean, "A", "AF", algos),
                 "AF_vs_AF+Gs": compare(per_step_mean, "AF", "AF+Gs", algos),
                 "A+Gs_vs_A+G": compare(per_step_mean, "A+Gs", "A+G", algos)}
    flat = [(k, a) for k in secondary for a in algos]
    for (k, a), p in zip(flat, holm_correction([secondary[k][a]["p_value"] for k, a in flat]), strict=True):
        secondary[k][a]["p_holm"] = p

    importance = importance_analysis(data, G2, (Xa, Xg, ye), cfg, cfg["importance"])

    all_rows = e_rows + t_rows
    write_csv(out / "elliptic_runs.csv", [{k: v for k, v in r.items() if k != "fit_s"} for r in e_rows])
    write_csv(out / "elliptic_per_step.csv", e_steps)
    write_csv(out / "ethereum_runs.csv", t_rows)
    write_csv(out / "summary.csv", summarize(all_rows))
    report = {"diagnostics": diagnostics, "primary_A_vs_AG": primary, "secondary_elliptic": secondary,
              "importance": importance, "steps": steps,
              "fit_time_s_mean": {f"{a}|{f}": float(np.mean([r["fit_s"] for r in e_rows
                                                              if r["algo"] == a and r["feature_set"] == f]))
                                  for a in algos for f in ecfg["feature_sets"]}}
    (out / "stats.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/real_experiment.json")
    parser.add_argument("--out", default="results/real")
    args = parser.parse_args()
    rep = run(args.config, args.out)
    print(json.dumps(rep["primary_A_vs_AG"], indent=2, ensure_ascii=False))
