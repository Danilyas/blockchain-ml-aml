"""Микробенчмарк извлечения 25 графовых признаков G на реальном графе Elliptic.

В отличие от HTTP-бенчмарка ПЗ 8 (синтетический граф), здесь используется настоящая
топология Elliptic (203 769 транзакций, 234 355 рёбер). Измеряется время извлечения
признаков одного узла в одном потоке для in-memory индекса (M2) и SQLite (M1).
Запуск: python bench/real_graph_microbench.py --out results/real/microbench.json
"""
from __future__ import annotations

import argparse
import json
import platform
import statistics
import sys
import tempfile
import time
import tracemalloc
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from graph_store import MemoryGraphStore, SQLiteGraphStore  # noqa: E402

from blockchain_aml.real_data import load_elliptic  # noqa: E402


def time_calls(fn, nodes) -> list[float]:
    out = []
    for node in nodes:
        t0 = time.perf_counter()
        fn(int(node))
        out.append((time.perf_counter() - t0) * 1000.0)
    return out


def summary(ms: list[float]) -> dict:
    s = sorted(ms)
    return {
        "mean_ms": round(statistics.mean(s), 4),
        "p50_ms": round(s[len(s) // 2], 4),
        "p95_ms": round(s[int(0.95 * len(s))], 4),
        "p99_ms": round(s[int(0.99 * len(s))], 4),
        "max_ms": round(s[-1], 4),
    }


def main(out_path: str, n_queries: int, seed: int) -> dict:
    data = load_elliptic()
    n = len(data["y"])
    known_illicit = (data["y"] == 1) & (data["timesteps"] <= 34)
    rng = np.random.default_rng(seed)
    test_nodes = np.where((data["y"] >= 0) & (data["timesteps"] > 34))[0]
    nodes = rng.choice(test_nodes, size=n_queries, replace=False)

    tracemalloc.start()
    t0 = time.perf_counter()
    mem = MemoryGraphStore(n, data["src"], data["dst"], data["X_local"], known_illicit)
    build_mem_s = time.perf_counter() - t0
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    with tempfile.TemporaryDirectory() as tmp:
        t0 = time.perf_counter()
        db = SQLiteGraphStore(Path(tmp) / "elliptic.db", data["src"], data["dst"], data["X_local"], known_illicit)
        build_db_s = time.perf_counter() - t0
        conn = db._connect()
        time_calls(lambda u: db.extract_g(u, conn), nodes[:50])  # прогрев
        sql_ms = time_calls(lambda u: db.extract_g(u, conn), nodes)
        conn.close()

    time_calls(mem.extract_g, nodes[:50])
    mem_ms = time_calls(mem.extract_g, nodes)

    res = {
        "graph": {"nodes": int(n), "edges": int(len(data["src"]))},
        "queries": n_queries,
        "M2_in_memory": {**summary(mem_ms), "build_s": round(build_mem_s, 2),
                         "index_peak_mb": round(peak / 2**20, 1)},
        "M1_sqlite": {**summary(sql_ms), "build_s": round(build_db_s, 2)},
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "processor": platform.processor(),
    }
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(json.dumps(res, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return res


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="results/real/microbench.json")
    parser.add_argument("--queries", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    print(json.dumps(main(args.out, args.queries, args.seed), indent=2, ensure_ascii=False))
