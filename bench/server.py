"""HTTP-сервис скоринга блокчейн-транзакций (AML Scoring Service).

Поддерживает три режима работы:
  - M0 (A):        скоринг только по 94 локальным признакам A (без графа);
  - M1 (A+G DB):   извлечение графовых признаков G из SQLite + скоринг A+G;
  - M2 (A+G Mem):  извлечение графовых признаков G из in-memory индекса + скоринг A+G.

Запуск: python bench/server.py --port 8091 --mode M2 --nodes 50000
"""
from __future__ import annotations

import argparse
import json
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier

from graph_store import MemoryGraphStore, SQLiteGraphStore, generate_transaction_graph


class ScoringEngine:
    def __init__(self, mode: str, n_nodes: int, seed: int = 42, db_path: str = "bench/graph.db") -> None:
        self.mode = mode
        self.n_nodes = n_nodes
        t0 = time.perf_counter()
        src, dst, X, illicit = generate_transaction_graph(n_nodes, seed=seed, n_features=94)
        self.X = X
        self.store_mem = None
        self.store_db = None
        self._tls = threading.local()

        if mode == "M2":
            self.store_mem = MemoryGraphStore(n_nodes, src, dst, X, illicit)
        elif mode == "M1":
            self.store_db = SQLiteGraphStore(db_path, src, dst, X, illicit)

        # Обучение компактной RF-модели (50 деревьев, глубина 12) для реалистичного инференса
        n_feat_model = 94 if mode == "M0" else 119
        rng = np.random.default_rng(seed)
        X_tr = rng.standard_normal((1500, n_feat_model)).astype(np.float32)
        y_tr = (rng.random(1500) < 0.05).astype(np.int32)
        self.model = RandomForestClassifier(n_estimators=50, max_depth=12, random_state=seed, n_jobs=1)
        self.model.fit(X_tr, y_tr)
        self.init_time_s = round(time.perf_counter() - t0, 3)

    def _get_db_conn(self):
        conn = getattr(self._tls, "conn", None)
        if conn is None:
            conn = self.store_db._connect()
            self._tls.conn = conn
        return conn

    def score(self, tx_id: int) -> dict:
        t0 = time.perf_counter()
        a_vec = self.X[tx_id]
        if self.mode == "M0":
            t_g = 0.0
            feat = a_vec.reshape(1, -1)
        elif self.mode == "M1":
            g_vec = self.store_db.extract_g(tx_id, self._get_db_conn())
            t_g = (time.perf_counter() - t0) * 1000.0
            feat = np.concatenate((a_vec, g_vec)).reshape(1, -1)
        else:
            g_vec = self.store_mem.extract_g(tx_id)
            t_g = (time.perf_counter() - t0) * 1000.0
            feat = np.concatenate((a_vec, g_vec)).reshape(1, -1)

        t1 = time.perf_counter()
        prob = float(self.model.predict_proba(feat)[0, 1])
        t_inf = (time.perf_counter() - t1) * 1000.0
        return {"tx_id": tx_id, "prob_illicit": round(prob, 4), "g_ms": round(t_g, 3), "inf_ms": round(t_inf, 3)}


def make_handler(engine: ScoringEngine):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        disable_nagle_algorithm = True

        def log_message(self, format, *args):
            pass

        def _send_json(self, code: int, payload: dict) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/health":
                self._send_json(200, {"status": "ok", "mode": engine.mode, "nodes": engine.n_nodes,
                                      "init_s": engine.init_time_s, "pid": os.getpid()})
            else:
                self._send_json(404, {"error": "not found"})

        def do_POST(self):
            if self.path == "/score":
                length = int(self.headers.get("Content-Length", 0))
                data = json.loads(self.rfile.read(length))
                res = engine.score(int(data["tx_id"]))
                self._send_json(200, res)
            else:
                self._send_json(404, {"error": "not found"})

    return Handler


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8091)
    parser.add_argument("--mode", choices=("M0", "M1", "M2"), default="M0")
    parser.add_argument("--nodes", type=int, default=50000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    db_file = Path(f"bench/graph_{args.nodes}.db")
    engine = ScoringEngine(args.mode, args.nodes, seed=args.seed, db_path=str(db_file))
    class FastHTTPServer(ThreadingHTTPServer):
        request_queue_size = 64
    httpd = FastHTTPServer(("127.0.0.1", args.port), make_handler(engine))
    httpd.serve_forever()
