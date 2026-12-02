"""Генератор нагрузки и сбор системных метрик для AML Scoring Service.

Факторы: режим {M0, M1, M2} x масштаб графа {50000, 200000} x потоков {1, 4, 16} x 3 повтора = 54 прогона.
Измеряются: пропускная способность (запр./с), задержка p50/p95/p99 (мс), время извлечения G (мс),
время инференса RF (мс), загрузка CPU (%) и резидентная память RSS (МБ) процесса сервера.
"""
from __future__ import annotations

import csv
import http.client
import json
import os
import platform
import random
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

HOST, PORT = "127.0.0.1", 8091


def read_proc_rss_mb(pid: int) -> float:
    try:
        with open(f"/proc/{pid}/status", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / 1024.0
    except OSError:
        pass
    return 0.0


def read_proc_cpu_s(pid: int) -> float:
    try:
        with open(f"/proc/{pid}/stat", encoding="utf-8") as fh:
            parts = fh.read().rsplit(")", 1)[1].split()
            utime, stime = int(parts[11]), int(parts[12])
            return (utime + stime) / os.sysconf(os.sysconf_names["SC_CLK_TCK"])
    except OSError:
        return 0.0


def pct(vals: list[float], q: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    return s[min(len(s) - 1, int(q * len(s)))]


def worker(tx_ids: list[int], out: list) -> None:
    conn = http.client.HTTPConnection(HOST, PORT, timeout=10)
    local_res = []
    for tx_id in tx_ids:
        body = json.dumps({"tx_id": tx_id})
        t0 = time.perf_counter()
        conn.request("POST", "/score", body=body, headers={"Content-Type": "application/json"})
        resp = conn.getresponse()
        payload = json.loads(resp.read())
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        local_res.append((elapsed_ms, payload["g_ms"], payload["inf_ms"]))
    conn.close()
    out.extend(local_res)


def wait_server(timeout_s: float = 30.0) -> dict:
    deadline = time.perf_counter() + timeout_s
    while time.perf_counter() < deadline:
        try:
            conn = http.client.HTTPConnection(HOST, PORT, timeout=2)
            conn.request("GET", "/health")
            r = conn.getresponse()
            data = json.loads(r.read())
            conn.close()
            if r.status == 200:
                return data
        except OSError:
            time.sleep(0.1)
    raise RuntimeError("Server did not start in time")


def run_benchmark(reps: int = 3, total_reqs: int = 120) -> None:
    out_dir = Path("bench/results")
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []

    for nodes in (50000, 200000):
        for mode in ("M0", "M1", "M2"):
            server_proc = subprocess.Popen(
                [sys.executable, "bench/server.py", "--port", str(PORT),
                 "--mode", mode, "--nodes", str(nodes), "--seed", "42"]
            )
            try:
                info = wait_server()
                srv_pid = server_proc.pid
                # Прогрев (10 запросов)
                warm = []
                worker(list(range(10)), warm)

                for clients in (1, 4, 16):
                    for rep in range(1, reps + 1):
                        rng = random.Random(1000 * rep + clients)
                        all_ids = [rng.randrange(0, nodes) for _ in range(total_reqs)]
                        chunks = [all_ids[i::clients] for i in range(clients)]

                        rss_samples = []
                        cpu_before = read_proc_cpu_s(srv_pid)
                        t_start = time.perf_counter()

                        results_per_thread = [[] for _ in range(clients)]
                        threads = [
                            threading.Thread(target=worker, args=(chunks[i], results_per_thread[i]))
                            for i in range(clients)
                        ]
                        for t in threads:
                            t.start()
                        while any(t.is_alive() for t in threads):
                            rss_samples.append(read_proc_rss_mb(srv_pid))
                            time.sleep(0.05)
                        for t in threads:
                            t.join()

                        wall_s = time.perf_counter() - t_start
                        cpu_after = read_proc_cpu_s(srv_pid)
                        rss_samples.append(read_proc_rss_mb(srv_pid))

                        flat = [item for sub in results_per_thread for item in sub]
                        lats = [x[0] for x in flat]
                        g_ms = [x[1] for x in flat]
                        inf_ms = [x[2] for x in flat]

                        row = {
                            "mode": mode,
                            "nodes": nodes,
                            "clients": clients,
                            "rep": rep,
                            "init_s": info["init_s"],
                            "reqs": len(flat),
                            "wall_s": round(wall_s, 3),
                            "rps": round(len(flat) / wall_s, 1),
                            "p50_ms": round(statistics.median(lats), 2),
                            "p95_ms": round(pct(lats, 0.95), 2),
                            "p99_ms": round(pct(lats, 0.99), 2),
                            "g_mean_ms": round(statistics.mean(g_ms), 3),
                            "inf_mean_ms": round(statistics.mean(inf_ms), 3),
                            "cpu_srv_pct": round(100.0 * (cpu_after - cpu_before) / max(wall_s, 1e-6), 1),
                            "rss_srv_mb": round(max(rss_samples), 1),
                        }
                        rows.append(row)
            finally:
                server_proc.terminate()
                server_proc.wait(timeout=5)
                db_file = Path(f"bench/graph_{nodes}.db")
                if db_file.exists() and mode == "M1":
                    for ext in ("", "-wal", "-shm"):
                        p = Path(str(db_file) + ext)
                        if p.exists():
                            p.unlink()

    with open(out_dir / "bench_runs.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)

    cfg = {
        "modes": {"M0": "A only (94 features)", "M1": "A+G via SQLite", "M2": "A+G via In-Memory"},
        "nodes": [50000, 200000],
        "clients": [1, 4, 16],
        "reps": reps,
        "requests_per_run": total_reqs,
        "model": "RandomForestClassifier(n_estimators=50, max_depth=12, n_jobs=1)",
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "cpus": os.cpu_count(),
    }
    (out_dir / "bench_config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    print(f"Done! {len(rows)} runs saved.")


if __name__ == "__main__":
    run_benchmark()
