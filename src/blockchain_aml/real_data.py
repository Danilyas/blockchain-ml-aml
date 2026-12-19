"""Загрузка реальных наборов данных: Elliptic (Bitcoin) и Farrugia et al. (Ethereum).

Исходные файлы не хранятся в Git (Elliptic распространяется по CC BY-NC-ND 4.0) и
загружаются скриптом ``python -m blockchain_aml.download``. Перед чтением проверяются
контрольные суммы SHA-256, поэтому любой результат однозначно привязан к версии данных.
"""
from __future__ import annotations

import hashlib
import io
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ELLIPTIC_URL = "https://data.pyg.org/datasets/elliptic"
ELLIPTIC_SHA256 = {
    "elliptic_txs_classes.csv.zip": "4ca957f0ceffd5dd164e255c7d5ad9ee69a6fa64ae1dd94d6f113e5ebf3b07ba",
    "elliptic_txs_edgelist.csv.zip": "a2f9f6b67a39da2d8cf87fe77b9db89571ba6d880e5dd5b5991dc45c80fa34ec",
    "elliptic_txs_features.csv.zip": "d33d62159e64b5e889f1a7ea880227c612775b58d409598855e0c4400fa52b3e",
}
ETHEREUM_URL = "https://dataverse.nl/api/access/datafile/47207"  # DOI 10.34894/GKAQYN, CC0
ETHEREUM_SHA256 = {"Complete.csv": "6ce0a3f2053e1724bdc64c37b731302602f0e4761a3478a46f2d1841c3ddf40a"}

N_LOCAL = 93  # локальные признаки Elliptic (столбцы 2..94); временной шаг в признаки не входит
N_AGG = 72  # агрегаты по соседям, рассчитанные авторами набора (столбцы 95..166)

# Признаки Ethereum, описывающие 1-шаговую окрестность аккаунта в графе переводов:
# число транзакций (входящие/исходящие рёбра с кратностью) и число уникальных контрагентов.
ETH_G_COLUMNS = (
    "Sent_tnx",
    "Received_Tnx",
    "total_transactions_(including_tnx_to_create_contract)",
    "Unique_Received_From_Addresses",
    "Unique_Sent_To_Addresses",
    "Total_ERC20_tnxs",
    "ERC20_uniq_sent_addr",
    "ERC20_uniq_rec_addr",
    "ERC20_uniq_sent_addr.1",
    "ERC20_uniq_rec_contract_addr",
)
ETH_DROP_COLUMNS = ("Index", "Address", "FLAG", "ERC20_most_sent_token_type", "ERC20_most_rec_token_type")


def sha256_of(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_checksums(directory: str | Path, expected: dict[str, str]) -> None:
    """Проверяет контрольные суммы; при несовпадении прерывает работу с понятной ошибкой."""
    directory = Path(directory)
    for name, digest in expected.items():
        path = directory / name
        if not path.exists():
            raise FileNotFoundError(f"{path} не найден: выполните python -m blockchain_aml.download")
        actual = sha256_of(path)
        if actual != digest:
            raise ValueError(f"SHA-256 не совпадает для {name}: {actual} != {digest}")


def _read_zip_csv(path: Path, header: int | None = 0) -> pd.DataFrame:
    with zipfile.ZipFile(path) as zf:
        name = zf.namelist()[0]
        return pd.read_csv(io.BytesIO(zf.read(name)), header=header)


def load_elliptic(
    raw_dir: str | Path = "data/raw/elliptic",
    cache: str | Path | None = "data/interim/elliptic.npz",
) -> dict:
    """Возвращает словарь с локальными (93) и агрегированными (72) признаками, метками и рёбрами.

    Метки: 1 — нелегитимная транзакция, 0 — легитимная, -1 — метка неизвестна.
    Рёбра (src -> dst) задаются индексами строк, неразмеченные транзакции остаются в графе.
    """
    if cache is not None and Path(cache).exists():
        with np.load(cache) as z:
            return {k: z[k] for k in z.files}

    raw_dir = Path(raw_dir)
    verify_checksums(raw_dir, ELLIPTIC_SHA256)
    feats = _read_zip_csv(raw_dir / "elliptic_txs_features.csv.zip", header=None)
    classes = _read_zip_csv(raw_dir / "elliptic_txs_classes.csv.zip")
    edges = _read_zip_csv(raw_dir / "elliptic_txs_edgelist.csv.zip")

    tx_ids = feats[0].to_numpy(dtype=np.int64)
    index = pd.Series(np.arange(len(tx_ids)), index=tx_ids)
    label_map = {"1": 1, "2": 0, "unknown": -1}
    y = classes.set_index("txId")["class"].astype(str).map(label_map).reindex(tx_ids).to_numpy(dtype=np.int8)

    data = {
        "tx_ids": tx_ids,
        "timesteps": feats[1].to_numpy(dtype=np.int16),
        "X_local": feats.iloc[:, 2 : 2 + N_LOCAL].to_numpy(dtype=np.float32),
        "X_agg": feats.iloc[:, 2 + N_LOCAL : 2 + N_LOCAL + N_AGG].to_numpy(dtype=np.float32),
        "y": y,
        "src": index.loc[edges["txId1"].to_numpy()].to_numpy(dtype=np.int32),
        "dst": index.loc[edges["txId2"].to_numpy()].to_numpy(dtype=np.int32),
    }
    if cache is not None:
        Path(cache).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache, **data)
    return data


def ethereum_feature_partition(columns: list[str]) -> tuple[list[str], list[str]]:
    """Делит признаки аккаунта на агрегированные (A) и признаки 1-шаговой окрестности (G)."""
    usable = [c for c in columns if c not in ETH_DROP_COLUMNS]
    g_cols = [c for c in usable if c in ETH_G_COLUMNS]
    a_cols = [c for c in usable if c not in ETH_G_COLUMNS]
    return a_cols, g_cols


def load_ethereum(
    path: str | Path = "data/raw/ethereum/Complete.csv",
) -> tuple[pd.DataFrame, np.ndarray, list[str], list[str]]:
    """Возвращает признаки, метки (1 — нелегитимный аккаунт) и разбиение признаков на A и G."""
    path = Path(path)
    verify_checksums(path.parent, ETHEREUM_SHA256)
    df = pd.read_csv(path)
    a_cols, g_cols = ethereum_feature_partition(list(df.columns))
    X = df[a_cols + g_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0)
    y = df["FLAG"].to_numpy(dtype=np.int8)
    return X, y, a_cols, g_cols


def signed_log1p(x: np.ndarray) -> np.ndarray:
    """Сжимает тяжёлые хвосты (суммы, счётчики) с сохранением знака."""
    return np.sign(x) * np.log1p(np.abs(x))


def cross_split_edge_share(src: np.ndarray, dst: np.ndarray, timesteps: np.ndarray, cutoff: int) -> float:
    """Доля рёбер, соединяющих обучающий (<= cutoff) и тестовый (> cutoff) периоды."""
    a = timesteps[src] <= cutoff
    b = timesteps[dst] <= cutoff
    return float(np.mean(a != b)) if len(src) else 0.0
